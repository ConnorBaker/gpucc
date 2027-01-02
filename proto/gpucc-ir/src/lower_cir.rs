//! Checked CIR → MIR. Scalars and V128 values live in registers; aggregate
//! values are addresses. `Place` distinguishes an addressable object
//! from its value. All layout and calling-convention decisions come from CIR.
//!
//! The input type table must already describe the target data model. Lowering
//! runs the normalizing nanopasses on private copies, preserving caller IDs.

use crate::mir::simd::{
    SimdBinOp, SimdLaneKind, SimdUnaryOp, pack_shuffle32, pack_simd_lane_idx, pack_simd_op,
};
use crate::mir::*;
use crate::{MirPipeline, TargetArch};
use gpucc_algebra::ComputeBackend;
use gpucc_cir::{
    Aapcs64Abi, AbiArgPlan, AbiRegClass, AbiReturnPlan, AddrSpace, AssignOp, BinOp, BitfieldLayout,
    BuiltinId, BytesId, CastKind, CirArena, CirDecl, CirExprKind as E, CirStmtKind as S, CirType,
    CirTypeId as Ty, CirTypeTable as Types, CleanupAction, CleanupSlice, DeclId,
    EightbyteClass as Eb, ExecSpace as Space, ExprId, FuncSig, InitDesignator, InitElemSlice,
    Linkage, NanopassPipeline, NvptxAbi, OwnedConstFoldPass, OwnedDesugarBitfieldPass,
    OwnedDesugarCompoundOpPass, OwnedDesugarTransparentUnionPass, RecordId,
    RecordMemberIndex as Member, Span, StmtId, StmtSlice, StrId, SysvAmd64Abi, TargetAbi, UnaryOp,
    VarId,
};
use rustc_hash::{FxHashMap, FxHashSet};

mod asm;
mod cuda;
mod data;
mod fp;
mod simd;
mod stack;
pub use cuda::{lower_cir_cuda_module_to_mir, lower_cir_cuda_with_symbols};
use data::Literals;

type Result<T> = std::result::Result<T, String>;
type Reg = u32;
type Block = usize;

/// Lower every declaration in arena order. Single-source host compilations
/// with kernels use default CUDA settings; use [`lower_cir_cuda_module_to_mir`]
/// to choose a module ID, registration mode or fatbin.
pub fn lower_cir_module_to_mir<B: ComputeBackend>(
    types: &Types,
    arena: &CirArena,
    target: TargetArch,
    backend: &B,
) -> Result<MirPipeline> {
    if target != TargetArch::Ptx
        && arena.decls.iter().any(|d| {
            matches!(
                d,
                CirDecl::Function {
                    exec_space: Space::GlobalKernel,
                    ..
                } | CirDecl::GlobalVar {
                    addr_space: AddrSpace::Constant,
                    ..
                }
            )
        })
    {
        return lower_cir_cuda_module_to_mir(types, arena, target, backend, &Default::default());
    }
    let decls: Vec<_> = (0..arena.decls.len() as u32).map(DeclId).collect();
    lower_cir_to_mir(types, arena, &decls, target, backend)
}

/// Lower the selected declarations, keeping the arena available for resolving
/// references (e.g. to a prototype outside the selection). `Common` denotes a
/// tentative definition; `External` without an initializer denotes an extern.
pub fn lower_cir_to_mir<B: ComputeBackend>(
    types: &Types,
    arena: &CirArena,
    decls: &[DeclId],
    target: TargetArch,
    backend: &B,
) -> Result<MirPipeline> {
    lower_cir_with_symbols(types, arena, decls, target, backend, &Default::default())
}

/// Optional symbol information not encoded by `CirDecl` itself. In particular,
/// an uninitialized, externally linked definition need not be a common symbol.
#[derive(Clone, Debug, Default)]
pub struct CirSymbols {
    pub visibilities: FxHashMap<DeclId, SymVisibility>,
    pub extern_globals: FxHashMap<DeclId, bool>,
    /// Declaration asm labels. Applies to all uses (including relocations)
    /// and to every redeclaration of the source symbol.
    pub asm_symbol_renames: FxHashMap<DeclId, String>,
    pub sections: FxHashMap<DeclId, String>,
    pub function_attrs: FxHashMap<DeclId, FunctionAttrs>,
    pub linkages: FxHashMap<DeclId, SymLinkage>,
    /// `None` priority means the unnumbered .init_array / .fini_array.
    pub ctors: Vec<(DeclId, Option<u16>)>,
    pub dtors: Vec<(DeclId, Option<u16>)>,
    pub symbol_aliases: Vec<SymbolAlias>,
    pub top_level_asms: Vec<String>,
    pub launch_bounds: FxHashMap<DeclId, (u32, Option<u32>)>,
}

/// Like [`lower_cir_to_mir`] with per-declaration ELF annotations.
pub fn lower_cir_with_symbols<B: ComputeBackend>(
    types: &Types,
    arena: &CirArena,
    decls: &[DeclId],
    target: TargetArch,
    backend: &B,
    symbols: &CirSymbols,
) -> Result<MirPipeline> {
    // The public selection is idempotent. Isolated roots must be distinct;
    // their new IDs are dense in selection order, followed by any imports.
    let mut seen = FxHashSet::default();
    let selected: Vec<_> = decls.iter().copied().filter(|&d| seen.insert(d)).collect();
    // Evaluate static data in the original typed arena. Desugaring
    // bitfields into memory and local algebraic simplification may otherwise
    // obscure subobjects or discard a diagnostic (e.g. (1 / 0) * 0).
    let mut renames = FxHashMap::default();
    for (&id, to) in &symbols.asm_symbol_renames {
        let from = decl_name(arena, id)?;
        if to.is_empty()
            || to.contains('\0')
            || renames
                .insert(from, to.as_str())
                .is_some_and(|old| old != to)
        {
            return Err(format!("invalid or conflicting asm label for {from}"));
        }
    }
    let source = Context {
        types,
        arena,
        target,
        renames: &renames,
    };
    let (arena, roots) = NanopassPipeline::new()
        .add_pass(OwnedDesugarTransparentUnionPass)
        .add_pass(OwnedDesugarCompoundOpPass)
        .add_pass(OwnedDesugarBitfieldPass)
        .add_pass(OwnedConstFoldPass)
        .run_module_parallel(types, arena, &selected, backend)
        .map_err(|e| e.to_string())?;
    let cx = Context {
        types,
        arena: &arena,
        target,
        renames: &renames,
    };
    let mut annotations = MirHostAnnotations {
        top_level_asms: symbols.top_level_asms.clone(),
        ..Default::default()
    };
    let mut mir = MirModule::default();
    for (entries, output) in [
        (&symbols.ctors, &mut mir.ctors),
        (&symbols.dtors, &mut mir.dtors),
    ] {
        for &(id, priority) in entries {
            if !seen.contains(&id) {
                continue;
            }
            if !matches!(source.arena.decl(id), CirDecl::Function { .. }) {
                return Err("constructor or destructor attribute requires a function".into());
            }
            output.push(InitFiniEntry {
                func_name: source.name(id).into(),
                priority,
            });
        }
    }
    mir.symbol_aliases = symbols.symbol_aliases.clone();
    for alias in &mut mir.symbol_aliases {
        for name in [&mut alias.alias_name, &mut alias.target_name] {
            if let Some(&new) = renames.get(name.as_str()) {
                *name = new.into();
            }
        }
    }
    let mut bindings = FxHashMap::default();
    let mut literals = Literals::default();
    let mut device_variants = MirModule::default();
    let mut kernels = FxHashSet::default();
    // Retain the strongest declaration of each symbol, in source order.
    let mut chosen = FxHashMap::default();
    // ELF annotations retain the caller's IDs, not the relocated root IDs.
    for (&original, &id) in selected.iter().zip(&roots) {
        let decl = arena.decl(id);
        let name = cx.name(id);
        let rank = match decl {
            CirDecl::Function { body, .. } => {
                if body.is_some() {
                    2
                } else {
                    0
                }
            }
            CirDecl::GlobalVar { init, linkage, .. } => {
                let ext = symbols
                    .extern_globals
                    .get(&original)
                    .copied()
                    .unwrap_or(*linkage == Linkage::External && init.is_none());
                if ext && init.is_some() {
                    return Err("extern-only object has an initializer".into());
                }
                if ext {
                    0
                } else if init.is_some() {
                    2
                } else {
                    1
                }
            }
        };
        if let Some(&visibility) = symbols.visibilities.get(&original) {
            mir.sym_visibilities.insert(name.into(), visibility);
        }
        if let Some(&linkage) = symbols.linkages.get(&original) {
            bindings.insert(name, linkage);
        }
        if let Some(&attrs) = symbols.function_attrs.get(&original) {
            annotations
                .function_attrs
                .entry(name.into())
                .or_default()
                .merge(attrs);
        }
        if let Some(section) = symbols.sections.get(&original)
            && (section.is_empty()
                || section.contains('\0')
                || annotations
                    .sections
                    .insert(name.into(), section.clone())
                    .is_some_and(|prior| prior != *section))
        {
            return Err(format!(
                "invalid or conflicting section attribute for {name}"
            ));
        }
        let (prev, strength) = chosen.entry(name).or_insert((id, rank));
        if *strength == 2 && rank == 2 && *prev != id {
            return Err(format!("multiple definitions of {name}"));
        }
        if rank > *strength {
            (*prev, *strength) = (id, rank);
        }
    }
    for (&original, id) in selected.iter().zip(roots) {
        let decl = arena.decl(id);
        let name = cx.name(id);
        let linkage = match *decl {
            CirDecl::Function { linkage, .. } | CirDecl::GlobalVar { linkage, .. } => linkage,
        };
        let Some(&(chosen_id, strength)) = chosen.get(name) else {
            continue;
        };
        if id != chosen_id {
            continue;
        }
        chosen.remove(name);
        let linkage = bindings.get(name).copied().unwrap_or(match linkage {
            Linkage::Internal => SymLinkage::Local,
            Linkage::WeakODR | Linkage::LinkOnceODR => SymLinkage::Weak,
            Linkage::External | Linkage::Common => SymLinkage::Global,
        });
        if strength == 0 && linkage == SymLinkage::Weak {
            mir.weak_externs.insert(name.into());
        }
        match decl {
            CirDecl::GlobalVar { .. } => source.global(
                source.arena.decl(original),
                name.into(),
                linkage,
                strength == 0,
                &mut literals,
                &mut mir,
            )?,
            CirDecl::Function { exec_space, .. } => {
                let mut cx = cx;
                if *exec_space == Space::GlobalKernel {
                    kernels.insert(name);
                }
                if matches!(exec_space, Space::Device | Space::GlobalKernel) {
                    cx.target = TargetArch::Ptx;
                }
                cx.lower_function(id, linkage, &mut literals, &mut mir, backend)?;
                if strength == 2 && *exec_space == Space::GlobalKernel {
                    mir.funcs.last_mut().unwrap().launch_bounds =
                        symbols.launch_bounds.get(&original).copied();
                }
                if *exec_space == Space::HostDevice && target != TargetArch::Ptx {
                    // Both the signature and the calls inside the body can
                    // differ (e.g. host sret vs a by-value .param result).
                    cx.target = TargetArch::Ptx;
                    cx.lower_function(id, linkage, &mut literals, &mut device_variants, backend)?;
                }
            }
        }
    }
    // Follow GNU section conventions for frequency hints. An explicit
    // section on any redeclaration always takes priority over a hint.
    for (name, attrs) in &annotations.function_attrs {
        if attrs.cold != attrs.hot {
            let prefix = if attrs.cold { "unlikely" } else { "hot" };
            annotations
                .sections
                .entry(name.clone())
                .or_insert_with(|| format!(".text.{prefix}.{name}"));
        }
    }
    literals.finish(&mut mir);
    mir.has_cuda_launches = mir.funcs.iter().any(|f| {
        matches!(f.exec_space, ExecSpace::Host | ExecSpace::HostDevice)
            && f.insts.iter().any(|i| {
                i.op == MirOp::Call && kernels.contains(f.call_symbols[i.src0 as usize].as_str())
            })
    });
    let mut split = split_host_device(&mir);
    split.host_annotations = annotations;
    // split_host_device preserves declaration order in both lists.
    for (f, variant) in split
        .device
        .funcs
        .iter_mut()
        .filter(|f| f.exec_space == ExecSpace::HostDevice)
        .zip(device_variants.funcs)
    {
        *f = variant;
    }
    for (e, variant) in split
        .device
        .externs
        .iter_mut()
        .filter(|e| e.exec_space == ExecSpace::HostDevice)
        .zip(device_variants.externs)
    {
        *e = variant;
    }
    Ok(MirPipeline { mir, split })
}

/// Define a function-local label immediately before the next statement.
pub fn cir_label(arena: &mut CirArena, label: &str, span: Span) -> StmtId {
    let label = arena.intern_str(label);
    let body = arena.push_stmt(
        S::Scope {
            body: StmtSlice::EMPTY,
            cleanups: CleanupSlice::EMPTY,
        },
        span,
    );
    arena.push_stmt(S::Label { label, body }, span)
}

/// Branch to a function-local label, running all exited scope cleanups.
pub fn cir_goto(arena: &mut CirArena, label: &str, span: Span) -> StmtId {
    let target = arena.intern_str(label);
    arena.push_stmt(S::Goto { target }, span)
}

fn decl_name(arena: &CirArena, id: DeclId) -> Result<&str> {
    let decl = arena
        .decls
        .get(id.0 as usize)
        .ok_or_else(|| format!("unknown declaration {id:?}"))?;
    let name = match *decl {
        CirDecl::Function { name, .. } | CirDecl::GlobalVar { name, .. } => name,
    };
    Ok(arena.get_str(name))
}

#[derive(Clone, Copy)]
struct Context<'a> {
    types: &'a Types,
    arena: &'a CirArena,
    target: TargetArch,
    renames: &'a FxHashMap<&'a str, &'a str>,
}

fn unsigned(ty: MirType) -> bool {
    matches!(
        ty,
        MirType::U8 | MirType::U16 | MirType::U32 | MirType::U64 | MirType::Ptr
    )
}

fn narrow_index(n: usize) -> Result<u16> {
    n.try_into()
        .map_err(|_| format!("MIR index {n} exceeds u16"))
}

#[derive(Clone, Copy)]
enum Passing {
    Scalar(MirType),
    // A transparent union or single-vector wrapper with scalar ABI.
    Wrapped(MirType),
    Aggregate {
        size: u32,
        align: u32,
        offset: u32, // leading NO_CLASS eightbyte omitted on SysV
        desc: Option<SmallStructRetDesc>,
    },
    // Codegen's CallArgStruct handles only <=16-byte HFAs. Larger double
    // HFAs are a contiguous run of d registers or of 8-byte stack slots.
    Homogeneous(MirType, u8),
    ByRef {
        copy: bool,
    },
    Ignore,
}

impl Passing {
    fn reg_type(self) -> MirType {
        match self {
            Self::Scalar(t) | Self::Wrapped(t) => t,
            Self::Aggregate { desc, .. } => MirType::encode_struct_param_abi(desc),
            Self::Homogeneous(ty, _) => ty,
            Self::ByRef { .. } => MirType::Ptr,
            Self::Ignore => MirType::Void,
        }
    }
}

struct Parameter {
    ty: Ty,
    pass: Passing,
    index: u16, // first physical slot; one source parameter can use 0..4 slots
}

struct Signature {
    result: Ty,
    ret: MirType,
    sret: bool,
    desc: Option<SmallStructRetDesc>,
    ret_offset: u32,
    ret_group: Option<(MirType, u8)>,
    params: Vec<Parameter>,
    // Both the caller and callee must account for skipped ABI registers
    // and alignment holes, not just the logical parameters.
    slots: Vec<Passing>,
}

impl Signature {
    fn param_types(&self) -> Vec<MirType> {
        self.slots.iter().map(|p| p.reg_type()).collect()
    }
    fn layouts(&self) -> Vec<Option<(u32, u32)>> {
        self.slots
            .iter()
            .map(|&p| match p {
                Passing::Aggregate { size, align, .. } => Some((size, align)),
                _ => None,
            })
            .collect()
    }
}

// The AArch64 emitter walks MIR slots consecutively. Materialize only the
// gaps it doesn't already account for, using TargetAbi's exact locations.
// In particular, x8 (sret) never contributes to the integer bank cursor.
#[derive(Default)]
struct ArmSlots {
    gpr: u8,
    fpr: u8,
    stack: u64,
}

impl ArmSlots {
    fn advance(
        &mut self,
        plan: &gpucc_cir::AbiFunctionPlan,
        i: usize,
        pass: Passing,
        slots: &mut Vec<Passing>,
    ) {
        let (fp, count) = match pass {
            Passing::Aggregate { desc: Some(d), .. } => match d.aapcs {
                AapcsSmallRet::Gprs(n) => (false, n),
                AapcsSmallRet::HfaF32(n) | AapcsSmallRet::HfaF64(n) => (true, n),
            },
            Passing::Homogeneous(_, n) => (true, n),
            Passing::Ignore => return,
            _ => (pass.reg_type().is_fp_or_simd(), 1),
        };
        if let Some(first) = plan.arg_reg_indices[i] {
            let cursor = if fp { &mut self.fpr } else { &mut self.gpr };
            // Stage C.8: a naturally 16-byte aligned composite starts at
            // an even GPR number. No corresponding skip for an HFA.
            for _ in *cursor..first {
                slots.push(Passing::Scalar(MirType::U64));
            }
            *cursor = first + count;
        } else if let Some(off) = plan.stack_arg_offsets[i] {
            // The first spilled word implies at least one exhausted bank.
            // Use that bank to reserve stack padding, not a live register.
            // V128 already receives implicit stack alignment in codegen.
            if off > self.stack && pass.reg_type() != MirType::V128 {
                let word = if self.gpr == 8 {
                    MirType::U64
                } else {
                    MirType::F64
                };
                for _ in 0..(off - self.stack) / 8 {
                    slots.push(Passing::Scalar(word));
                }
            }
            if matches!(pass, Passing::Homogeneous(..)) {
                // Stage C.3: never split an HFA between registers and stack.
                for _ in self.fpr..8 {
                    slots.push(Passing::Scalar(MirType::F64));
                }
            }
            if fp {
                self.fpr = 8;
            } else {
                self.gpr = 8;
            }
            self.stack = off
                + match plan.args[i] {
                    AbiArgPlan::StackMemory { size, .. } => size.next_multiple_of(8),
                    _ => 8, // spilled by-reference pointer
                };
        }
    }
}

impl<'a> Context<'a> {
    fn lower_function<B: ComputeBackend>(
        self,
        id: DeclId,
        linkage: SymLinkage,
        literals: &mut Literals,
        mir: &mut MirModule,
        backend: &B,
    ) -> Result<()> {
        let CirDecl::Function {
            sig,
            params,
            body,
            exec_space,
            ..
        } = self.arena.decl(id)
        else {
            unreachable!()
        };
        let space = match exec_space {
            Space::Host => ExecSpace::Host,
            Space::Device => ExecSpace::Device,
            Space::HostDevice => ExecSpace::HostDevice,
            Space::GlobalKernel => ExecSpace::GlobalKernel,
        };
        let name = self.name(id);
        let sig = self.types.func_sig(*sig);
        let abi = self
            .signature(sig, &[])
            .map_err(|e| format!("{name}: {e}"))?;
        if let Some(body) = *body {
            let builder = Builder::new(self, literals, name.to_owned(), space, linkage, &abi);
            let mut f = builder
                .function(&abi, params, body)
                .map_err(|e| format!("{name}: {e}"))?;
            optimize_and_analyze_mir_func(&mut f, backend);
            mir.funcs.push(f);
        } else {
            mir.externs.push(MirExtern {
                name: name.to_owned(),
                exec_space: space,
                ret_ty: abi.ret,
                param_tys: abi.param_types(),
                param_struct_layouts: abi.layouts(),
                variadic: sig.is_variadic,
                ret_struct_desc: abi.desc,
            });
        }
        Ok(())
    }
    fn name(self, id: DeclId) -> &'a str {
        match *self.arena.decl(id) {
            CirDecl::Function { name, .. } | CirDecl::GlobalVar { name, .. } => {
                let raw = self.arena.get_str(name);
                self.renames.get(raw).copied().unwrap_or(raw)
            }
        }
    }
    fn kind(self, ty: Ty) -> CirType {
        *self.types.get(self.types.unqualified(ty))
    }
    fn size(self, ty: Ty) -> Result<u32> {
        self.types
            .size_of(ty)
            .try_into()
            .map_err(|_| format!("object {ty:?} exceeds MIR size limit"))
    }
    fn layout(self, record: RecordId) -> Result<&'a gpucc_cir::RecordLayout> {
        self.types
            .record_layout(record)
            .ok_or_else(|| format!("incomplete {record:?}"))
    }
    fn aggregate(self, ty: Ty) -> bool {
        matches!(
            self.kind(ty),
            CirType::Array { .. }
                | CirType::Record(_)
                | CirType::Complex { .. }
                | CirType::MemberFuncPtr { .. }
        ) || self.wide_vector(ty)
    }
    fn wide_vector(self, ty: Ty) -> bool {
        self.types.is_vector(ty) && self.types.size_of(ty) > 16
    }
    fn pointee(self, ty: Ty) -> Option<Ty> {
        match self.kind(ty) {
            CirType::Ptr { pointee, .. } | CirType::Array { elem: pointee, .. } => Some(pointee),
            _ => None,
        }
    }
    fn stride(self, ty: Ty) -> Result<u64> {
        let elem = self.pointee(ty).ok_or("pointer operand expected")?;
        if self.types.is_void(elem) {
            return Ok(1);
        }
        let n = self.types.size_of(elem);
        if n == 0 {
            return Err("zero pointer stride".into());
        }
        Ok(n)
    }
    fn reg(self, ty: Ty) -> Result<MirType> {
        use MirType::*;
        if !ty.is_known() {
            return Err("untyped expression in CIR lowering".into());
        }
        Ok(match self.kind(ty) {
            CirType::Void => Void,
            CirType::Bool => U8,
            CirType::Enum(id) => return self.reg(self.types.enum_def(id).underlying_ty),
            CirType::Int { bits, signed } => match (bits, signed) {
                (8, true) => I8,
                (8, false) => U8,
                (16, true) => I16,
                (16, false) => U16,
                (32, true) => I32,
                (32, false) => U32,
                (64, true) => I64,
                (64, false) => U64,
                _ => return Err(format!("unsupported MIR integer width {bits}")),
            },
            CirType::Float { bits: 32, .. } => F32,
            CirType::Float { bits: 64, .. } => F64,
            CirType::Float { bits, .. } => {
                return Err(format!("unsupported MIR float width {bits}"));
            }
            CirType::Vector { .. } => {
                self.lane(ty)?;
                match self.types.size_of(ty) {
                    8 => F64,
                    16 => V128,
                    n if n > 16 => Ptr,
                    _ => return Err("unsupported SIMD vector width".into()),
                }
            }
            CirType::MemberDataPtr { .. } => I64,
            _ => Ptr,
        })
    }
    fn lane(self, ty: Ty) -> Result<SimdLaneKind> {
        use SimdLaneKind::*;
        let CirType::Vector { elem, .. } = self.kind(ty) else {
            return Err("expected a vector".into());
        };
        // CIR stores logical lanes (e.g. ext_vector_type(3)), while
        // every SIMD opcode describes the physical 128-bit register.
        let lanes = 16 / self.types.size_of(elem).max(1);
        Ok(match (self.reg(elem)?, lanes) {
            (MirType::I8, 16) => I8x16,
            (MirType::U8, 16) => U8x16,
            (MirType::I16, 8) => I16x8,
            (MirType::U16, 8) => U16x8,
            (MirType::I32, 4) => I32x4,
            (MirType::U32, 4) => U32x4,
            (MirType::I64, 2) => I64x2,
            (MirType::U64, 2) => U64x2,
            (MirType::F32, 4) => F32x4,
            (MirType::F64, 2) => F64x2,
            _ => return Err(format!("unsupported V128 lane layout {:?}", self.kind(ty))),
        })
    }

    // MIR carries both host classifications. Ask the classifiers about the
    // value in isolation so a register-bank spill at this call site doesn't
    // change the descriptor seen by the callee.
    fn aggregate_abi(self, ty: Ty, transparent_member: Option<Ty>) -> Result<Passing> {
        let storage = transparent_member.unwrap_or(ty);
        let size = self.size(storage)?;
        let align = self.types.align_of(storage);
        use AbiRegClass::*;
        // Only parameters of a transparent union use the first member's
        // convention. Classifying that member as a new parameter would decay
        // arrays and recursively apply transparency to nested unions.
        let sig = FuncSig {
            ret_ty: if transparent_member.is_some() {
                Types::VOID
            } else {
                ty
            },
            params: transparent_member.map_or_else(Vec::new, |_| vec![ty]),
            is_variadic: false,
        };
        let classify = |abi: &dyn TargetAbi| {
            let value = abi.classify_function(self.types, &sig);
            match (value.args.first(), value.ret) {
                (None, AbiReturnPlan::DirectReg(class)) => Some(class),
                (Some(AbiArgPlan::DirectReg(class)), _) => Some(*class),
                _ => None,
            }
        };
        let arm = classify(&Aapcs64Abi);
        let sysv = classify(&SysvAmd64Abi);
        if size == 0
            || (self.target == TargetArch::X86_64
                && matches!(sysv, Some(SysvEightbytes([Eb::NoClass, Eb::NoClass]))))
        {
            return Ok(Passing::Ignore);
        }
        let arm_fp = match arm {
            Some(Hfa {
                elem_bits: 32,
                count,
            }) => Some(AapcsSmallRet::HfaF32(count)),
            // A 64-bit short vector also occupies one d register per member.
            Some(
                Hfa {
                    elem_bits: 64,
                    count,
                }
                | Hva {
                    elem_bits: 64,
                    count,
                },
            ) => Some(AapcsSmallRet::HfaF64(count)),
            Some(
                Hva {
                    elem_bits: 128,
                    count: 1,
                }
                | Hfa {
                    elem_bits: 128,
                    count: 1,
                },
            ) if self.target == TargetArch::AArch64 => return Ok(Passing::Wrapped(MirType::V128)),
            Some(
                Hva {
                    elem_bits: 128,
                    count,
                }
                | Hfa {
                    elem_bits: 128,
                    count,
                },
            ) if self.target == TargetArch::AArch64 => {
                return Ok(Passing::Homogeneous(MirType::V128, count));
            }
            Some(Hfa { .. } | Hva { .. }) if self.target == TargetArch::AArch64 => {
                return Err("unsupported homogeneous aggregate register class".into());
            }
            _ => None,
        };
        if self.target == TargetArch::X86_64
            && matches!(sysv, Some(SysvEightbytes([Eb::Sse, Eb::SseUp])))
        {
            return Ok(Passing::Wrapped(MirType::V128));
        }
        if (size > 16 && !(self.target == TargetArch::AArch64 && arm_fp.is_some()))
            || (self.target == TargetArch::X86_64 && sysv.is_none())
        {
            return Ok(Passing::Aggregate {
                size,
                align,
                offset: 0,
                desc: None,
            });
        }
        let mut eb = match sysv {
            Some(SysvEightbytes(eb)) => eb,
            _ => [Eb::Integer; 2],
        };
        // NO_CLASS padding consumes no register. Marshal just the live
        // eightbyte in that case, but preserve its position in the object.
        let mut offset = 0;
        let mut bytes = size;
        if self.target == TargetArch::X86_64 {
            if eb[0] == Eb::NoClass {
                offset = 8;
                bytes -= 8;
                eb = [eb[1], Eb::NoClass];
            } else if eb[1] == Eb::NoClass {
                bytes = size.min(8);
            }
        }
        let aapcs = arm_fp.unwrap_or(AapcsSmallRet::Gprs(bytes.div_ceil(8) as u8));
        Ok(Passing::Aggregate {
            size: bytes,
            align,
            offset,
            desc: Some(SmallStructRetDesc {
                byte_size: bytes as u8,
                align_log2: align.trailing_zeros().min(7) as u8,
                aapcs,
                sysv_eb0_sse: eb[0] == Eb::Sse,
                sysv_eb1_sse: eb[1] == Eb::Sse,
            }),
        })
    }
    fn signature(self, sig: &FuncSig, extras: &[Ty]) -> Result<Signature> {
        let abi: &dyn TargetAbi = match self.target {
            TargetArch::AArch64 => &Aapcs64Abi,
            TargetArch::X86_64 => &SysvAmd64Abi,
            TargetArch::Ptx => &NvptxAbi,
        };
        let plan = abi
            .classify_call(self.types, sig, extras)
            .ok_or("too many call arguments")?;
        let result = sig.ret_ty;
        let mut ret = self.reg(result)?;
        let mut desc = None;
        let mut ret_offset = 0;
        let mut ret_group = None;
        let sret = matches!(plan.ret, AbiReturnPlan::IndirectSret { .. });
        if sret {
            ret = MirType::Ptr;
        } else if let AbiReturnPlan::ParamMemory { size, align } = plan.ret
            && (size > 16 || self.size(result)? == 0)
        {
            // NVPTX returns trivial composites in `.param` memory, *not* by
            // hidden pointer. The call and definition carry identical sizes.
            ret = MirType::Ptr;
            desc = Some(SmallStructRetDesc {
                byte_size: size
                    .try_into()
                    .map_err(|_| "PTX .param return exceeds 255 bytes")?,
                align_log2: align.trailing_zeros() as u8,
                aapcs: AapcsSmallRet::Gprs(if size > 16 { 0 } else { 1 }),
                sysv_eb0_sse: false,
                sysv_eb1_sse: false,
            });
        } else if self.aggregate(result) {
            match self.aggregate_abi(result, None)? {
                Passing::Ignore => ret = MirType::Void,
                Passing::Wrapped(t) => ret = t,
                Passing::Homogeneous(t, n) => {
                    ret_group = Some((t, n));
                    ret = MirType::Void;
                }
                Passing::Aggregate {
                    desc: Some(d),
                    offset,
                    ..
                } => {
                    desc = Some(d);
                    ret_offset = offset;
                }
                _ => return Err(format!("MIR cannot encode direct return {:?}", plan.ret)),
            }
        }
        let mut params = Vec::with_capacity(plan.args.len());
        let mut slots = Vec::with_capacity(plan.args.len() + usize::from(sret));
        if sret {
            slots.push(Passing::Scalar(MirType::Ptr));
        }
        let mut arm = ArmSlots::default();
        for (i, &ty) in sig.params.iter().chain(extras).enumerate() {
            let p = plan.args[i];
            let mut pass = if matches!(self.kind(ty), CirType::Array { .. } | CirType::Func(_)) {
                Passing::Scalar(MirType::Ptr)
            } else if let AbiArgPlan::IndirectByRef { caller_copy } = p {
                Passing::ByRef { copy: caller_copy }
            } else if let Some(member) = self
                .types
                .transparent_union_layout(ty)
                .and_then(|l| l.member_type(0))
            {
                if self.aggregate(member) {
                    self.aggregate_abi(ty, Some(member))?
                } else {
                    Passing::Wrapped(self.reg(member)?)
                }
            } else if self.target == TargetArch::Ptx && self.aggregate(ty) && self.size(ty)? == 0 {
                Passing::Aggregate {
                    size: 1,
                    align: self.types.align_of(ty),
                    offset: 0,
                    desc: None,
                }
            } else if self.aggregate(ty) {
                self.aggregate_abi(ty, None)?
            } else {
                Passing::Scalar(self.reg(ty)?)
            };
            if self.target == TargetArch::AArch64 {
                if let Passing::Aggregate { desc: Some(d), .. } = pass
                    && let AapcsSmallRet::HfaF64(count @ (3 | 4)) = d.aapcs
                {
                    pass = Passing::Homogeneous(MirType::F64, count);
                }
                arm.advance(&plan, i, pass, &mut slots);
            } else if self.target == TargetArch::X86_64
                && let AbiArgPlan::StackMemory { size, .. } = p
                && let Passing::Aggregate {
                    size: bytes, align, ..
                } = pass
                && u64::from(bytes) != size
            {
                // NO_CLASS padding *does* occupy bytes on the stack. A
                // register spill has to copy the entire original object.
                pass = Passing::Aggregate {
                    size: size as u32,
                    align,
                    offset: 0,
                    desc: None,
                };
            }
            params.push(Parameter {
                ty,
                pass,
                index: narrow_index(slots.len())?,
            });
            match pass {
                Passing::Ignore => (),
                Passing::Homogeneous(ty, n) => {
                    slots.extend(std::iter::repeat_n(Passing::Scalar(ty), n.into()))
                }
                _ => slots.push(pass),
            }
        }
        narrow_index(slots.len())?;
        Ok(Signature {
            result,
            ret,
            sret,
            desc,
            ret_offset,
            ret_group,
            params,
            slots,
        })
    }
}

#[derive(Clone, Copy)]
struct Place {
    addr: Reg,
    ty: Ty,
}
impl Place {
    fn new(addr: Reg, ty: Ty) -> Self {
        Self { addr, ty }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Storage {
    Stack(u32, u32), // slot, actual alignment
    Shared(u32),
    Indirect(Reg),
}

/// The ordinal identifies the lexical *occurrence*, not the slice or its
/// contents. Two sibling scopes can share cleanup descriptors in the DAG.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ActiveCleanup {
    Destroy {
        scope: usize,
        storage: Storage,
        callee: DeclId,
    },
    // Even a cleanup-free GNU statement expression cannot be entered by
    // goto: evaluation of earlier operands may already have produced vregs.
    StatementExpr(usize),
    RestoreStack(Reg),
}

fn cleanup_binding(action: CleanupAction) -> Option<(VarId, DeclId)> {
    match action {
        CleanupAction::RaiiDtor { var, dtor } => Some((var, dtor)),
        CleanupAction::AttrCleanup { var, cleanup_fn } => Some((var, cleanup_fn)),
        CleanupAction::UnwindLandingPad { .. } => None,
    }
}

#[derive(Clone, Copy)]
struct Exit {
    block: Block,
    depth: usize,
}

struct Builder<'a, 'm> {
    cx: Context<'a>,
    a: &'a CirArena,
    literals: &'m mut Literals,
    f: MirFunc,
    result: Ty,
    sret: Option<Reg>,
    ret_offset: u32,
    ret_group: Option<(MirType, u8)>,
    dynamic_stack: bool,
    function_stack: Option<Reg>,
    param_end: usize,
    symbols: FxHashMap<&'a str, u32>,
    vars: FxHashMap<VarId, Storage>,
    shared_globals: FxHashMap<StrId, Storage>,
    blocks: Vec<Vec<MirInst>>,
    current: Block,
    scope: (usize, CleanupSlice),
    live: Vec<ActiveCleanup>,
    next_scope: usize,
    locals: Vec<(VarId, Option<Storage>)>,
    breaks: Vec<Exit>,
    continues: Vec<Exit>,
    labels: FxHashMap<StrId, (Block, Vec<ActiveCleanup>)>,
    gotos: Vec<(StrId, Block, Vec<ActiveCleanup>, Span)>,
}

impl<'a, 'm> Builder<'a, 'm> {
    fn new(
        cx: Context<'a>,
        literals: &'m mut Literals,
        name: String,
        exec_space: ExecSpace,
        linkage: SymLinkage,
        abi: &Signature,
    ) -> Self {
        Self {
            cx,
            a: cx.arena,
            literals,
            result: abi.result,
            sret: None,
            ret_offset: abi.ret_offset,
            ret_group: abi.ret_group,
            dynamic_stack: false,
            function_stack: None,
            param_end: 0,
            f: MirFunc {
                name,
                exec_space,
                linkage,
                ret_ty: abi.ret,
                param_tys: abi.param_types(),
                param_struct_layouts: abi.layouts(),
                vreg_types: Vec::new(),
                stack_slots: Vec::new(),
                shared_vars: Vec::new(),
                inline_asms: Vec::new(),
                insts: Vec::new(),
                blocks: Vec::new(),
                call_symbols: Vec::new(),
                has_sret: abi.sret,
                ret_struct_desc: abi.desc,
                launch_bounds: None,
            },
            symbols: FxHashMap::default(),
            vars: FxHashMap::default(),
            shared_globals: FxHashMap::default(),
            blocks: vec![Vec::new()],
            current: 0,
            scope: (0, CleanupSlice::EMPTY),
            live: Vec::new(),
            next_scope: 0,
            locals: Vec::new(),
            breaks: Vec::new(),
            continues: Vec::new(),
            labels: FxHashMap::default(),
            gotos: Vec::new(),
        }
    }
    fn function(mut self, abi: &Signature, params: &[VarId], body: StmtId) -> Result<MirFunc> {
        if params.len() != abi.params.len() {
            return Err("parameter count does not match signature".into());
        }
        if abi.sret {
            self.sret = Some(self.op(MirOp::Param, MirType::Ptr, 0, 0));
        }
        for (&var, &Parameter { ty, pass, index }) in params.iter().zip(&abi.params) {
            let reg = pass.reg_type();
            let index = u32::from(index);
            if matches!(pass, Passing::ByRef { .. }) {
                let p = self.op(MirOp::Param, MirType::Ptr, index, 0);
                self.vars.insert(var, Storage::Indirect(p));
            } else {
                let v = self.a.var(var);
                let adjusted = matches!(self.cx.kind(ty), CirType::Array { .. } | CirType::Func(_));
                let (size, align) = if adjusted {
                    (8, 8)
                } else {
                    (self.cx.size(ty)?, self.cx.types.align_of(ty))
                };
                let storage = self.stack(
                    size,
                    align.max(v.align_override.unwrap_or(1)),
                    matches!(pass, Passing::Aggregate { .. }),
                )?;
                self.vars.insert(var, storage);
                if matches!(pass, Passing::Ignore) {
                    continue;
                }
                let dest = self.addr(storage);
                if let Passing::Aggregate {
                    size: bytes,
                    offset,
                    ..
                } = pass
                {
                    let dest = self.offset(dest, offset.into());
                    self.effect(
                        MirOp::ParamStructCopy,
                        MirType::Ptr,
                        dest,
                        bytes,
                        index as u16,
                    );
                } else if let Passing::Homogeneous(_, count) = pass {
                    for k in 0..u32::from(count) {
                        let p = self.offset(dest, u64::from(k) * u64::from(reg.byte_size()));
                        let arg = self.op(MirOp::Param, reg, index + k, 0);
                        self.store(p, arg, reg);
                    }
                } else {
                    let arg = self.op(MirOp::Param, reg, index, 0);
                    self.store(dest, arg, reg);
                }
            }
        }
        self.param_end = self.blocks[0].len();
        self.stmt(body)?;
        if !self.terminated() {
            self.return_value(None)?;
        }
        // Postpone goto edges until the target's lexical cleanup stack is
        // known (including forward jumps). No jumps into live destructors.
        for (id, source, active, span) in std::mem::take(&mut self.gotos) {
            let label = self.a.get_str(id);
            let (dest, target) = self
                .labels
                .get(&id)
                .ok_or_else(|| format!("undefined label {label}"))?;
            let prefix = active
                .iter()
                .zip(target)
                .take_while(|(a, b)| a == b)
                .count();
            if let Some(entered) = target.get(prefix) {
                if matches!(entered, ActiveCleanup::StatementExpr(_)) {
                    return Err(format!(
                        "goto {label} enters a statement expression at byte {}",
                        span.col.saturating_sub(1)
                    ));
                }
                return Err(format!(
                    "goto {label} enters a cleanup scope, bypassing a declaration at byte {}",
                    span.col.saturating_sub(1)
                ));
            }
            let dest = *dest;
            self.current = source;
            self.blocks[source].pop();
            self.live = active;
            self.cleanup_to(prefix);
            self.br(dest);
        }
        self.finish_stack()?;
        self.flatten()
    }

    fn symbol(&mut self, name: &'a str) -> u32 {
        *self.symbols.entry(name).or_insert_with(|| {
            let idx = self.f.call_symbols.len() as u32;
            self.f.call_symbols.push(name.into());
            idx
        })
    }
    fn reg(&mut self, ty: MirType) -> Reg {
        if ty == MirType::Void {
            return NO_VREG;
        }
        let dst = self.f.vreg_types.len() as Reg;
        self.f.vreg_types.push(ty);
        dst
    }
    fn ty(&self, reg: Reg) -> MirType {
        if reg == NO_VREG {
            MirType::Void
        } else {
            self.f.vreg_types[reg as usize]
        }
    }
    fn emit(&mut self, inst: MirInst) {
        debug_assert!(!self.terminated());
        self.blocks[self.current].push(inst);
    }
    fn effect(&mut self, op: MirOp, ty: MirType, src0: u32, src1: u32, aux: u16) {
        self.emit(MirInst {
            op,
            ty,
            dst: NO_VREG,
            src0,
            src1,
            aux,
        });
    }
    fn value(&mut self, op: MirOp, ty: MirType, src0: u32, src1: u32, aux: u16) -> Reg {
        let dst = self.reg(ty);
        self.emit(MirInst {
            op,
            ty,
            dst,
            src0,
            src1,
            aux,
        });
        dst
    }
    fn op(&mut self, op: MirOp, ty: MirType, src0: u32, src1: u32) -> Reg {
        self.value(op, ty, src0, src1, 0)
    }
    fn int(&mut self, ty: MirType, n: i64) -> Reg {
        let r = self.reg(ty);
        let n = match ty {
            MirType::I8 => n as i8 as i64,
            MirType::U8 => n as u8 as i64,
            MirType::I16 => n as i16 as i64,
            MirType::U16 => n as u16 as i64,
            MirType::I32 => n as i32 as i64,
            MirType::U32 => n as u32 as i64,
            _ => n,
        };
        self.emit(MirInst::const_int(r, ty, n));
        r
    }
    fn zero(&mut self, ty: MirType) -> Reg {
        match ty {
            MirType::F32 => self.op(MirOp::ConstF32, ty, 0, 0),
            MirType::F64 => self.op(MirOp::ConstF64, ty, 0, 0),
            MirType::V128 => self.op(MirOp::SimdZero, ty, 0, 0),
            MirType::Void => NO_VREG,
            _ => self.int(ty, 0),
        }
    }
    fn copy_to(&mut self, dst: Reg, src: Reg) {
        if dst != NO_VREG {
            self.emit(MirInst {
                op: MirOp::Copy,
                ty: self.ty(dst),
                dst,
                src0: src,
                src1: 0,
                aux: 0,
            });
        }
    }
    fn block(&mut self) -> Block {
        let b = self.blocks.len();
        self.blocks.push(Vec::new());
        b
    }
    fn terminated(&self) -> bool {
        self.blocks[self.current]
            .last()
            .is_some_and(MirInst::is_terminator)
    }
    fn br(&mut self, b: Block) {
        if !self.terminated() {
            self.effect(MirOp::Br, MirType::Void, b as u32, 0, 0);
        }
    }
    fn branch(&mut self, cond: Reg, yes: Block, no: Block) -> Result<()> {
        self.effect(
            MirOp::BrCond,
            MirType::Void,
            cond,
            yes as u32,
            narrow_index(no)?,
        );
        Ok(())
    }
    // Empty continuations after a return/break can still contain a label.
    // Only decide reachability after all branches have been resolved.
    fn flatten(mut self) -> Result<MirFunc> {
        let mut live = vec![false; self.blocks.len()];
        let mut todo = vec![0];
        while let Some(b) = todo.pop() {
            if live[b] {
                continue;
            }
            live[b] = true;
            let t = self.blocks[b].last().ok_or("empty block in MIR")?;
            match t.op {
                MirOp::Br => todo.push(t.src0 as usize),
                MirOp::BrCond => {
                    todo.push(t.src1 as usize);
                    todo.push(t.aux as usize);
                }
                MirOp::Ret => (),
                _ => return Err("unterminated block in MIR".into()),
            }
        }
        let mut next = 0;
        let ids: Vec<u32> = live
            .iter()
            .map(|&reachable| {
                let id = next;
                next += u32::from(reachable);
                id
            })
            .collect();
        for (mut insts, keep) in self.blocks.into_iter().zip(live) {
            if !keep {
                continue;
            }
            let t = insts.last_mut().unwrap();
            let succs = match t.op {
                MirOp::Br => {
                    t.src0 = ids[t.src0 as usize];
                    vec![t.src0]
                }
                MirOp::BrCond => {
                    t.src1 = ids[t.src1 as usize];
                    t.aux = ids[t.aux as usize] as u16;
                    vec![t.src1, u32::from(t.aux)]
                }
                _ => Vec::new(),
            };
            self.f.blocks.push(MirBlock {
                start_inst: self.f.insts.len() as u32,
                inst_len: insts.len() as u32,
                succs,
            });
            self.f.insts.extend(insts);
        }
        Ok(self.f)
    }

    fn stack(&mut self, size: u32, align: u32, padded: bool) -> Result<Storage> {
        if !align.is_power_of_two() {
            return Err("bad stack alignment".into());
        }
        let mut size = size.max(1);
        let mut align = align;
        if padded {
            size = size
                .checked_next_multiple_of(8)
                .ok_or("ABI slot overflow")?;
            align = align.max(8);
        }
        let id = self.f.stack_slots.len() as u32;
        let slot_align = if matches!(self.f.exec_space, ExecSpace::Host | ExecSpace::HostDevice) {
            align.min(16)
        } else {
            align
        };
        if align > slot_align {
            size = size.checked_add(align - 1).ok_or("stack slot overflow")?;
        }
        self.f.stack_slots.push(MirStackSlot {
            size,
            align: slot_align,
        });
        Ok(Storage::Stack(id, align))
    }
    fn addr(&mut self, storage: Storage) -> Reg {
        match storage {
            Storage::Shared(index) => self.op(MirOp::SharedAddr, MirType::Ptr, index, 0),
            Storage::Indirect(r) => r,
            Storage::Stack(slot, align) => {
                let raw = self.op(MirOp::StackAddr, MirType::Ptr, slot, 0);
                if self.f.stack_slots[slot as usize].align >= align {
                    return raw;
                }
                let sum = self.offset(raw, u64::from(align - 1));
                let mask = self.int(MirType::I64, -i64::from(align));
                self.op(MirOp::And, MirType::Ptr, sum, mask)
            }
        }
    }
    fn temp(&mut self, ty: Ty) -> Result<Reg> {
        let slot = self.stack(self.cx.size(ty)?, self.cx.types.align_of(ty), false)?;
        Ok(self.addr(slot))
    }
    // A local declaration is an object, not a symbol lookup. Two block-local
    // __shared__ arrays with the same spelling can have different layouts.
    fn shared(&mut self, name: StrId, ty: Ty, align: u32) -> Result<Storage> {
        if self.cx.target != TargetArch::Ptx {
            return Err("host access to CUDA shared storage".into());
        }
        let size = self.cx.size(ty)?;
        let dynamic = self.cx.types.is_flexible_array(ty);
        if !align.is_power_of_two() || (size == 0 && !dynamic) {
            return Err("invalid CUDA shared object layout".into());
        }
        let id = self.f.shared_vars.len() as u32;
        let base = self.a.get_str(name);
        let mut name = base.to_owned();
        let mut suffix = id;
        while self.f.shared_vars.iter().any(|v| v.name == name) {
            name = format!("{base}__{suffix}");
            suffix += 1;
        }
        self.f.shared_vars.push(MirSharedVar {
            name,
            size,
            align,
            is_extern_dynamic: dynamic,
        });
        Ok(Storage::Shared(id))
    }
    fn declare(&mut self, var: VarId, init: Option<ExprId>) -> Result<()> {
        let v = self.a.var(var);
        if let Some(id) = init
            && matches!(
                self.a.expr(id).kind,
                E::Builtin(BuiltinId::StackAlloc { scoped: true, .. }, _)
            )
        {
            let slot = self.stack(8, 8, false)?;
            let mark = self.addr(slot);
            let sp = self.stack_save();
            self.store(mark, sp, MirType::Ptr);
            let storage = Storage::Indirect(self.expr(id)?);
            self.locals.push((var, self.vars.insert(var, storage)));
            self.live.push(ActiveCleanup::RestoreStack(mark));
            self.activate(var, storage);
            return Ok(());
        }
        let size = self.cx.size(v.ty)?;
        let align = self
            .cx
            .types
            .align_of(v.ty)
            .max(v.align_override.unwrap_or(1));
        let storage = if v.addr_space == AddrSpace::Shared {
            if init.is_some() && self.cx.types.is_flexible_array(v.ty) {
                return Err("dynamic shared storage cannot have an initializer".into());
            }
            self.shared(v.name, v.ty, align)?
        } else {
            self.stack(size, align, false)?
        };
        self.locals.push((var, self.vars.insert(var, storage)));
        if let Some(id) = init {
            let addr = self.addr(storage);
            if let CirType::Ref { .. } = self.cx.kind(v.ty) {
                let address = self.reference(id)?;
                self.store(addr, address, MirType::Ptr);
            } else {
                self.init(Place::new(addr, v.ty), id)?;
            }
        }
        // An initializer can contain a nonlocal exit. The storage is visible
        // during initialization, but destruction is armed only on success.
        self.activate(var, storage);
        Ok(())
    }
    fn local(&mut self, var: VarId) -> Result<Reg> {
        let storage = *self
            .vars
            .get(&var)
            .ok_or_else(|| format!("unbound variable {var:?}"))?;
        Ok(self.addr(storage))
    }
    fn offset(&mut self, base: Reg, bytes: u64) -> Reg {
        if bytes == 0 {
            return base;
        }
        let off = self.int(MirType::I64, bytes as i64);
        self.op(MirOp::PtrAdd, MirType::Ptr, base, off)
    }
    fn indexed(&mut self, base: Reg, index: Reg, stride: u64, sub: bool) -> Result<Reg> {
        let mut index = self.cast(index, MirType::I64)?;
        if stride != 1 {
            let scale = self.int(MirType::I64, stride as i64);
            index = self.op(MirOp::Mul, MirType::I64, index, scale);
        }
        if sub {
            index = self.op(MirOp::Neg, MirType::I64, index, 0);
        }
        Ok(self.op(MirOp::PtrAdd, MirType::Ptr, base, index))
    }
    fn store(&mut self, dest: Reg, val: Reg, ty: MirType) {
        self.effect(MirOp::Store, ty, dest, val, 0);
    }
    // Never rely on Load.src1 or Store.aux offsets: the native emitters
    // consume an already adjusted pointer. Large copies use a bounded CFG
    // instead of generating thousands of temporaries for the liveness pass.
    fn memory(&mut self, dest: Reg, src: Option<Reg>, size: u32, volatile: bool) -> Result<()> {
        let mut off = 0;
        // PTX generic ld/st instructions require natural alignment. Copies
        // can come from packed records, so use byte transfers on the device.
        let device = self.cx.target == TargetArch::Ptx;
        if size > 128 || (device && size > 16) {
            let n = self.int(MirType::I64, size.into());
            self.memory_loop(dest, src, n, volatile)?;
            return Ok(());
        }
        for ty in [MirType::U64, MirType::U32, MirType::U16, MirType::U8] {
            if device && ty != MirType::U8 {
                continue;
            }
            while size - off >= ty.byte_size() {
                let val = if let Some(src) = src {
                    let from = self.offset(src, off.into());
                    self.value(MirOp::Load, ty, from, 0, volatile.into())
                } else {
                    self.zero(ty)
                };
                let to = self.offset(dest, off.into());
                self.store(to, val, ty);
                off += ty.byte_size();
            }
        }
        Ok(())
    }
    fn memory_loop(&mut self, dest: Reg, src: Option<Reg>, n: Reg, volatile: bool) -> Result<()> {
        let i = self.reg(MirType::I64);
        self.emit(MirInst::const_int(i, MirType::I64, 0));
        let loop_bb = self.block();
        let end = self.block();
        self.br(loop_bb);
        self.current = loop_bb;
        let val = if let Some(src) = src {
            let p = self.op(MirOp::PtrAdd, MirType::Ptr, src, i);
            self.value(MirOp::Load, MirType::U8, p, 0, volatile.into())
        } else {
            self.zero(MirType::U8)
        };
        let p = self.op(MirOp::PtrAdd, MirType::Ptr, dest, i);
        self.store(p, val, MirType::U8);
        let one = self.int(MirType::I64, 1);
        self.emit(MirInst {
            op: MirOp::Add,
            ty: MirType::I64,
            dst: i,
            src0: i,
            src1: one,
            aux: 0,
        });
        let again = self.compare(MirCond::Ne, i, n);
        self.branch(again, loop_bb, end)?;
        self.current = end;
        Ok(())
    }
    fn snapshot(&mut self, src: Reg, ty: Ty) -> Result<Reg> {
        let size = self.cx.size(ty)?;
        let slot = self.stack(size, self.cx.types.align_of(ty), true)?;
        let dest = self.addr(slot);
        if !size.is_multiple_of(8) {
            let tail = self.offset(dest, (size & !7).into());
            let zero = self.zero(MirType::U64);
            self.store(tail, zero, MirType::U64);
        }
        self.memory(
            dest,
            Some(src),
            size,
            self.cx.types.top_quals(ty).is_volatile(),
        )?;
        Ok(dest)
    }

    // Bind the storage once per *declaration occurrence*, not via a lookup
    // at the exit or label. A nested scope can reuse both a VarId and the
    // cleanup slice, and may shadow an already live object during its init.
    fn activate(&mut self, var: VarId, storage: Storage) {
        let (scope, slice) = self.scope;
        for &action in self.a.get_cleanup_slice(slice) {
            let Some((owner, callee)) = cleanup_binding(action) else {
                continue;
            };
            if owner == var {
                self.live.push(ActiveCleanup::Destroy {
                    scope,
                    storage,
                    callee,
                });
            }
        }
    }
    fn cleanup(&mut self, action: ActiveCleanup) {
        if let ActiveCleanup::RestoreStack(mark) = action {
            let sp = self.op(MirOp::Load, MirType::Ptr, mark, 0);
            self.stack_restore(sp);
            return;
        }
        let ActiveCleanup::Destroy {
            storage, callee, ..
        } = action
        else {
            return;
        };
        let arg = self.addr(storage);
        let sym = self.symbol(self.cx.name(callee));
        self.effect(MirOp::CallArg, MirType::Ptr, arg, 0, 0);
        self.effect(MirOp::Call, MirType::Void, sym, 0, 1);
    }
    fn cleanup_to(&mut self, mark: usize) {
        // A cleanup declared *before* a VLA may have acquired its address.
        // Run every exiting callback in reverse construction order while the
        // whole frame is still live, including on deferred goto edges. Only
        // the oldest exiting mark is needed; an intervening alloca advances
        // every enclosing mark on the path where it executes.
        let mut restore = None;
        for i in (mark..self.live.len()).rev() {
            match self.live[i] {
                action @ ActiveCleanup::RestoreStack(_) => restore = Some(action),
                action => self.cleanup(action),
            }
        }
        if let Some(action) = restore {
            self.cleanup(action);
        }
    }
    fn exit(&mut self, target: Exit) -> Result<()> {
        self.cleanup_to(target.depth);
        self.br(target.block);
        Ok(())
    }
    fn return_value(&mut self, value: Option<ExprId>) -> Result<()> {
        // Snapshot the result *before* calling any cleanup. Returning a pointer
        // to a cleaned-up local as a small-struct result would be too late.
        let value = value
            .map(|id| {
                if matches!(self.cx.kind(self.result), CirType::Ref { .. }) {
                    self.reference(id)
                } else {
                    self.expr(id)
                }
            })
            .transpose()?;
        let t = self.f.ret_ty;
        if let Some((t, n)) = self.ret_group
            && let Some(v) = value
        {
            let addr = self.snapshot(v, self.result)?;
            self.cleanup_to(0);
            self.transfer_group(addr, t, n, false)?;
            self.effect(MirOp::Ret, MirType::Void, NO_VREG, 0, 0);
            return Ok(());
        }
        let rv = if let Some(p) = self.sret {
            self.memory(p, value, self.cx.size(self.result)?, false)?;
            p
        } else if t == MirType::Void {
            NO_VREG
        } else if self.f.ret_struct_desc.is_some() {
            if let Some(src) = value {
                self.snapshot(src, self.result)?
            } else {
                let size = self.cx.size(self.result)?;
                let slot = self.stack(size, self.cx.types.align_of(self.result), true)?;
                let p = self.addr(slot);
                self.memory(p, None, size.next_multiple_of(8), false)?;
                p
            }
        } else if let Some(v) = value {
            if self.cx.aggregate(self.result) {
                self.op(MirOp::Load, t, v, 0)
            } else {
                self.cast(v, t)?
            }
        } else {
            self.zero(t)
        };
        let rv = self.offset(rv, self.ret_offset.into());
        self.cleanup_to(0);
        let pack = self.f.ret_struct_desc.map_or(0, |d| d.encode_u16().into());
        self.effect(MirOp::Ret, t, rv, pack, 0);
        Ok(())
    }
    fn stmts(&mut self, body: StmtSlice) -> Result<()> {
        for &s in self.a.get_stmt_slice(body) {
            self.stmt(s)?;
        }
        Ok(())
    }
    fn scope(
        &mut self,
        body: StmtSlice,
        cleanups: CleanupSlice,
        result: Option<ExprId>,
    ) -> Result<Reg> {
        let depth = self.live.len();
        let mark = self.locals.len();
        let parent = self.scope;
        self.scope = (self.next_scope, cleanups);
        self.next_scope += 1;
        // Parameters have no VarDecl. Their private copies were constructed
        // before entering the function body.
        for &action in self.a.get_cleanup_slice(cleanups) {
            let Some((var, callee)) = cleanup_binding(action) else {
                continue;
            };
            if self.a.var(var).is_param {
                let storage = *self.vars.get(&var).ok_or("unbound cleanup parameter")?;
                self.live.push(ActiveCleanup::Destroy {
                    scope: self.scope.0,
                    storage,
                    callee,
                });
            }
        }
        self.stmts(body)?;
        let mut value = NO_VREG;
        if !self.terminated() {
            if let Some(e) = result {
                value = self.expr(e)?;
                if self.cx.aggregate(self.a.expr(e).ty) {
                    value = self.snapshot(value, self.a.expr(e).ty)?;
                }
            }
            self.cleanup_to(depth);
        }
        self.live.truncate(depth);
        self.scope = parent;
        for (var, old) in self.locals.drain(mark..).rev() {
            if let Some(storage) = old {
                self.vars.insert(var, storage);
            } else {
                self.vars.remove(&var);
            }
        }
        Ok(value)
    }
    fn stmt(&mut self, id: StmtId) -> Result<()> {
        if self.terminated() {
            self.current = self.block();
        }
        match self.a.stmt(id).kind {
            S::Scope { body, cleanups } => {
                self.scope(body, cleanups, None)?;
            }
            S::VarDecl { var, init } => self.declare(var, init)?,
            S::Label { label, body } => {
                let block = self.block();
                if self
                    .labels
                    .insert(label, (block, self.live.clone()))
                    .is_some()
                {
                    return Err(format!("duplicate label {}", self.a.get_str(label)));
                }
                self.br(block);
                self.current = block;
                self.stmt(body)?;
            }
            S::Goto { target } => {
                self.gotos.push((
                    target,
                    self.current,
                    self.live.clone(),
                    self.a.stmt(id).span,
                ));
                self.br(self.current); // patched by function()
            }
            S::InlineAsm {
                template,
                is_volatile,
                outputs,
                inputs,
                clobbers,
            } => {
                self.inline_asm(
                    template,
                    is_volatile,
                    self.a.get_asm_operands(outputs),
                    self.a.get_asm_operands(inputs),
                    self.a.get_str_slice(clobbers),
                )
                .map_err(|e| {
                    format!("{e} at byte {}", self.a.stmt(id).span.col.saturating_sub(1))
                })?;
            }
            S::Expr(e) => {
                self.expr(e)?;
            }
            S::Return(v) => self.return_value(v)?,
            S::Break => self.exit(*self.breaks.last().ok_or("break outside loop or switch")?)?,
            S::Continue => self.exit(*self.continues.last().ok_or("continue outside loop")?)?,
            S::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let yes = self.block();
                let end = self.block();
                let no = if else_branch.is_some() {
                    self.block()
                } else {
                    end
                };
                let test = self.condition(cond)?;
                self.branch(test, yes, no)?;
                let depth = self.live.len();
                self.current = yes;
                self.stmt(then_branch)?;
                self.check_join(depth, "if")?;
                self.br(end);
                if let Some(other) = else_branch {
                    self.current = no;
                    self.stmt(other)?;
                    self.check_join(depth, "else")?;
                    self.br(end);
                }
                self.current = end;
            }
            S::While {
                cond,
                body,
                is_do_while,
            } => self.loop_body(Some(cond), None, body, is_do_while)?,
            S::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(s) = init {
                    self.stmt(s)?;
                }
                self.loop_body(cond, step, body, false)?;
            }
            S::Switch { cond, cases } => {
                let v = self.expr(cond)?;
                let end = self.block();
                let arms = self.a.get_switch_cases(cases);
                let labels: Vec<_> = arms.iter().map(|_| self.block()).collect();
                let mut default = None;
                let mut seen = FxHashSet::default();
                for (arm, &label) in arms.iter().zip(&labels) {
                    if let Some(n) = arm.value {
                        if !seen.insert(n) {
                            return Err("duplicate switch case".into());
                        }
                        let next = self.block();
                        let case = self.int(self.ty(v), n as i64);
                        let eq = self.compare(MirCond::Eq, v, case);
                        self.branch(eq, label, next)?;
                        self.current = next;
                    } else if default.replace(label).is_some() {
                        return Err("duplicate default".into());
                    }
                }
                self.br(default.unwrap_or(end));
                let depth = self.live.len();
                self.breaks.push(Exit { block: end, depth });
                for (i, arm) in arms.iter().enumerate() {
                    self.current = labels[i];
                    self.stmts(arm.body)?;
                    if i + 1 < arms.len() {
                        self.check_join(depth, "switch dispatch")?;
                    } else {
                        // No subsequent label can bypass a declaration in
                        // the last arm. Exit its lifetimes on fallthrough.
                        if !self.terminated() {
                            self.cleanup_to(depth);
                        }
                        self.live.truncate(depth);
                    }
                    self.br(labels.get(i + 1).copied().unwrap_or(end));
                }
                self.breaks.pop();
                self.current = end;
            }
            S::TryCatch { .. } | S::Throw(_) => {
                return Err("CIR exception regions require EH lowering".into());
            }
        }
        Ok(())
    }
    // A directly nested declaration would otherwise stay live on a path
    // bypassing its initialization (false arm, zero trips or case dispatch).
    // Such conditional lifetimes need an explicit CIR Scope.
    fn check_join(&self, depth: usize, construct: &str) -> Result<()> {
        if self.live.len() != depth {
            return Err(format!(
                "{construct} bypasses a cleanup declaration; use a nested scope"
            ));
        }
        Ok(())
    }
    fn loop_body(
        &mut self,
        cond: Option<ExprId>,
        step: Option<ExprId>,
        body: StmtId,
        do_first: bool,
    ) -> Result<()> {
        let test = self.block();
        let start = self.block();
        let end = self.block();
        let update = if step.is_some() { self.block() } else { test };
        self.br(if do_first { start } else { test });
        let depth = self.live.len();
        self.breaks.push(Exit { block: end, depth });
        self.continues.push(Exit {
            block: update,
            depth,
        });
        self.current = test;
        if let Some(e) = cond {
            let c = self.condition(e)?;
            self.branch(c, start, end)?;
        } else {
            self.br(start);
        }
        self.current = start;
        self.stmt(body)?;
        self.check_join(depth, "loop")?;
        self.br(update);
        if let Some(e) = step {
            self.current = update;
            self.expr(e)?;
            self.br(test);
        }
        self.breaks.pop();
        self.continues.pop();
        self.current = end;
        Ok(())
    }

    fn compare(&mut self, cond: MirCond, x: Reg, y: Reg) -> Reg {
        self.value(MirOp::Cmp, MirType::I32, x, y, cond as u16)
    }
    fn truth(&mut self, reg: Reg, negate: bool) -> Result<Reg> {
        let ty = self.ty(reg);
        if ty == MirType::Void || ty.is_v128() {
            return Err("non-scalar condition".into());
        }
        let zero = self.zero(ty);
        Ok(self.compare(if negate { MirCond::Eq } else { MirCond::Ne }, reg, zero))
    }
    fn condition(&mut self, id: ExprId) -> Result<Reg> {
        let r = self.expr(id)?;
        if let Some(elem) = self.cx.types.complex_element_ty(self.a.expr(id).ty) {
            let t = self.cx.reg(elem)?;
            let x = self.op(MirOp::Load, t, r, 0);
            let p = self.offset(r, u64::from(t.byte_size()));
            let y = self.op(MirOp::Load, t, p, 0);
            let x = self.truth(x, false)?;
            let y = self.truth(y, false)?;
            return Ok(self.op(MirOp::Or, MirType::I32, x, y));
        }
        self.truth(r, false)
    }
    fn cast(&mut self, reg: Reg, to: MirType) -> Result<Reg> {
        use MirType::*;
        let from = self.ty(reg);
        if to == Void {
            return Ok(NO_VREG);
        }
        if from == to {
            return Ok(reg);
        }
        if from == Void || from.is_v128() || to.is_v128() {
            return Err(format!("invalid scalar cast {from:?} to {to:?}"));
        }
        let op = match (from, to) {
            (F32, F64) => MirOp::F32ToF64,
            (F64, F32) => MirOp::F64ToF32,
            (_, F32) if unsigned(from) => MirOp::UIToF32,
            (_, F32) => MirOp::SIToF32,
            (_, F64) if unsigned(from) => MirOp::UIToF64,
            (_, F64) => MirOp::SIToF64,
            (F32 | F64, I8 | I16 | U8 | U16) => {
                let wide = self.cast(reg, if unsigned(to) { U32 } else { I32 })?;
                return self.cast(wide, to);
            }
            (F32, _) if unsigned(to) => MirOp::F32ToUI,
            (F32, _) => MirOp::F32ToSI,
            (F64, _) if unsigned(to) => MirOp::F64ToUI,
            (F64, _) => MirOp::F64ToSI,
            (_, I8) => MirOp::SExt8,
            (_, U8) => MirOp::ZExt8,
            (_, I16) => MirOp::SExt16,
            (_, U16) => MirOp::ZExt16,
            (I8, _) => MirOp::SExt8,
            (U8, _) => MirOp::ZExt8,
            (I16, _) => MirOp::SExt16,
            (U16, _) => MirOp::ZExt16,
            (I32, _) if to.is_64bit() => MirOp::SExt32To64,
            (U32, _) if to.is_64bit() => MirOp::ZExt32To64,
            (_, I32 | U32) if from.is_64bit() => MirOp::Trunc64To32,
            _ => MirOp::Copy,
        };
        Ok(self.op(op, to, reg, 0))
    }
    fn select(
        &mut self,
        cond: ExprId,
        yes: ExprId,
        no: ExprId,
        ty: MirType,
        as_place: bool,
    ) -> Result<Reg> {
        let c = self.condition(cond)?;
        let t = self.block();
        let f = self.block();
        let end = self.block();
        self.branch(c, t, f)?;
        let result = self.reg(ty);
        for (block, id) in [(t, yes), (f, no)] {
            self.current = block;
            let v = if as_place {
                self.place(id)?.addr
            } else {
                self.expr(id)?
            };
            let val = self.cast(v, ty)?;
            self.copy_to(result, val);
            self.br(end);
        }
        self.current = end;
        Ok(result)
    }
    fn logical(&mut self, lhs: ExprId, rhs: ExprId, and: bool, ty: MirType) -> Result<Reg> {
        let c = self.condition(lhs)?;
        let eval = self.block();
        let end = self.block();
        let result = self.int(ty, i64::from(!and));
        if and {
            self.branch(c, eval, end)?;
        } else {
            self.branch(c, end, eval)?;
        }
        self.current = eval;
        let right = self.condition(rhs)?;
        self.copy_to(result, right);
        self.br(end);
        self.current = end;
        Ok(result)
    }

    fn reference(&mut self, id: ExprId) -> Result<Reg> {
        let expr = self.a.expr(id);
        if expr.value_cat.is_glvalue() {
            return Ok(self.place(id)?.addr);
        }
        let value = self.expr(id)?;
        if self.cx.aggregate(expr.ty) {
            return Ok(value);
        }
        let addr = self.temp(expr.ty)?;
        self.store(addr, value, self.ty(value));
        Ok(addr)
    }
    fn place(&mut self, id: ExprId) -> Result<Place> {
        let e = self.a.expr(id);
        let addr = match e.kind {
            E::VarRef(v) => {
                let p = self.local(v)?;
                let var = self.a.var(v);
                let kind = self.cx.kind(var.ty);
                if matches!(kind, CirType::Ref { .. })
                    || var.is_param && matches!(kind, CirType::Array { .. } | CirType::Func(_))
                {
                    self.op(MirOp::Load, MirType::Ptr, p, 0)
                } else {
                    p
                }
            }
            E::Call { callee, args } if e.value_cat.is_glvalue() => {
                self.call(callee, self.a.get_expr_slice(args))?
            }
            E::GlobalRef(d) => match *self.a.decl(d) {
                CirDecl::GlobalVar {
                    addr_space: AddrSpace::Shared,
                    name,
                    ty,
                    align_override,
                    ..
                } => {
                    let s = if let Some(&s) = self.shared_globals.get(&name) {
                        s
                    } else {
                        let align = align_override.unwrap_or(1).max(self.cx.types.align_of(ty));
                        let s = self.shared(name, ty, align)?;
                        self.shared_globals.insert(name, s);
                        s
                    };
                    self.addr(s)
                }
                ref decl => {
                    let op = if matches!(
                        decl,
                        CirDecl::GlobalVar {
                            addr_space: AddrSpace::Constant,
                            ..
                        }
                    ) {
                        MirOp::ConstVarAddr
                    } else {
                        MirOp::SymbolAddr
                    };
                    let sym = self.symbol(self.cx.name(d));
                    self.op(op, MirType::Ptr, sym, 0)
                }
            },
            E::StringLit(b) => {
                let s = self.literals.intern(self.a, b);
                self.op(MirOp::GlobalAddr, MirType::Ptr, s, 0)
            }
            E::Unary {
                op: UnaryOp::Deref,
                operand,
            } => self.expr(operand)?,
            E::Unary {
                op: op @ (UnaryOp::ComplexReal | UnaryOp::ComplexImag),
                operand,
            } => {
                let src = self.a.expr(operand);
                let p = if src.value_cat.is_glvalue() {
                    self.place(operand)?.addr
                } else {
                    self.expr(operand)?
                };
                self.offset(
                    p,
                    if op == UnaryOp::ComplexImag {
                        self.cx.types.size_of(e.ty)
                    } else {
                        0
                    },
                )
            }
            E::MemberAccess {
                base,
                record,
                field_idx,
                is_arrow,
            } => {
                let p = if is_arrow || !self.a.expr(base).value_cat.is_glvalue() {
                    self.expr(base)?
                } else {
                    self.place(base)?.addr
                };
                let obj = self.cx.member(record, Member::Field(field_idx))?;
                self.offset(p, obj.offset)
            }
            E::Subscript { base, index } => {
                let base = self.expr(base)?;
                let idx = self.expr(index)?;
                self.indexed(base, idx, self.cx.types.size_of(e.ty), false)?
            }
            E::VectorSubscript {
                vec_expr,
                lane_index,
            } => {
                let p = self.place(vec_expr)?.addr;
                let idx = self.expr(lane_index)?;
                self.indexed(p, idx, self.cx.types.size_of(e.ty), false)?
            }
            E::CompoundLiteral { ty, init } => {
                let p = self.temp(ty)?;
                self.init(Place::new(p, ty), init)?;
                p
            }
            E::Select {
                cond,
                then_expr,
                else_expr,
            } => self.select(cond, then_expr, else_expr, MirType::Ptr, true)?,
            E::LetTmp {
                tmp_var,
                init,
                body,
            } => {
                self.declare(tmp_var, Some(init))?;
                return self.place(body);
            }
            E::Binary {
                op: BinOp::Comma,
                lhs,
                rhs,
            } => {
                self.expr(lhs)?;
                return self.place(rhs);
            }
            E::Assign {
                op: AssignOp::Assign,
                lhs,
                rhs,
            } => return self.assign(lhs, rhs).map(|(p, _)| p),
            E::Cast {
                kind: CastKind::DerivedToBase,
                ..
            } => self.expr(id)?,
            _ => return Err(format!("not an addressable place: {:?}", e.kind)),
        };
        Ok(Place::new(addr, e.ty))
    }
    fn load(&mut self, p: Place) -> Result<Reg> {
        let q = self.cx.types.top_quals(p.ty);
        if self.cx.aggregate(p.ty) || matches!(self.cx.kind(p.ty), CirType::Func(_)) {
            if q.is_volatile() && !matches!(self.cx.kind(p.ty), CirType::Array { .. }) {
                return self.snapshot(p.addr, p.ty);
            }
            return Ok(p.addr);
        }
        let op = if q.is_atomic() {
            MirOp::AtomicLoad
        } else {
            MirOp::Load
        };
        Ok(self.value(op, self.cx.reg(p.ty)?, p.addr, 0, q.is_volatile().into()))
    }
    fn write(&mut self, p: Place, v: Reg) -> Result<Reg> {
        if self.cx.aggregate(p.ty) {
            self.memory(p.addr, Some(v), self.cx.size(p.ty)?, false)?;
            return Ok(p.addr);
        }
        let ty = self.cx.reg(p.ty)?;
        let v = self.cast(v, ty)?;
        let op = if self.cx.types.top_quals(p.ty).is_atomic() {
            MirOp::AtomicStore
        } else {
            MirOp::Store
        };
        self.effect(op, ty, p.addr, v, 0);
        Ok(v)
    }
    fn assign(&mut self, lhs: ExprId, rhs: ExprId) -> Result<(Place, Reg)> {
        let p = self.place(lhs)?;
        let value = self.expr(rhs)?;
        let stored = self.write(p, value)?;
        Ok((p, stored))
    }
    fn init(&mut self, p: Place, id: ExprId) -> Result<()> {
        match self.a.expr(id).kind {
            E::InitList { elems } => {
                let items = self.cx.items(p.ty, elems)?;
                if self.cx.types.is_vector(p.ty) && !self.cx.wide_vector(p.ty) {
                    let kind = self.cx.lane(p.ty)?;
                    let mut vec = self.zero(MirType::V128);
                    for (item, value) in items {
                        let val = self.expr(value)?;
                        let index = item.offset as u8 / kind.lane_bytes();
                        vec = self.value(
                            MirOp::SimdInsertLane,
                            MirType::V128,
                            vec,
                            val,
                            pack_simd_lane_idx(index, kind),
                        );
                    }
                    let vec = self.narrow_vector(vec, p.ty);
                    self.store(p.addr, vec, self.ty(vec));
                } else {
                    self.memory(p.addr, None, self.cx.size(p.ty)?, false)?;
                    for (item, value) in items {
                        let addr = self.offset(p.addr, item.offset);
                        if let Some(b) = item.bit {
                            self.init_bitfield(addr, b, value)?;
                        } else {
                            self.init(Place::new(addr, item.ty), value)?;
                        }
                    }
                }
            }
            E::ComplexMake { real, imag } => {
                let elem = self
                    .cx
                    .types
                    .complex_element_ty(p.ty)
                    .ok_or("expected complex type")?;
                let x = self.expr(real)?;
                let y = self.expr(imag)?;
                let other = self.offset(p.addr, self.cx.types.size_of(elem));
                // The wide-scalar pass has already converted each x87 or
                // binary128 component to a V128 bit carrier. The complex
                // object itself retains its source type for HFA classification.
                if self.cx.types.size_of(elem) == 16
                    && self.ty(x) == MirType::V128
                    && self.ty(y) == MirType::V128
                {
                    self.store(p.addr, x, MirType::V128);
                    self.store(other, y, MirType::V128);
                } else {
                    self.write(Place::new(p.addr, elem), x)?;
                    self.write(Place::new(other, elem), y)?;
                }
            }
            E::StringLit(id) if matches!(self.cx.kind(p.ty), CirType::Array { .. }) => {
                let size = self.cx.size(p.ty)?;
                let count = size.min(self.a.get_bytes(id).len() as u32);
                let s = self.literals.intern(self.a, id);
                let from = self.op(MirOp::GlobalAddr, MirType::Ptr, s, 0);
                self.memory(p.addr, Some(from), count, false)?;
                let tail = self.offset(p.addr, count.into());
                self.memory(tail, None, size - count, false)?;
            }
            _ => {
                let val = self.expr(id)?;
                self.write(p, val)?;
            }
        }
        Ok(())
    }

    fn expr(&mut self, id: ExprId) -> Result<Reg> {
        let e = self.a.expr(id);
        let t = self.cx.reg(e.ty)?;
        let result = match e.kind {
            E::IntLit(n) => self.int(t, n as i64),
            E::BoolLit(v) => self.int(t, v.into()),
            E::FloatLit(n) if t == MirType::F32 => self.op(MirOp::ConstF32, t, n as u32, 0),
            E::FloatLit(n) => self.op(MirOp::ConstF64, t, n as u32, (n >> 32) as u32),
            E::NullPtrLit => self.zero(MirType::Ptr),
            E::VarRef(_)
            | E::GlobalRef(_)
            | E::StringLit(_)
            | E::MemberAccess { .. }
            | E::Subscript { .. }
            | E::CompoundLiteral { .. }
            | E::Unary {
                op: UnaryOp::Deref | UnaryOp::ComplexReal | UnaryOp::ComplexImag,
                ..
            } => {
                let p = self.place(id)?;
                self.load(p)?
            }
            E::BitfieldAccess { .. } => return Err("bitfield access survived desugaring".into()),
            E::Unary {
                op: UnaryOp::AddrOf,
                operand,
            } => self.place(operand)?.addr,
            E::Unary { op, operand } => {
                let src = self.expr(operand)?;
                match op {
                    UnaryOp::Plus => src,
                    UnaryOp::LogicalNot => {
                        let v = self.truth(src, true)?;
                        self.cast(v, t)?
                    }
                    UnaryOp::Neg | UnaryOp::BitNot if self.cx.types.is_vector(e.ty) => {
                        let src = self.expand_vector(src);
                        let kind = self.cx.lane(e.ty)?;
                        let simd = if op == UnaryOp::Neg {
                            SimdUnaryOp::Neg
                        } else {
                            SimdUnaryOp::BitNot
                        };
                        self.map_vector(e.ty, |this, off| {
                            let src = this.vector_chunk(src, off);
                            Ok(this.value(
                                MirOp::SimdUnary,
                                MirType::V128,
                                src,
                                0,
                                pack_simd_op(simd as u8, kind),
                            ))
                        })?
                    }
                    UnaryOp::Neg => self.op(MirOp::Neg, t, src, 0),
                    UnaryOp::BitNot => self.op(MirOp::BitNot, t, src, 0),
                    _ => {
                        return Err(format!(
                            "unexpected unary operator after normalization: {op:?}"
                        ));
                    }
                }
            }
            E::LetTmp {
                tmp_var,
                init,
                body,
            } => {
                self.declare(tmp_var, Some(init))?;
                self.expr(body)?
            }
            E::StmtExpr { body, result } => {
                let mark = self.live.len();
                self.live
                    .push(ActiveCleanup::StatementExpr(self.next_scope));
                self.next_scope += 1;
                let value = if let S::Scope { body, cleanups } = self.a.stmt(body).kind {
                    self.scope(body, cleanups, result)?
                } else {
                    self.stmt(body)?;
                    if let Some(r) = result
                        && !self.terminated()
                    {
                        self.expr(r)?
                    } else {
                        NO_VREG
                    }
                };
                self.live.truncate(mark);
                if self.terminated() {
                    self.current = self.block();
                    self.zero(t)
                } else {
                    value
                }
            }
            E::InitList { .. } | E::ComplexMake { .. } => {
                let p = Place::new(self.temp(e.ty)?, e.ty);
                self.init(p, id)?;
                self.load(p)?
            }
            E::VectorSubscript {
                vec_expr,
                lane_index,
            } => self.vector_lane(vec_expr, lane_index, None)?,
            E::VectorInsertLane {
                vec_expr,
                lane_index,
                value,
            } => self.vector_lane(vec_expr, lane_index, Some(value))?,
            E::VectorShuffle { lhs, rhs, mask } => {
                self.shuffle(lhs, rhs, self.a.get_shuffle_mask(mask), e.ty)?
            }
            E::Select {
                cond,
                then_expr,
                else_expr,
            } => self.select(cond, then_expr, else_expr, t, false)?,
            E::Binary {
                op: BinOp::Comma,
                lhs,
                rhs,
            } => {
                self.expr(lhs)?;
                self.expr(rhs)?
            }
            E::Binary {
                op: op @ (BinOp::LogicalAnd | BinOp::LogicalOr),
                lhs,
                rhs,
            } => self.logical(lhs, rhs, op == BinOp::LogicalAnd, t)?,
            E::Binary { op, lhs, rhs } => self.binary(op, lhs, rhs, t)?,
            E::PtrDiff { lhs, rhs, stride } => {
                let l = self.expr(lhs)?;
                let r = self.expr(rhs)?;
                self.difference(l, r, stride)?
            }
            E::Assign {
                op: AssignOp::Assign,
                lhs,
                rhs,
            } => self.assign(lhs, rhs)?.1,
            E::Assign { .. } => return Err("compound assignment survived desugaring".into()),
            E::Cast {
                kind,
                src,
                target_ty,
            } => self.conversion(kind, src, target_ty)?,
            E::Call { callee, args } => {
                let result = self.call(callee, self.a.get_expr_slice(args))?;
                if e.value_cat.is_glvalue() {
                    self.load(Place::new(result, e.ty))?
                } else {
                    result
                }
            }
            E::CudaLaunch { .. } => return Err("CUDA launch requires host outlining".into()),
            E::Builtin(BuiltinId::Simd(op), args) => {
                self.simd(op, self.a.get_expr_slice(args), e.ty)?
            }
            E::Builtin(BuiltinId::Crc32 { bits, castagnoli }, args) => {
                self.crc32(self.a.get_expr_slice(args), bits, castagnoli)?
            }
            E::Builtin(b, args) => self.builtin(b, self.a.get_expr_slice(args), t)?,
            E::VaArg { .. } => return Err("CIR va_arg requires target varargs lowering".into()),
            E::SizeOfExpr(_)
            | E::SizeOfType(_)
            | E::AlignOfExpr(_)
            | E::AlignOfType(_)
            | E::OffsetOf { .. } => return Err(format!("unresolved layout query: {:?}", e.kind)),
        };
        Ok(result)
    }
    fn conversion(&mut self, kind: CastKind, src: ExprId, dest: Ty) -> Result<Reg> {
        let t = self.cx.reg(dest)?;
        let src_ty = self.a.expr(src).ty;
        match kind {
            CastKind::ArrayToPtrDecay | CastKind::FuncToPtrDecay => return self.expr(src),
            CastKind::ToBool => {
                let v = self.condition(src)?;
                return self.cast(v, t);
            }
            CastKind::VectorSplat => {
                let v = self.expr(src)?;
                let kind = self.cx.lane(dest)?;
                let vec = self.value(MirOp::SimdSplat, MirType::V128, v, 0, kind as u16);
                return self.map_vector(dest, |_, _| Ok(vec));
            }
            CastKind::NullToMemberPointer => {
                self.expr(src)?;
                if matches!(self.cx.kind(dest), CirType::MemberDataPtr { .. }) {
                    return Ok(self.int(MirType::I64, -1));
                }
                let p = self.temp(dest)?;
                self.memory(p, None, self.cx.size(dest)?, false)?;
                return Ok(p);
            }
            CastKind::TransparentUnionWrap { .. } => {
                return Err("transparent union wrap survived desugaring".into());
            }
            _ => (),
        }
        let v = self.expr(src)?;
        if kind == CastKind::NullToPointer {
            return Ok(self.zero(t));
        }
        if kind == CastKind::DerivedToBase {
            let record = |ty| {
                self.cx
                    .types
                    .as_record_id(self.cx.pointee(ty).unwrap_or(ty))
                    .ok_or("expected record in base conversion")
            };
            let bytes = self
                .cx
                .types
                .derived_to_base_offset(record(src_ty)?, record(dest)?)
                .ok_or("ambiguous base conversion")?;
            if bytes == 0 || !self.cx.types.is_pointer(src_ty) {
                return Ok(self.offset(v, bytes));
            }
            let present = self.truth(v, false)?;
            let mask = self.op(MirOp::Neg, MirType::I32, present, 0);
            let mask = self.cast(mask, MirType::I64)?;
            let off = self.int(MirType::I64, bytes as i64);
            let offset = self.op(MirOp::And, MirType::I64, mask, off);
            return Ok(self.op(MirOp::PtrAdd, MirType::Ptr, v, offset));
        }
        if kind == CastKind::BitCast
            && t.is_float() != self.ty(v).is_float()
            && t.byte_size() == self.ty(v).byte_size()
        {
            let p = self.temp(dest)?;
            self.store(p, v, self.ty(v));
            return Ok(self.op(MirOp::Load, t, p, 0));
        }
        self.cast(v, t)
    }

    fn difference(&mut self, x: Reg, y: Reg, stride: u64) -> Result<Reg> {
        if stride == 0 {
            return Err("zero pointer-difference stride".into());
        }
        let bytes = self.op(MirOp::Sub, MirType::I64, x, y);
        if stride == 1 {
            return Ok(bytes);
        }
        let size = self.int(MirType::I64, stride as i64);
        Ok(self.op(MirOp::SDiv, MirType::I64, bytes, size))
    }
    fn binary(&mut self, op: BinOp, lhs: ExprId, rhs: ExprId, ty: MirType) -> Result<Reg> {
        use BinOp::*;
        let lt = self.a.expr(lhs).ty;
        let rt = self.a.expr(rhs).ty;
        let x = self.expr(lhs)?;
        let y = self.expr(rhs)?;
        if self.cx.types.is_vector(lt) || self.cx.types.is_vector(rt) {
            let vec = if self.cx.types.is_vector(lt) { lt } else { rt };
            let x = if self.cx.types.is_vector(lt) {
                self.expand_vector(x)
            } else {
                x
            };
            let y = if self.cx.types.is_vector(rt) {
                self.expand_vector(y)
            } else {
                y
            };
            return self.map_vector(vec, |this, off| {
                let x = this.vector_chunk(x, off);
                let y = this.vector_chunk(y, off);
                this.simd_binary(op, x, y, vec)
            });
        }
        // The checker has already applied integer promotions and the usual
        // conversions. Shifts use only the promoted LHS, comparisons return
        // int/bool even when their operands are unsigned.
        let u = unsigned(self.cx.reg(lt)?);
        if op.is_comparison() {
            let c = match op {
                Eq => MirCond::Eq,
                Ne => MirCond::Ne,
                Lt if u => MirCond::ULt,
                Le if u => MirCond::ULe,
                Gt if u => MirCond::UGt,
                Ge if u => MirCond::UGe,
                Lt => MirCond::SLt,
                Le => MirCond::SLe,
                Gt => MirCond::SGt,
                Ge => MirCond::SGe,
                _ => unreachable!(),
            };
            let v = self.compare(c, x, y);
            return self.cast(v, ty);
        }
        if matches!(op, Add | Sub) {
            if self.cx.pointee(lt).is_some() {
                let stride = self.cx.stride(lt)?;
                if self.cx.pointee(rt).is_some() && op == Sub {
                    return self.difference(x, y, stride);
                }
                return self.indexed(x, y, stride, op == Sub);
            }
            if self.cx.pointee(rt).is_some() && op == Add {
                return self.indexed(y, x, self.cx.stride(rt)?, false);
            }
        }
        let code = match op {
            Add => MirOp::Add,
            Sub => MirOp::Sub,
            Mul => MirOp::Mul,
            Div if u => MirOp::UDiv,
            Div => MirOp::SDiv,
            Rem if u => MirOp::URem,
            Rem => MirOp::SRem,
            Shl => MirOp::Shl,
            Shr if u => MirOp::LShr,
            Shr => MirOp::AShr,
            BitAnd => MirOp::And,
            BitOr => MirOp::Or,
            BitXor => MirOp::Xor,
            _ => return Err(format!("unexpected binary {op:?}")),
        };
        Ok(self.op(code, ty, x, y))
    }
    fn simd_binary(&mut self, op: BinOp, mut x: Reg, mut y: Reg, vec: Ty) -> Result<Reg> {
        use SimdBinOp as V;
        let kind = self.cx.lane(vec)?;
        let code = match op {
            BinOp::Add => V::Add,
            BinOp::Sub => V::Sub,
            BinOp::Mul => V::Mul,
            BinOp::Div | BinOp::Rem => V::Div,
            BinOp::BitAnd => V::And,
            BinOp::BitOr => V::Or,
            BinOp::BitXor => V::Xor,
            BinOp::Shl if !self.ty(y).is_v128() => V::ShlScalar,
            BinOp::Shr if !self.ty(y).is_v128() => V::ShrScalar,
            BinOp::Shl => V::Shl,
            BinOp::Shr => V::Shr,
            BinOp::Eq => V::CmpEq,
            BinOp::Ne => V::CmpNe,
            BinOp::Gt | BinOp::Lt => V::CmpGt,
            BinOp::Ge | BinOp::Le => V::CmpGe,
            _ => return Err(format!("unsupported vector operator {op:?}")),
        };
        if !self.ty(x).is_v128() {
            x = self.value(MirOp::SimdSplat, MirType::V128, x, 0, kind as u16);
        }
        if matches!(code, V::ShlScalar | V::ShrScalar) {
            y = self.cast(y, MirType::I32)?;
        } else if !self.ty(y).is_v128() {
            y = self.value(MirOp::SimdSplat, MirType::V128, y, 0, kind as u16);
        }
        if matches!(op, BinOp::Lt | BinOp::Le) {
            std::mem::swap(&mut x, &mut y);
        }
        let mut emit = |code: V, x, y| {
            self.value(
                MirOp::SimdBinary,
                MirType::V128,
                x,
                y,
                pack_simd_op(code as u8, kind),
            )
        };
        let result = emit(code, x, y);
        if op == BinOp::Rem {
            let product = emit(V::Mul, result, y);
            return Ok(emit(V::Sub, x, product));
        }
        Ok(result)
    }
    fn vector_lane(
        &mut self,
        vector: ExprId,
        index: ExprId,
        insert: Option<ExprId>,
    ) -> Result<Reg> {
        let ty = self.a.expr(vector).ty;
        let kind = self.cx.lane(ty)?;
        let CirType::Vector { elem, lanes } = self.cx.kind(ty) else {
            unreachable!()
        };
        let v = self.expr(vector)?;
        let v = self.expand_vector(v);
        let lane = self.cx.reg(elem)?;
        if let E::IntLit(n) = self.a.expr(index).kind
            && n >= u128::from(lanes)
        {
            return Err("vector index out of bounds".into());
        }
        if self.cx.wide_vector(ty) {
            let addr = if insert.is_some() {
                self.snapshot(v, ty)?
            } else {
                v
            };
            let idx = self.expr(index)?;
            let p = self.indexed(addr, idx, kind.lane_bytes().into(), false)?;
            return if let Some(id) = insert {
                let value = self.expr(id)?;
                self.store(p, value, lane);
                Ok(addr)
            } else {
                Ok(self.op(MirOp::Load, lane, p, 0))
            };
        }
        if let E::IntLit(n) = self.a.expr(index).kind {
            let aux = pack_simd_lane_idx(n as u8, kind);
            return if let Some(id) = insert {
                let value = self.expr(id)?;
                let v = self.value(MirOp::SimdInsertLane, MirType::V128, v, value, aux);
                Ok(self.narrow_vector(v, ty))
            } else {
                Ok(self.value(MirOp::SimdExtractLane, lane, v, 0, aux))
            };
        }
        let slot = self.stack(16, 16, false)?;
        let address = self.addr(slot);
        self.store(address, v, MirType::V128);
        let idx = self.expr(index)?;
        let p = self.indexed(address, idx, kind.lane_bytes().into(), false)?;
        if let Some(id) = insert {
            let value = self.expr(id)?;
            self.store(p, value, lane);
            Ok(self.op(MirOp::Load, self.cx.reg(ty)?, address, 0))
        } else {
            Ok(self.op(MirOp::Load, lane, p, 0))
        }
    }
    fn shuffle(&mut self, lhs: ExprId, rhs: ExprId, mask: &[i32], result_ty: Ty) -> Result<Reg> {
        let ty = self.a.expr(lhs).ty;
        let kind = self.cx.lane(ty)?;
        let CirType::Vector { elem, lanes } = self.cx.kind(ty) else {
            unreachable!()
        };
        let n = i32::from(lanes);
        if mask.iter().any(|&i| i < -1 || i >= 2 * n) {
            return Err("invalid vector shuffle mask".into());
        }
        let x = self.expr(lhs)?;
        let y = self.expr(rhs)?;
        let x = self.expand_vector(x);
        let y = self.expand_vector(y);
        if n == 4 && kind.lanes() == 4 && mask.len() == 4 {
            let lanes = std::array::from_fn(|i| mask[i].max(0) as u8);
            return Ok(self.value(
                MirOp::SimdShuffle32,
                MirType::V128,
                x,
                y,
                pack_shuffle32(lanes),
            ));
        }
        let width = usize::from(kind.lanes());
        self.map_vector(result_ty, |this, off| {
            let mut result = this.zero(MirType::V128);
            let start = off as usize / usize::from(kind.lane_bytes());
            for (i, &j) in mask.iter().skip(start).take(width).enumerate() {
                if j < 0 {
                    continue;
                }
                let index = (j % n) as usize;
                let src = this.vector_chunk(if j < n { x } else { y }, (index / width * 16) as u64);
                let lane = this.value(
                    MirOp::SimdExtractLane,
                    this.cx.reg(elem)?,
                    src,
                    0,
                    pack_simd_lane_idx((index % width) as u8, kind),
                );
                result = this.value(
                    MirOp::SimdInsertLane,
                    MirType::V128,
                    result,
                    lane,
                    pack_simd_lane_idx(i as u8, kind),
                );
            }
            Ok(result)
        })
    }

    fn direct(&self, callee: ExprId) -> Option<DeclId> {
        match self.a.expr(callee).kind {
            E::GlobalRef(id) if matches!(self.a.decl(id), CirDecl::Function { .. }) => Some(id),
            E::Cast {
                kind: CastKind::FuncToPtrDecay,
                src,
                ..
            }
            | E::Unary {
                op: UnaryOp::AddrOf,
                operand: src,
            } => self.direct(src),
            _ => None,
        }
    }
    fn call(&mut self, callee: ExprId, args: &[ExprId]) -> Result<Reg> {
        let mut cx = self.cx;
        let (op, fn_reg, sig) = if let Some(d) = self.direct(callee) {
            let CirDecl::Function {
                sig, exec_space, ..
            } = *self.a.decl(d)
            else {
                unreachable!()
            };
            if matches!(exec_space, Space::Device | Space::GlobalKernel) {
                cx.target = TargetArch::Ptx;
            }
            (MirOp::Call, self.symbol(cx.name(d)), sig)
        } else {
            let ty = self.a.expr(callee).ty;
            let CirType::Func(sig) = cx.kind(cx.pointee(ty).unwrap_or(ty)) else {
                return Err("not a function pointer".into());
            };
            (MirOp::CallIndirect, self.expr(callee)?, sig)
        };
        let sig = cx.types.func_sig(sig);
        let extras: Vec<_> = args
            .get(sig.params.len()..)
            .ok_or("too few call arguments")?
            .iter()
            .map(|&id| {
                let ty = self.a.expr(id).ty;
                match cx.kind(ty) {
                    CirType::Float { bits: 32, .. } => Types::F64,
                    CirType::Int { bits: 8 | 16, .. } | CirType::Bool => Types::I32,
                    _ => ty,
                }
            })
            .collect();
        let abi = cx.signature(sig, &extras)?;
        let mut staged = Vec::with_capacity(abi.slots.len());
        let mut sret = None;
        if abi.sret {
            let buffer = self.temp(abi.result)?;
            sret = Some(buffer);
            staged.push(Self::argument(buffer, MirType::Ptr, 0, true));
        }
        // Capture all argument values first. In particular a nested Call
        // must not overwrite an earlier argument's physical register.
        for (&expr, &Parameter { ty, pass, index: i }) in args.iter().zip(&abi.params) {
            for slot in &abi.slots[staged.len()..usize::from(i)] {
                let mt = slot.reg_type();
                let pad = self.zero(mt);
                staged.push(Self::argument(pad, mt, staged.len() as u16, false));
            }
            let mut v = if matches!(cx.kind(ty), CirType::Ref { .. }) {
                self.reference(expr)?
            } else {
                self.expr(expr)?
            };
            if let Passing::Aggregate {
                size,
                align,
                offset,
                desc,
            } = pass
            {
                if size > MirInst::MAX_CALL_ARG_STRUCT_BYTES {
                    return Err("oversize by-value call argument".into());
                }
                let ptr = self.snapshot(v, ty)?;
                let ptr = self.offset(ptr, offset.into());
                staged.push(MirInst::call_arg_struct_with_abi(ptr, i, size, align, desc));
                continue;
            }
            let mt = pass.reg_type();
            v = match pass {
                Passing::Scalar(_) => self.cast(v, mt)?,
                Passing::ByRef { copy: true } => self.snapshot(v, ty)?,
                Passing::ByRef { copy: false } => v,
                Passing::Wrapped(_) => self.op(MirOp::Load, mt, v, 0),
                Passing::Homogeneous(_, count) => {
                    for k in 0..u16::from(count) {
                        let p = self.offset(v, u64::from(k) * u64::from(mt.byte_size()));
                        let value = self.op(MirOp::Load, mt, p, 0);
                        staged.push(Self::argument(value, mt, i + k, false));
                    }
                    continue;
                }
                Passing::Aggregate { .. } => unreachable!(),
                Passing::Ignore => continue,
            };
            staged.push(Self::argument(v, mt, i, false));
        }
        // Call.src1 combines a 16-bit slot ID with the small return descriptor.
        let mut packed = 0;
        if let Some(d) = abi.desc {
            let slot = narrow_index(self.f.stack_slots.len())?;
            self.stack(cx.size(abi.result)?, d.align(), true)?;
            packed = (u32::from(slot) << 16) | u32::from(d.encode_u16());
        }
        debug_assert_eq!(staged.len(), abi.slots.len());
        let count = narrow_index(staged.len())?;
        for inst in staged {
            self.emit(inst);
        }
        let dst = self.value(op, abi.ret, fn_reg, packed, count);
        if let Some((t, n)) = abi.ret_group {
            let ptr = self.temp(abi.result)?;
            self.transfer_group(ptr, t, n, true)?;
            return Ok(ptr);
        }
        if let Some(p) = sret {
            return Ok(p);
        }
        if abi.ret_offset != 0 {
            let p = self.temp(abi.result)?;
            let tail = self.offset(p, abi.ret_offset.into());
            self.memory(
                tail,
                Some(dst),
                cx.size(abi.result)? - abi.ret_offset,
                false,
            )?;
            return Ok(p);
        }
        if cx.aggregate(abi.result) && abi.desc.is_none() {
            let p = self.temp(abi.result)?;
            if dst != NO_VREG {
                self.store(p, dst, abi.ret);
            }
            return Ok(p);
        }
        Ok(dst)
    }
    fn argument(src0: Reg, ty: MirType, aux: u16, sret: bool) -> MirInst {
        MirInst {
            op: MirOp::CallArg,
            ty,
            dst: NO_VREG,
            src0,
            src1: sret.into(),
            aux,
        }
    }
    fn builtin(&mut self, b: BuiltinId, args: &[ExprId], ty: MirType) -> Result<Reg> {
        use BitIntrinsicKind as Bit;
        use BuiltinId::*;
        match (b, args) {
            (FpTest { op, bits }, &[arg]) => return self.fp_test(op, bits, arg),
            (
                StackAlloc {
                    align,
                    scoped,
                    zeroed,
                },
                &[amount],
            ) => {
                return self.stack_alloc(amount, align, scoped, zeroed);
            }
            (FrameAddress | ReturnAddress, []) if self.cx.target != TargetArch::Ptx => {
                return Ok(self.value(
                    MirOp::StackAddr,
                    MirType::Ptr,
                    0,
                    0,
                    if b == FrameAddress {
                        STACK_FRAME_ADDRESS
                    } else {
                        STACK_RETURN_ADDRESS
                    },
                ));
            }
            _ => (),
        }
        if self.cx.target == TargetArch::Ptx
            && let Some(result) = self.device_builtin(b, args, ty)?
        {
            return Ok(result);
        }
        if let Expect = b
            && let Some(&first) = args.first()
        {
            return self.expr(first);
        }
        let op = match b {
            Clz => Some(Bit::Clz32),
            Clzll => Some(Bit::Clz64),
            Ctz => Some(Bit::Ctz32),
            Ctzll => Some(Bit::Ctz64),
            Popcount => Some(Bit::Popcnt32),
            Popcountll => Some(Bit::Popcnt64),
            Bswap32 => Some(Bit::Bswap32),
            Bswap64 => Some(Bit::Bswap64),
            _ => None,
        };
        if let Some(op) = op
            && let [arg] = args
        {
            let v = self.expr(*arg)?;
            return Ok(self.value(MirOp::BitIntrinsic, ty, v, 0, op as u16));
        }
        let name = match b {
            Custom(id) => self.a.get_str(id),
            Memcpy => "memcpy",
            Memmove => "memmove",
            Memset => "memset",
            Fabs => "fabs",
            Fabsf => "fabsf",
            Sqrt => "sqrt",
            Sqrtf => "sqrtf",
            Fma => "fma",
            Fmaf => "fmaf",
            _ => return Err(format!("unsupported CIR builtin: {b:?}")),
        };
        let sym = self.symbol(name);
        let mut staged = Vec::with_capacity(args.len());
        for &arg in args {
            let v = self.expr(arg)?;
            staged.push(Self::argument(
                v,
                self.ty(v),
                narrow_index(staged.len())?,
                false,
            ));
        }
        for inst in staged {
            self.emit(inst);
        }
        Ok(self.value(MirOp::Call, ty, sym, 0, narrow_index(args.len())?))
    }
}
