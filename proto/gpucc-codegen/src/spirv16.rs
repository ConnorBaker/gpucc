#![forbid(unsafe_code)]
//! Structured Vulkan 1.4 compute kernels, emitted directly as SPIR-V 1.6.
//!
//! A kernel with parameters owns one `PushConstant` block. Device addresses are
//! byte-valued `U64`s until the memory operation. The caller is responsible
//! for providing valid ranges, the promised alignment, and appropriate device
//! features and limits. No descriptor sets, assembler, or runtime are needed.
//!
//! The input uses typed mutable registers. Emission gives every definition a
//! fresh SSA ID, joins differing values with phis at selection merges, and
//! inserts loop-header phis for the outer registers assigned by the body.
//! A register first defined inside an arm or loop is local to that scope.

use std::collections::{BTreeMap, BTreeSet};

use rustc_hash::FxHashMap;

use crate::isa::{SPIRV16_ISA, Spirv16Isa};

pub const MAGIC: u32 = 0x0723_0203;
pub const VERSION: u32 = 0x0001_0600;

pub type Reg = u32;

/// Integer types are bit patterns (unsigned except for explicitly signed
/// operators). V4I32 has four U32 lanes. Push constants use base alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Type {
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    V4I32,
    V4F32,
}

impl Type {
    pub const fn bytes(self) -> u32 {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::U32 | Self::F32 => 4,
            Self::U64 | Self::F64 => 8,
            Self::V4I32 | Self::V4F32 => Spirv16Isa::VECTOR_BITS / 8,
        }
    }
    fn float(self) -> bool {
        matches!(self, Self::F32 | Self::F64 | Self::V4F32)
    }
    fn vector(self) -> bool {
        matches!(self, Self::V4I32 | Self::V4F32)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum BuiltIn {
    WorkgroupId = 26,
    LocalInvocationId = 27,
    GlobalInvocationId = 28,
}

/// Operands must have identical types. Arithmetic is component-wise;
/// `Div` is unsigned or floating, `SDiv` is signed. `SRem` takes the sign
/// of the dividend (SPIR-V `OpSRem`, not `OpSMod`). As in SPIR-V, shift
/// counts must be smaller than the width of the lane, and integer divisors
/// must be nonzero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    SDiv,
    URem,
    SRem,
    And,
    Or,
    Xor,
    Shl,
    LShr,
    AShr,
}

/// Scalar condition re-evaluated at the point of the branch. Floating-point
/// comparisons are ordered. Use SLt/SLe for signed integer comparison.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compare {
    Eq(Reg, Reg),
    Ne(Reg, Reg),
    Lt(Reg, Reg),
    Le(Reg, Reg),
    SLt(Reg, Reg),
    SLe(Reg, Reg),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Expr {
    U8(u8),
    U16(u16),
    U32(u32),
    U64(u64),
    F32(f32),
    F64(f64),
    Copy(Reg),
    /// Read a zero-based member of the kernel's push-constant block.
    Param(u32),
    /// Extract component 0, 1 or 2 of a compute input.
    BuiltIn(BuiltIn, u32),
    Binary(Binary, Reg, Reg),
    /// Unsigned width conversion between scalar integer types.
    UConvert(Reg, Type),
    /// Broadcast U32 or F32 to four lanes.
    Splat(Reg),
    /// Read from a U64 byte address. `align` is a power of two in bytes,
    /// at least the scalar (or vector lane) width.
    Load {
        addr: Reg,
        ty: Type,
        align: u32,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub enum Statement {
    /// The first assignment declares the register's type. Subsequent writes
    /// in this scope or a nested scope must have that type.
    Set(Reg, Expr),
    /// Write to a U64 byte address; same alignment contract as [`Expr::Load`].
    Store { addr: Reg, value: Reg, align: u32 },
    If {
        test: Compare,
        then_body: Vec<Statement>,
        else_body: Vec<Statement>,
    },
    /// Single-latch pre-test loop. A counted loop is a `While` with a
    /// `Lt(index, bound)` test and a final assignment to `index`.
    While { test: Compare, body: Vec<Statement> },
}

#[derive(Clone, Debug, PartialEq)]
pub struct SpirvKernel {
    pub name: String,
    pub local_size: [u32; 3],
    pub params: Vec<Type>,
    pub body: Vec<Statement>,
}

impl SpirvKernel {
    /// Byte offsets shared by the host serializer and OpMemberDecorate.
    pub fn push_constant_offsets(&self) -> Result<Vec<u32>, String> {
        if self.params.len() > 16_383 {
            return Err("too many members in push-constant block".into());
        }
        let mut end = 0u32;
        Ok(self
            .params
            .iter()
            .map(|ty| {
                let size = ty.bytes();
                let offset = end.next_multiple_of(size);
                end = offset + size;
                offset
            })
            .collect())
    }
}

/// Emit one complete module. The returned words are numerical u32s; use
/// `u32::to_le_bytes` to serialize to a little-endian .spv file.
pub fn emit_spirv16(kernel: &SpirvKernel) -> Result<Vec<u32>, String> {
    SPIRV16_ISA.compile(kernel)
}

impl Spirv16Isa {
    pub fn compile(&self, kernel: &SpirvKernel) -> Result<Vec<u32>, String> {
        if kernel.name.is_empty() || kernel.name.contains('\0') || kernel.name.len() >= 65_535 {
            return Err("invalid SPIR-V entry point name".into());
        }
        if kernel.local_size.contains(&0)
            || kernel
                .local_size
                .iter()
                .try_fold(1u32, |n, &x| n.checked_mul(x))
                .is_none()
        {
            return Err("invalid compute local size".into());
        }
        let mut module = Module::new();
        module.declare_params(kernel)?;
        let void = module.declare(Op::TypeVoid, &[]);
        let signature = module.declare(Op::TypeFunction, &[void]);
        let main = module.id();
        op(&mut module.code, Op::Function, &[void, main, 0, signature]);
        let entry = module.id();
        module.label(entry);
        module.block(&kernel.body, &mut Env::new())?;
        op(&mut module.code, Op::Return, &[]);
        op(&mut module.code, Op::FunctionEnd, &[]);
        module.finish(kernel, main)
    }
}

// Numeric assignments from the unified SPIR-V 1.6 grammar.
#[derive(Clone, Copy)]
#[repr(u16)]
enum Op {
    MemoryModel = 14,
    EntryPoint = 15,
    ExecutionMode = 16,
    Capability = 17,
    TypeVoid = 19,
    TypeBool = 20,
    TypeInt = 21,
    TypeFloat = 22,
    TypeVector = 23,
    TypeStruct = 30,
    TypePointer = 32,
    TypeFunction = 33,
    Constant = 43,
    Function = 54,
    FunctionParameter = 55,
    FunctionEnd = 56,
    FunctionCall = 57,
    Variable = 59,
    Load = 61,
    Store = 62,
    AccessChain = 65,
    Decorate = 71,
    MemberDecorate = 72,
    CompositeConstruct = 80,
    CompositeExtract = 81,
    UConvert = 113,
    ConvertUToPtr = 120,
    IAdd = 128,
    FAdd = 129,
    ISub = 130,
    FSub = 131,
    IMul = 132,
    FMul = 133,
    UDiv = 134,
    SDiv = 135,
    FDiv = 136,
    UMod = 137,
    SRem = 138,
    IEqual = 170,
    INotEqual = 171,
    ULessThan = 176,
    SLessThan = 177,
    ULessThanEqual = 178,
    SLessThanEqual = 179,
    FOrdEqual = 180,
    FOrdNotEqual = 182,
    FOrdLessThan = 184,
    FOrdLessThanEqual = 188,
    ShiftRightLogical = 194,
    ShiftRightArithmetic = 195,
    ShiftLeftLogical = 196,
    BitwiseOr = 197,
    BitwiseXor = 198,
    BitwiseAnd = 199,
    Phi = 245,
    LoopMerge = 246,
    SelectionMerge = 247,
    Label = 248,
    Branch = 249,
    BranchConditional = 250,
    Return = 253,
    ReturnValue = 254,
}

const INPUT: u32 = 1;
const PUSH_CONSTANT: u32 = 9;
const PHYSICAL_STORAGE_BUFFER: u32 = 5349;
const ALIGNED: u32 = 2;

fn op(out: &mut Vec<u32>, opcode: Op, args: &[u32]) {
    debug_assert!(args.len() < u16::MAX as usize);
    out.push(((args.len() as u32 + 1) << 16) | opcode as u32);
    out.extend_from_slice(args);
}

type Id = u32;
#[derive(Clone, Copy, PartialEq, Eq)]
struct Value {
    id: Id,
    ty: Type,
}
type Env = BTreeMap<Reg, Value>;

fn read(env: &Env, reg: Reg) -> Result<Value, String> {
    env.get(&reg)
        .copied()
        .ok_or_else(|| format!("v{reg} used before definition or outside its scope"))
}

fn operands(env: &Env, a: Reg, b: Reg) -> Result<(Type, Id, Id), String> {
    let lhs = read(env, a)?;
    let rhs = read(env, b)?;
    if lhs.ty != rhs.ty {
        return Err(format!(
            "type mismatch: v{a} {:?}, v{b} {:?}",
            lhs.ty, rhs.ty
        ));
    }
    Ok((lhs.ty, lhs.id, rhs.id))
}

/// Intern tables are lookup-only; IDs, decorations and interfaces are always
/// appended in first-use order. Each logical module section has its own sink.
#[derive(Default)]
struct Module {
    next: Id,
    current: Id,
    capabilities: BTreeSet<u32>,
    interfaces: Vec<Id>,
    annotations: Vec<u32>,
    declarations: Vec<u32>,
    helpers: Vec<u32>,
    code: Vec<u32>,
    types: FxHashMap<Vec<u32>, Id>,
    constants: FxHashMap<(Type, u64), Id>,
    builtins: FxHashMap<BuiltIn, Id>,
    params: Vec<Type>,
    push: Id,
    accessors: FxHashMap<(Type, u32, bool), Id>,
}

impl Module {
    fn new() -> Self {
        Self {
            next: 1,
            // Shader, Int64, PhysicalStorageBufferAddresses (core since 1.5).
            capabilities: [1, 11, 5347].into(),
            ..Self::default()
        }
    }

    fn id(&mut self) -> Id {
        let id = self.next;
        self.next += 1;
        id
    }

    fn finish(self, kernel: &SpirvKernel, main: Id) -> Result<Vec<u32>, String> {
        if self.next > 0x3f_ffff {
            return Err("SPIR-V ID bound exceeded".into());
        }
        let mut words = vec![MAGIC, VERSION, 0, self.next, 0];
        for capability in self.capabilities {
            op(&mut words, Op::Capability, &[capability]);
        }
        op(&mut words, Op::MemoryModel, &[5348, 1]); // PhysicalStorageBuffer64 GLSL450
        let mut args = vec![5, main]; // GLCompute
        let mut name = kernel.name.as_bytes().to_vec();
        name.resize((name.len() + 1).next_multiple_of(4), 0);
        for bytes in name.chunks_exact(4) {
            args.push(u32::from_le_bytes(bytes.try_into().unwrap()));
        }
        args.extend(self.interfaces);
        op(&mut words, Op::EntryPoint, &args);
        let [x, y, z] = kernel.local_size;
        op(&mut words, Op::ExecutionMode, &[main, 17, x, y, z]); // LocalSize
        words.extend(self.annotations);
        words.extend(self.declarations);
        words.extend(self.helpers);
        words.extend(self.code);
        Ok(words)
    }

    fn declare(&mut self, opcode: Op, args: &[u32]) -> Id {
        let mut key = vec![opcode as u32];
        key.extend_from_slice(args);
        if let Some(&id) = self.types.get(&key) {
            return id;
        }
        let id = self.id();
        let mut operands = vec![id];
        operands.extend_from_slice(args);
        op(&mut self.declarations, opcode, &operands);
        self.types.insert(key, id);
        id
    }

    fn ty(&mut self, ty: Type) -> Id {
        match ty {
            Type::V4I32 | Type::V4F32 => {
                let lane = self.ty(if ty.float() { Type::F32 } else { Type::U32 });
                self.declare(Op::TypeVector, &[lane, 4])
            }
            Type::F32 | Type::F64 => {
                if ty == Type::F64 {
                    self.capabilities.insert(10);
                }
                self.declare(Op::TypeFloat, &[ty.bytes() * 8])
            }
            _ => {
                if ty == Type::U16 {
                    self.capabilities.insert(22);
                }
                if ty == Type::U8 {
                    self.capabilities.insert(39);
                }
                self.declare(Op::TypeInt, &[ty.bytes() * 8, 0])
            }
        }
    }

    fn constant(&mut self, ty: Type, bits: u64) -> Value {
        if let Some(&id) = self.constants.get(&(ty, bits)) {
            return Value { ty, id };
        }
        let tid = self.ty(ty);
        let id = self.id();
        let args = [tid, id, bits as u32, (bits >> 32) as u32];
        let len = if ty.bytes() == 8 { 4 } else { 3 };
        op(&mut self.declarations, Op::Constant, &args[..len]);
        self.constants.insert((ty, bits), id);
        Value { ty, id }
    }

    fn interface(&mut self, storage: u32, ty: Id) -> Id {
        let ptr = self.declare(Op::TypePointer, &[storage, ty]);
        let id = self.id();
        op(&mut self.declarations, Op::Variable, &[ptr, id, storage]);
        self.interfaces.push(id);
        id
    }

    fn declare_params(&mut self, kernel: &SpirvKernel) -> Result<(), String> {
        if kernel.params.is_empty() {
            return Ok(());
        }
        let offsets = kernel.push_constant_offsets()?;
        let mut members = Vec::new();
        for &ty in &kernel.params {
            // StoragePushConstant8 / StoragePushConstant16.
            if ty == Type::U8 {
                self.capabilities.insert(4450);
            }
            if ty == Type::U16 {
                self.capabilities.insert(4435);
            }
            members.push(self.ty(ty));
        }
        let structure = self.declare(Op::TypeStruct, &members);
        op(&mut self.annotations, Op::Decorate, &[structure, 2]); // Block
        for (i, offset) in offsets.into_iter().enumerate() {
            op(
                &mut self.annotations,
                Op::MemberDecorate,
                &[structure, i as u32, 35, offset],
            ); // Offset
        }
        self.params = kernel.params.clone();
        self.push = self.interface(PUSH_CONSTANT, structure);
        Ok(())
    }

    fn result(&mut self, opcode: Op, tid: Id, args: &[u32]) -> Id {
        let id = self.id();
        self.code
            .push(((args.len() as u32 + 3) << 16) | opcode as u32);
        self.code.extend([tid, id]);
        self.code.extend_from_slice(args);
        id
    }

    fn value(&mut self, opcode: Op, ty: Type, args: &[u32]) -> Value {
        let tid = self.ty(ty);
        Value {
            ty,
            id: self.result(opcode, tid, args),
        }
    }

    fn param(&mut self, index: u32) -> Result<Value, String> {
        let &ty = self
            .params
            .get(index as usize)
            .ok_or_else(|| format!("no push-constant member {index}"))?;
        let tid = self.ty(ty);
        let ptr = self.declare(Op::TypePointer, &[PUSH_CONSTANT, tid]);
        let member = self.constant(Type::U32, index.into());
        let addr = self.result(Op::AccessChain, ptr, &[self.push, member.id]);
        Ok(self.value(Op::Load, ty, &[addr]))
    }

    fn builtin(&mut self, builtin: BuiltIn, component: u32) -> Result<Value, String> {
        if component >= 3 {
            return Err("builtin component out of range".into());
        }
        let lane = self.ty(Type::U32);
        let vector = self.declare(Op::TypeVector, &[lane, 3]);
        let input = if let Some(&id) = self.builtins.get(&builtin) {
            id
        } else {
            let id = self.interface(INPUT, vector);
            op(
                &mut self.annotations,
                Op::Decorate,
                &[id, 11, builtin as u32],
            );
            self.builtins.insert(builtin, id);
            id
        };
        let xyz = self.result(Op::Load, vector, &[input]);
        Ok(self.value(Op::CompositeExtract, Type::U32, &[xyz, component]))
    }

    // Aliased/Restrict must decorate a memory object declaration, *not* an
    // OpConvertUToPtr result. Use one inline accessor per type/direction/
    // alignment so the physical pointer is an OpFunctionParameter. Assume
    // aliasing even across different kernel arguments; do not invent noalias.
    fn accessor(&mut self, ty: Type, align: u32, store: bool) -> (Id, Id, Id) {
        // StorageBuffer8BitAccess / StorageBuffer16BitAccess.
        if ty == Type::U8 {
            self.capabilities.insert(4448);
        }
        if ty == Type::U16 {
            self.capabilities.insert(4433);
        }
        let data = self.ty(ty);
        let ptr = self.declare(Op::TypePointer, &[PHYSICAL_STORAGE_BUFFER, data]);
        let ret = if store {
            self.declare(Op::TypeVoid, &[])
        } else {
            data
        };
        let key = (ty, align, store);
        if let Some(&id) = self.accessors.get(&key) {
            return (id, ptr, ret);
        }
        let args = [ret, ptr, data];
        let sig = self.declare(Op::TypeFunction, &args[..if store { 3 } else { 2 }]);
        let id = self.id();
        let param = self.id();
        let value = self.id();
        let entry = self.id();
        op(&mut self.annotations, Op::Decorate, &[param, 20]); // Aliased
        let body = &mut self.helpers;
        op(body, Op::Function, &[ret, id, 1, sig]); // Inline
        op(body, Op::FunctionParameter, &[ptr, param]);
        if store {
            op(body, Op::FunctionParameter, &[data, value]);
        }
        op(body, Op::Label, &[entry]);
        if store {
            op(body, Op::Store, &[param, value, ALIGNED, align]);
            op(body, Op::Return, &[]);
        } else {
            op(body, Op::Load, &[data, value, param, ALIGNED, align]);
            op(body, Op::ReturnValue, &[value]);
        }
        op(body, Op::FunctionEnd, &[]);
        self.accessors.insert(key, id);
        (id, ptr, ret)
    }

    fn access(
        &mut self,
        addr: Value,
        ty: Type,
        align: u32,
        store: Option<Id>,
    ) -> Result<Id, String> {
        if addr.ty != Type::U64 {
            return Err("physical address must be U64".into());
        }
        // VUID-StandaloneSpirv-PhysicalStorageBuffer64-06314: the Aligned
        // operand must cover the largest scalar type in the access.
        let scalar_bytes = if ty.vector() { 4 } else { ty.bytes() };
        if !align.is_power_of_two() || align < scalar_bytes {
            return Err(format!(
                "invalid physical access alignment {align} for {ty:?}"
            ));
        }
        let (func, ptr, ret) = self.accessor(ty, align, store.is_some());
        let p = self.result(Op::ConvertUToPtr, ptr, &[addr.id]);
        Ok(match store {
            Some(id) => self.result(Op::FunctionCall, ret, &[func, p, id]),
            None => self.result(Op::FunctionCall, ret, &[func, p]),
        })
    }

    fn expr(&mut self, expr: Expr, env: &Env) -> Result<Value, String> {
        Ok(match expr {
            Expr::U8(v) => self.constant(Type::U8, v.into()),
            Expr::U16(v) => self.constant(Type::U16, v.into()),
            Expr::U32(v) => self.constant(Type::U32, v.into()),
            Expr::U64(v) => self.constant(Type::U64, v),
            Expr::F32(v) => self.constant(Type::F32, v.to_bits().into()),
            Expr::F64(v) => self.constant(Type::F64, v.to_bits()),
            Expr::Copy(v) => read(env, v)?,
            Expr::Param(i) => self.param(i)?,
            Expr::BuiltIn(b, c) => self.builtin(b, c)?,
            Expr::Binary(bin, a, b) => {
                use Binary::*;
                let (ty, lhs, rhs) = operands(env, a, b)?;
                let opcode = match (bin, ty.float()) {
                    (Add, false) => Op::IAdd,
                    (Add, true) => Op::FAdd,
                    (Sub, false) => Op::ISub,
                    (Sub, true) => Op::FSub,
                    (Mul, false) => Op::IMul,
                    (Mul, true) => Op::FMul,
                    (Div, false) => Op::UDiv,
                    (Div, true) => Op::FDiv,
                    (SDiv, false) => Op::SDiv,
                    (URem, false) => Op::UMod,
                    (SRem, false) => Op::SRem,
                    (And, false) => Op::BitwiseAnd,
                    (Or, false) => Op::BitwiseOr,
                    (Xor, false) => Op::BitwiseXor,
                    (Shl, false) => Op::ShiftLeftLogical,
                    (LShr, false) => Op::ShiftRightLogical,
                    (AShr, false) => Op::ShiftRightArithmetic,
                    _ => return Err(format!("invalid {bin:?} on {ty:?}")),
                };
                self.value(opcode, ty, &[lhs, rhs])
            }
            Expr::UConvert(reg, ty) => {
                let src = read(env, reg)?;
                if src.ty.float() || ty.float() || src.ty.vector() || ty.vector() {
                    return Err("UConvert requires scalar integers".into());
                }
                if src.ty == ty {
                    src
                } else {
                    self.value(Op::UConvert, ty, &[src.id])
                }
            }
            Expr::Splat(reg) => {
                let lane = read(env, reg)?;
                let ty = match lane.ty {
                    Type::U32 => Type::V4I32,
                    Type::F32 => Type::V4F32,
                    _ => return Err("Splat requires U32 or F32".into()),
                };
                self.value(Op::CompositeConstruct, ty, &[lane.id; 4])
            }
            Expr::Load { addr, ty, align } => {
                let id = self.access(read(env, addr)?, ty, align, None)?;
                Value { id, ty }
            }
        })
    }

    fn condition(&mut self, test: Compare, env: &Env) -> Result<Id, String> {
        use Compare::*;
        let (Eq(a, b) | Ne(a, b) | Lt(a, b) | Le(a, b) | SLt(a, b) | SLe(a, b)) = test;
        let (ty, lhs, rhs) = operands(env, a, b)?;
        if ty.vector() {
            return Err("a branch condition must be scalar".into());
        }
        let opcode = match (test, ty.float()) {
            (Eq(..), false) => Op::IEqual,
            (Eq(..), true) => Op::FOrdEqual,
            (Ne(..), false) => Op::INotEqual,
            (Ne(..), true) => Op::FOrdNotEqual,
            (Lt(..), false) => Op::ULessThan,
            (Lt(..), true) => Op::FOrdLessThan,
            (Le(..), false) => Op::ULessThanEqual,
            (Le(..), true) => Op::FOrdLessThanEqual,
            (SLt(..), false) => Op::SLessThan,
            (SLe(..), false) => Op::SLessThanEqual,
            _ => return Err("signed comparison requires integers".into()),
        };
        let bool_ty = self.declare(Op::TypeBool, &[]);
        Ok(self.result(opcode, bool_ty, &[lhs, rhs]))
    }

    fn label(&mut self, id: Id) {
        op(&mut self.code, Op::Label, &[id]);
        self.current = id;
    }

    fn branch(&mut self, target: Id) {
        op(&mut self.code, Op::Branch, &[target]);
    }

    fn block(&mut self, stmts: &[Statement], env: &mut Env) -> Result<(), String> {
        for stmt in stmts {
            match stmt {
                Statement::Set(reg, expr) => {
                    let val = self.expr(*expr, env)?;
                    if env.get(reg).is_some_and(|old| old.ty != val.ty) {
                        return Err(format!("type-changing assignment to v{reg}"));
                    }
                    env.insert(*reg, val);
                }
                Statement::Store { addr, value, align } => {
                    let data = read(env, *value)?;
                    self.access(read(env, *addr)?, data.ty, *align, Some(data.id))?;
                }
                Statement::If {
                    test,
                    then_body,
                    else_body,
                } => {
                    self.selection(*test, then_body, else_body, env)?;
                }
                Statement::While { test, body } => self.while_loop(*test, body, env)?,
            }
        }
        Ok(())
    }

    fn selection(
        &mut self,
        test: Compare,
        then_body: &[Statement],
        else_body: &[Statement],
        env: &mut Env,
    ) -> Result<(), String> {
        let cond = self.condition(test, env)?;
        let yes = self.id();
        let no = self.id();
        let merge = self.id();
        op(&mut self.code, Op::SelectionMerge, &[merge, 0]);
        op(&mut self.code, Op::BranchConditional, &[cond, yes, no]);
        self.label(yes);
        let mut a = env.clone();
        self.block(then_body, &mut a)?;
        let a_end = self.current; // nested constructs can change the predecessor
        self.branch(merge);
        self.label(no);
        let mut b = env.clone();
        self.block(else_body, &mut b)?;
        let b_end = self.current;
        self.branch(merge);
        self.label(merge);
        for (reg, value) in env {
            let lhs = a[reg];
            let rhs = b[reg];
            *value = if lhs == rhs {
                lhs
            } else {
                self.value(Op::Phi, value.ty, &[lhs.id, a_end, rhs.id, b_end])
            };
        }
        Ok(())
    }

    fn while_loop(
        &mut self,
        test: Compare,
        body: &[Statement],
        env: &mut Env,
    ) -> Result<(), String> {
        let preheader = self.current;
        let header = self.id();
        let first = self.id();
        let latch = self.id();
        let merge = self.id();
        self.branch(header);
        self.label(header);
        let mut writes = BTreeSet::new();
        assigned(body, &mut writes);
        let mut fixups = Vec::new();
        for reg in writes {
            if let Some(value) = env.get_mut(&reg) {
                // Only the latch's value ID is forward-referenced. Its defining
                // block always dominates the unique continue block.
                *value = self.value(Op::Phi, value.ty, &[value.id, preheader, 0, latch]);
                fixups.push((reg, self.code.len() - 2));
            }
        }
        let cond = self.condition(test, env)?;
        op(&mut self.code, Op::LoopMerge, &[merge, latch, 0]);
        op(&mut self.code, Op::BranchConditional, &[cond, first, merge]);
        self.label(first);
        let mut inner = env.clone();
        self.block(body, &mut inner)?;
        self.branch(latch);
        self.label(latch);
        for (reg, word) in fixups {
            self.code[word] = inner[&reg].id;
        }
        self.branch(header);
        // The zero-trip path also uses the header values, never body locals.
        self.label(merge);
        Ok(())
    }
}

fn assigned(body: &[Statement], out: &mut BTreeSet<Reg>) {
    for stmt in body {
        match stmt {
            Statement::Set(reg, _) => {
                out.insert(*reg);
            }
            Statement::Store { .. } => {}
            Statement::If {
                then_body,
                else_body,
                ..
            } => {
                assigned(then_body, out);
                assigned(else_body, out);
            }
            Statement::While { body, .. } => assigned(body, out),
        }
    }
}
