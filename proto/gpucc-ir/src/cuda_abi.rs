//! Single-Source CUDA (`.cu`) Runtime ABI (`libcudart`), Host Launch Stubs,
//! `.init_array` Fatbin Registration, Device Intrinsics & Inline PTX `asm`.
//!
//! Grounded directly in RFC-0001 §5 and verified against `aarch64-linux`
//! `libcudart.so.13.5.76` disassembly on NVIDIA DGX Spark (Grace + GB10 `sm_121`):
//!
//! 1. **12-Byte `dim3 { uint32_t x, y, z; }` Calling Convention**:
//!    On **BOTH Linux AAPCS64 (`aarch64`) AND System V AMD64 (`x86_64`)**, a 12-byte
//!    integer aggregate `{ u32 x, u32 y, u32 z }` is passed by value in **two 64-bit GPRs**:
//!    - `reg_lo = (x as u64) | ((y as u64) << 32)` (`x0`/`x2` on `aarch64`; `rdi`/`rdx` on `x86_64`)
//!    - `reg_hi = z as u64` (`x1`/`x3` on `aarch64`; `rsi`/`rcx` on `x86_64`)
//!    Both `__cudaPushCallConfiguration(dim3 grid, dim3 block, size_t smem, void* stream)`
//!    and `cudaLaunchKernel(const void* fn, dim3 grid, dim3 block, void** args, size_t smem, void* stream)`
//!    use this exact two-GPR `dim3` representation.
//! 2. **Host Launch Stubs**:
//!    Synthesizes a host `MirFunc` for every `__global__` kernel under its exact symbol name:
//!    pops launch config via `__cudaPopCallConfiguration(&grid, &block, &smem, &stream)`,
//!    stages addresses of incoming parameters into a stack `void* args[K]` array, and calls
//!    `cudaLaunchKernel(&<kernel_host_stub>, grid_lo, grid_hi, block_lo, block_hi, args, smem, stream)`.
//! 3. **`.init_array` Module Registration Constructor & Destructor**:
//!    Synthesizes `__cuda_module_ctor_<id>` (placed in `.init_array`, `SHT_INIT_ARRAY`) and
//!    `__cuda_module_dtor_<id>` calling `__cudaRegisterFatBinary`, `__cudaRegisterFunction`,
//!    `__cudaRegisterVar`, `__cudaRegisterFatBinaryEnd`, `atexit`, and `__cudaUnregisterFatBinary`
//!    (or a per-TU `__gpucc_register_rdc_<mod_id>(void** handle)` hook when `rdc == true`).

use crate::mir::{
    EmbeddedFatbin, ExecSpace, GlobalSectionKind, MirBlock, MirCond, MirConstVar, MirExtern,
    MirFunc, MirGlobalVar, MirInst, MirModule, MirOp, MirStackSlot, MirType, NO_VREG, SymLinkage,
};

/// Default fatbin wrapper symbol referenced by `__cuda_module_ctor`.
pub const DEFAULT_FATBIN_WRAPPER_SYMBOL: &str = "__gpucc_fatbin_wrapper";

/// Prefix for per-TU `-fgpu-rdc` registration callbacks invoked by a device-linked `dlink.o`.
pub const RDC_REGISTER_CALLBACK_PREFIX: &str = "__gpucc_register_rdc";

// Canonical internal device intrinsic callee names.
pub const PTX_INTRIN_SYNCTHREADS: &str = "__gpucc_ptx_syncthreads";
pub const PTX_INTRIN_THREADFENCE: &str = "__gpucc_ptx_threadfence";
pub const PTX_INTRIN_THREADFENCE_BLOCK: &str = "__gpucc_ptx_threadfence_block";
pub const PTX_INTRIN_SYNCWARP: &str = "__gpucc_ptx_syncwarp";

pub const PTX_INTRIN_SHFL_IDX_B32: &str = "__gpucc_ptx_shfl_idx_b32";
pub const PTX_INTRIN_SHFL_IDX_F32: &str = "__gpucc_ptx_shfl_idx_f32";
pub const PTX_INTRIN_SHFL_DOWN_B32: &str = "__gpucc_ptx_shfl_down_b32";
pub const PTX_INTRIN_SHFL_DOWN_F32: &str = "__gpucc_ptx_shfl_down_f32";
pub const PTX_INTRIN_SHFL_XOR_B32: &str = "__gpucc_ptx_shfl_xor_b32";
pub const PTX_INTRIN_SHFL_XOR_F32: &str = "__gpucc_ptx_shfl_xor_f32";

pub const PTX_INTRIN_ATOMIC_ADD_S32: &str = "__gpucc_ptx_atomic_add_s32";
pub const PTX_INTRIN_ATOMIC_ADD_U32: &str = "__gpucc_ptx_atomic_add_u32";
pub const PTX_INTRIN_ATOMIC_ADD_F32: &str = "__gpucc_ptx_atomic_add_f32";
pub const PTX_INTRIN_ATOMIC_MAX_S32: &str = "__gpucc_ptx_atomic_max_s32";
pub const PTX_INTRIN_ATOMIC_MAX_U32: &str = "__gpucc_ptx_atomic_max_u32";
pub const PTX_INTRIN_ATOMIC_MIN_S32: &str = "__gpucc_ptx_atomic_min_s32";
pub const PTX_INTRIN_ATOMIC_MIN_U32: &str = "__gpucc_ptx_atomic_min_u32";
pub const PTX_INTRIN_ATOMIC_EXCH_B32: &str = "__gpucc_ptx_atomic_exch_b32";
pub const PTX_INTRIN_ATOMIC_EXCH_F32: &str = "__gpucc_ptx_atomic_exch_f32";
pub const PTX_INTRIN_ATOMIC_CAS_B32: &str = "__gpucc_ptx_atomic_cas_b32";

pub const PTX_INTRIN_FMAF: &str = "__gpucc_ptx_fmaf";
pub const PTX_INTRIN_SQRTF: &str = "__gpucc_ptx_sqrtf";
pub const PTX_INTRIN_RSQRTF: &str = "__gpucc_ptx_rsqrtf";
pub const PTX_INTRIN_FABSF: &str = "__gpucc_ptx_fabsf";

pub const PTX_INLINE_ASM_PREFIX: &str = "__gpucc_inline_asm_";

/// Configuration for synthesizing CUDA host launch stubs and `.init_array` / RDC registration.
#[derive(Clone, Debug)]
pub struct CudaAbiConfig {
    /// Symbol name of the 24-byte `__fatBinC_Wrapper_t` in `.nvFatBinSegment`.
    pub fatbin_wrapper_symbol: String,
    /// Deterministic per-TU suffix (`_<hex>`) preventing symbol collisions across multi-TU links.
    pub module_id: String,
    /// When `true` (`-fgpu-rdc`), emits `STB_GLOBAL` `void __gpucc_register_rdc<module_id>(void** h)`
    /// instead of a local `.init_array` constructor (registration is triggered by `dlink.o` after `nvlink`!).
    pub rdc: bool,
    /// Optional raw fatbin container bytes (`0xBA55_ED50`) to attach to the host module.
    pub embedded_fatbin_bytes: Option<Vec<u8>>,
    /// Export `fatbin_wrapper_symbol` as `STB_GLOBAL` when embedding fatbin (default `false` => `STB_LOCAL`).
    pub global_embedded_wrapper: bool,
    /// Keep `__constant__` host shadow variables at their source linkage even when `rdc == false`.
    ///
    /// Non-RDC TUs own a private device image, so their host shadows default to `STB_LOCAL`
    /// (two non-RDC TUs may both define `__constant__ int c_lut[4];` without colliding in `ld`).
    /// Whole-program `-fgpu-rdc` links that still register through per-TU `.init_array`
    /// constructors (`rdc == false`) set this so `extern __constant__` resolves across TUs.
    pub export_constant_shadows: bool,
}

impl Default for CudaAbiConfig {
    fn default() -> Self {
        Self {
            fatbin_wrapper_symbol: DEFAULT_FATBIN_WRAPPER_SYMBOL.to_string(),
            module_id: "_tu0".to_string(),
            rdc: false,
            embedded_fatbin_bytes: None,
            global_embedded_wrapper: false,
            export_constant_shadows: false,
        }
    }
}

/// Deterministic 64-bit FNV-1a hex suffix for module-unique CUDA registration symbols.
pub fn deterministic_cuda_module_id(seed_label: &str) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in seed_label.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    format!("_{h:016x}")
}

/// Synthesize into `host_mir`:
/// 1. Host Launch Stubs for every `__global__` kernel in `device_mir`,
/// 2. Host `.bss`/`.data` shadow variables for every `__constant__` variable in `device_mir.const_vars`,
/// 3. Either `.init_array` constructor `__cuda_module_ctor<id>` + destructor `__cuda_module_dtor<id>`
///    (`rdc == false`) OR `STB_GLOBAL` `__gpucc_register_rdc<id>(void** handle)` (`rdc == true`),
/// 4. Optional embedded `.nv_fatbin` / `__nv_relfatbin` + `.nvFatBinSegment`.
pub fn synthesize_cuda_host_runtime(
    device_mir: &MirModule,
    host_mir: &mut MirModule,
    cfg: &CudaAbiConfig,
) {
    let kernels: Vec<&MirFunc> = device_mir
        .funcs
        .iter()
        .filter(|f| f.exec_space == ExecSpace::GlobalKernel)
        .collect();
    // Device-side names registered with `__cudaRegisterFunction` (module-unique for
    // `static __global__` kernels; must match the device entry-point names).
    let kernel_dev_names: Vec<String> = device_mir
        .funcs
        .iter()
        .zip(device_mir.device_symbols())
        .filter(|(f, _)| f.exec_space == ExecSpace::GlobalKernel)
        .map(|(_, sym)| sym)
        .collect();

    // 1. Synthesize Host Launch Stub for every `__global__` kernel not already present in `host_mir`.
    for kfunc in &kernels {
        if host_mir.funcs.iter().any(|hf| hf.name == kfunc.name) {
            continue;
        }
        let stub = build_kernel_host_launch_stub(kfunc);
        host_mir.funcs.push(stub);
    }

    // 2. Emit host shadow `.bss` / `.data` objects for `__constant__` variables so both
    //    `__cudaRegisterVar` and host `cudaMemcpyToSymbol(c_var, ...)` resolve `&c_var`.
    //    Without `-fgpu-rdc` every TU registers its shadow against its own private device image,
    //    so the shadow is `STB_LOCAL`: same-named `__constant__` variables in different non-RDC
    //    TUs must not collide as duplicate `STB_GLOBAL` definitions at host link time.
    let shadow_linkage_is_source = cfg.rdc || cfg.export_constant_shadows;
    for cvar in &device_mir.const_vars {
        if cvar.is_extern {
            ensure_host_extern(host_mir, &cvar.name, MirType::Ptr, Vec::new());
            continue;
        }
        if !host_mir.globals.iter().any(|d| d.name == cvar.name) {
            // Initialized shadows carry their data; uninitialized ones are zero-filled.
            host_mir.globals.push(MirGlobalVar {
                name: cvar.name.clone(),
                linkage: if shadow_linkage_is_source {
                    cvar.linkage
                } else {
                    SymLinkage::Local
                },
                section: if cvar.init_bytes.is_some() {
                    GlobalSectionKind::Data
                } else {
                    GlobalSectionKind::Bss
                },
                size: cvar.byte_size.max(1),
                align: cvar.align.max(8),
                init_bytes: cvar.init_bytes.clone().unwrap_or_default(),
                relocs: Vec::new(),
            });
        }
    }

    // 3. Attach optional embedded fatbin payload onto `host_mir`.
    if let Some(fb_bytes) = &cfg.embedded_fatbin_bytes {
        host_mir.embedded_fatbin = Some(EmbeddedFatbin {
            fatbin_bytes: fb_bytes.clone(),
            rdc: cfg.rdc,
            module_id: if cfg.rdc {
                Some(cfg.module_id.clone())
            } else {
                None
            },
            wrapper_symbol: cfg.fatbin_wrapper_symbol.clone(),
            global_wrapper: cfg.global_embedded_wrapper,
        });
    }

    // If there are no kernels, no defined constant vars, and no embedded fatbin, skip ctor emission.
    let defined_cvars: Vec<&MirConstVar> = device_mir
        .const_vars
        .iter()
        .filter(|v| !v.is_extern)
        .collect();
    if kernels.is_empty() && defined_cvars.is_empty() && cfg.embedded_fatbin_bytes.is_none() {
        return;
    }

    let mod_id = if cfg.module_id.starts_with('_') {
        cfg.module_id.clone()
    } else {
        format!("_{}", cfg.module_id)
    };

    if cfg.rdc {
        // `-fgpu-rdc`: emit `STB_GLOBAL` callback `void __gpucc_register_rdc_<mod_id>(void** handle)`
        // to be invoked by the `nvlink` device-linked `dlink.o` `.init_array` constructor!
        let cb_name = format!("{RDC_REGISTER_CALLBACK_PREFIX}{mod_id}");
        if !host_mir.funcs.iter().any(|f| f.name == cb_name) {
            let cb_func = build_rdc_register_callback(
                &cb_name,
                &kernels,
                &kernel_dev_names,
                &defined_cvars,
                &mut host_mir.rodata_strings,
            );
            host_mir.funcs.push(cb_func);
        }
    } else {
        // Standard non-RDC `.init_array` constructor + `atexit` destructor!
        let handle_sym = format!("__cuda_gpubin_handle{mod_id}");
        let dtor_name = format!("__cuda_module_dtor{mod_id}");
        let ctor_name = format!("__cuda_module_ctor{mod_id}");

        if !host_mir.globals.iter().any(|d| d.name == handle_sym) {
            host_mir.globals.push(MirGlobalVar {
                name: handle_sym.clone(),
                linkage: SymLinkage::Local,
                section: GlobalSectionKind::Bss,
                size: 8,
                align: 8,
                init_bytes: Vec::new(),
                relocs: Vec::new(),
            });
        }
        if !host_mir.funcs.iter().any(|f| f.name == dtor_name) {
            let dtor = build_cuda_module_dtor(&dtor_name, &handle_sym);
            host_mir.funcs.push(dtor);
        }
        if !host_mir.funcs.iter().any(|f| f.name == ctor_name) {
            let ctor = build_cuda_module_ctor(
                &ctor_name,
                &dtor_name,
                &handle_sym,
                &cfg.fatbin_wrapper_symbol,
                &kernels,
                &kernel_dev_names,
                &defined_cvars,
                &mut host_mir.rodata_strings,
            );
            host_mir.funcs.push(ctor);
        }
        if !host_mir.init_array_funcs.iter().any(|c| c == &ctor_name) {
            host_mir.init_array_funcs.push(ctor_name);
        }
    }
}

fn ensure_host_extern(
    host_mir: &mut MirModule,
    name: &str,
    ret_ty: MirType,
    param_tys: Vec<MirType>,
) {
    if !host_mir.externs.iter().any(|e| e.name == name) {
        host_mir.externs.push(MirExtern {
            name: name.to_string(),
            exec_space: ExecSpace::Host,
            ret_ty,
            param_tys,
            param_struct_layouts: Vec::new(),
            variadic: false,
            ret_struct_desc: None,
        });
    }
}

struct RawMirEmitter {
    vreg_types: Vec<MirType>,
    stack_slots: Vec<MirStackSlot>,
    call_symbols: Vec<String>,
    blocks: Vec<Vec<MirInst>>,
    cur_bb: usize,
}

impl RawMirEmitter {
    fn new(num_blocks: usize) -> Self {
        Self {
            vreg_types: Vec::new(),
            stack_slots: Vec::new(),
            call_symbols: Vec::new(),
            blocks: vec![Vec::new(); num_blocks],
            cur_bb: 0,
        }
    }

    fn vreg(&mut self, ty: MirType) -> u32 {
        let id = self.vreg_types.len() as u32;
        self.vreg_types.push(ty);
        id
    }

    fn slot(&mut self, size: u32, align: u32) -> u32 {
        let id = self.stack_slots.len() as u32;
        self.stack_slots.push(MirStackSlot { size, align });
        id
    }

    fn sym(&mut self, name: &str) -> u32 {
        if let Some(pos) = self.call_symbols.iter().position(|s| s == name) {
            return pos as u32;
        }
        let id = self.call_symbols.len() as u32;
        self.call_symbols.push(name.to_string());
        id
    }

    fn push(&mut self, inst: MirInst) {
        self.blocks[self.cur_bb].push(inst);
    }

    fn const_int(&mut self, ty: MirType, val: i64) -> u32 {
        let d = self.vreg(ty);
        self.push(MirInst::const_int(d, ty, val));
        d
    }

    fn stack_addr(&mut self, slot: u32) -> u32 {
        let d = self.vreg(MirType::Ptr);
        self.push(MirInst {
            op: MirOp::StackAddr,
            ty: MirType::Ptr,
            aux: 0,
            dst: d,
            src0: slot,
            src1: 0,
        });
        d
    }

    fn ptr_add_imm(&mut self, base: u32, byte_off: u32) -> u32 {
        if byte_off == 0 {
            return base;
        }
        let off = self.const_int(MirType::I64, byte_off as i64);
        let d = self.vreg(MirType::Ptr);
        self.push(MirInst {
            op: MirOp::PtrAdd,
            ty: MirType::Ptr,
            aux: 0,
            dst: d,
            src0: base,
            src1: off,
        });
        d
    }

    fn symbol_addr(&mut self, name: &str) -> u32 {
        let sid = self.sym(name);
        let d = self.vreg(MirType::Ptr);
        self.push(MirInst {
            op: MirOp::SymbolAddr,
            ty: MirType::Ptr,
            aux: 0,
            dst: d,
            src0: sid,
            src1: 0,
        });
        d
    }

    fn rodata_str_addr(&mut self, rodata_strings: &mut Vec<String>, text: &str) -> u32 {
        let str_idx = if let Some(pos) = rodata_strings.iter().position(|s| s == text) {
            pos as u32
        } else {
            let id = rodata_strings.len() as u32;
            rodata_strings.push(text.to_string());
            id
        };
        let d = self.vreg(MirType::Ptr);
        self.push(MirInst {
            op: MirOp::GlobalAddr,
            ty: MirType::Ptr,
            aux: 0,
            dst: d,
            src0: str_idx,
            src1: 0,
        });
        d
    }

    fn call(&mut self, callee: &str, args: &[u32], ret_ty: MirType) -> u32 {
        for (i, &av) in args.iter().enumerate() {
            let aty = self.vreg_types[av as usize];
            self.push(MirInst {
                op: MirOp::CallArg,
                ty: aty,
                aux: i as u16,
                dst: NO_VREG,
                src0: av,
                src1: 0,
            });
        }
        let sid = self.sym(callee);
        let dst = if ret_ty == MirType::Void {
            NO_VREG
        } else {
            self.vreg(ret_ty)
        };
        self.push(MirInst {
            op: MirOp::Call,
            ty: ret_ty,
            aux: args.len() as u16,
            dst,
            src0: sid,
            src1: 0,
        });
        dst
    }

    fn finish(
        self,
        name: String,
        linkage: SymLinkage,
        ret_ty: MirType,
        param_tys: Vec<MirType>,
        param_struct_layouts: Vec<Option<(u32, u32)>>,
    ) -> MirFunc {
        let mut insts = Vec::new();
        let mut blocks = Vec::with_capacity(self.blocks.len());
        for b_insts in self.blocks {
            let start = insts.len() as u32;
            let len = b_insts.len() as u32;
            let mut succs = Vec::new();
            if let Some(last) = b_insts.last() {
                match last.op {
                    MirOp::Br => succs.push(last.src0),
                    MirOp::BrCond => {
                        succs.push(last.src1);
                        if last.aux as u32 != last.src1 {
                            succs.push(last.aux as u32);
                        }
                    }
                    _ => {}
                }
            }
            insts.extend(b_insts);
            blocks.push(MirBlock {
                start_inst: start,
                inst_len: len,
                succs,
            });
        }
        MirFunc {
            name,
            exec_space: ExecSpace::Host,
            linkage,
            ret_ty,
            param_tys,
            param_struct_layouts,
            vreg_types: self.vreg_types,
            stack_slots: self.stack_slots,
             shared_vars: Vec::new(),
            inline_asms: Vec::new(),
            insts,
            blocks,
            call_symbols: self.call_symbols,
            has_sret: false,
            ret_struct_desc: None,
            launch_bounds: None,
        }
    }
}

/// Build the Host Launch Stub `MirFunc` for `__global__ void <kfunc.name>(...)`.
fn build_kernel_host_launch_stub(kfunc: &MirFunc) -> MirFunc {
    let mut e = RawMirEmitter::new(3);
    let num_params = kfunc.param_tys.len();

    let slot_grid = e.slot(16, 8);
    let slot_block = e.slot(16, 8);
    let slot_smem = e.slot(8, 8);
    let slot_stream = e.slot(8, 8);

    let mut param_slots = Vec::with_capacity(num_params);
    for (i, &pty) in kfunc.param_tys.iter().enumerate() {
        if let Some((sz, al)) = kfunc.param_struct_layouts.get(i).and_then(|x| *x) {
            // `ParamStructCopy` stores whole 64-bit ABI words: round the slot up to 8 bytes so a
            // 12-byte struct cannot spill 4 bytes into the neighbouring slot.
            param_slots.push(e.slot(sz.max(1).div_ceil(8) * 8, al.max(8)));
        } else {
            let b = pty.byte_size().max(4);
            param_slots.push(e.slot(b, b));
        }
    }
    let slot_args = if num_params > 0 {
        Some(e.slot((num_params as u32) * 8, 8))
    } else {
        None
    };

    // bb0: Spill all incoming ABI parameters into stack slots BEFORE calling `__cudaPopCallConfiguration`!
    e.cur_bb = 0;
    for (i, &pty) in kfunc.param_tys.iter().enumerate() {
        let p_addr = e.stack_addr(param_slots[i]);
        if let Some((sz, _)) = kfunc.param_struct_layouts.get(i).and_then(|x| *x) {
            e.push(MirInst {
                op: MirOp::ParamStructCopy,
                ty: MirType::Ptr,
                aux: i as u16,
                dst: NO_VREG,
                src0: p_addr,
                src1: sz,
            });
        } else {
            let pv = e.vreg(pty);
            e.push(MirInst {
                op: MirOp::Param,
                ty: pty,
                aux: 0,
                dst: pv,
                src0: i as u32,
                src1: 0,
            });
            e.push(MirInst {
                op: MirOp::Store,
                ty: pty,
                aux: 0,
                dst: NO_VREG,
                src0: p_addr,
                src1: pv,
            });
        }
    }

    // Zero upper 8 bytes of 16B `grid` and `block` slots (`[+8..+16] = 0`) so `[+8]` reads clean `u64` `z`,
    // plus zero `smem` and `stream`.
    let zero64 = e.const_int(MirType::U64, 0);
    let p_grid = e.stack_addr(slot_grid);
    let p_grid_hi_init = e.ptr_add_imm(p_grid, 8);
    e.push(MirInst {
        op: MirOp::Store,
        ty: MirType::U64,
        aux: 0,
        dst: NO_VREG,
        src0: p_grid_hi_init,
        src1: zero64,
    });

    let p_block = e.stack_addr(slot_block);
    let p_block_hi_init = e.ptr_add_imm(p_block, 8);
    e.push(MirInst {
        op: MirOp::Store,
        ty: MirType::U64,
        aux: 0,
        dst: NO_VREG,
        src0: p_block_hi_init,
        src1: zero64,
    });

    let p_smem = e.stack_addr(slot_smem);
    e.push(MirInst {
        op: MirOp::Store,
        ty: MirType::U64,
        aux: 0,
        dst: NO_VREG,
        src0: p_smem,
        src1: zero64,
    });

    let p_stream = e.stack_addr(slot_stream);
    e.push(MirInst {
        op: MirOp::Store,
        ty: MirType::U64,
        aux: 0,
        dst: NO_VREG,
        src0: p_stream,
        src1: zero64,
    });

    let pop_rc = e.call(
        "__cudaPopCallConfiguration",
        &[p_grid, p_block, p_smem, p_stream],
        MirType::I32,
    );
    let zero32 = e.const_int(MirType::I32, 0);
    let cond = e.vreg(MirType::I32);
    e.push(MirInst {
        op: MirOp::Cmp,
        ty: MirType::I32,
        aux: MirCond::Eq as u16,
        dst: cond,
        src0: pop_rc,
        src1: zero32,
    });
    e.push(MirInst {
        op: MirOp::BrCond,
        ty: MirType::Void,
        aux: 2, // else -> bb2 (early return)
        dst: NO_VREG,
        src0: cond,
        src1: 1, // then -> bb1 (launch)
    });

    // bb1: Stage `void* args[K] = { &param_0, ... }` and invoke `cudaLaunchKernel`!
    e.cur_bb = 1;
    let args_ptr = if let Some(s_args) = slot_args {
        let base = e.stack_addr(s_args);
        for (i, &p_slot) in param_slots.iter().enumerate() {
            let p_val_addr = e.stack_addr(p_slot);
            let elem_slot = e.ptr_add_imm(base, (i as u32) * 8);
            e.push(MirInst {
                op: MirOp::Store,
                ty: MirType::Ptr,
                aux: 0,
                dst: NO_VREG,
                src0: elem_slot,
                src1: p_val_addr,
            });
        }
        base
    } else {
        e.const_int(MirType::Ptr, 0)
    };

    let p_grid2 = e.stack_addr(slot_grid);
    let grid_lo = e.vreg(MirType::U64);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::U64,
        aux: 0,
        dst: grid_lo,
        src0: p_grid2,
        src1: 0,
    });
    let p_grid2_hi = e.ptr_add_imm(p_grid2, 8);
    let grid_hi = e.vreg(MirType::U64);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::U64,
        aux: 0,
        dst: grid_hi,
        src0: p_grid2_hi,
        src1: 0,
    });

    let p_block2 = e.stack_addr(slot_block);
    let block_lo = e.vreg(MirType::U64);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::U64,
        aux: 0,
        dst: block_lo,
        src0: p_block2,
        src1: 0,
    });
    let p_block2_hi = e.ptr_add_imm(p_block2, 8);
    let block_hi = e.vreg(MirType::U64);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::U64,
        aux: 0,
        dst: block_hi,
        src0: p_block2_hi,
        src1: 0,
    });

    let p_smem2 = e.stack_addr(slot_smem);
    let smem_val = e.vreg(MirType::U64);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::U64,
        aux: 0,
        dst: smem_val,
        src0: p_smem2,
        src1: 0,
    });

    let p_stream2 = e.stack_addr(slot_stream);
    let stream_val = e.vreg(MirType::Ptr);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::Ptr,
        aux: 0,
        dst: stream_val,
        src0: p_stream2,
        src1: 0,
    });

    let fn_addr = e.symbol_addr(&kfunc.name);
    let _ = e.call(
        "cudaLaunchKernel",
        &[
            fn_addr, grid_lo, grid_hi, block_lo, block_hi, args_ptr, smem_val, stream_val,
        ],
        MirType::I32,
    );
    e.push(MirInst {
        op: MirOp::Br,
        ty: MirType::Void,
        aux: 0,
        dst: NO_VREG,
        src0: 2,
        src1: 0,
    });

    // bb2: Return
    e.cur_bb = 2;
    e.push(MirInst {
        op: MirOp::Ret,
        ty: MirType::Void,
        aux: 0,
        dst: NO_VREG,
        src0: NO_VREG,
        src1: 0,
    });

    e.finish(
        kfunc.name.clone(),
        kfunc.linkage,
        MirType::Void,
        kfunc.param_tys.clone(),
        kfunc.param_struct_layouts.clone(),
    )
}

fn emit_entry_registrations(
    e: &mut RawMirEmitter,
    handle: u32,
    kernels: &[&MirFunc],
    kernel_dev_names: &[String],
    cvars: &[&MirConstVar],
    rodata_strings: &mut Vec<String>,
) {
    for (kfunc, dev_name) in kernels.iter().zip(kernel_dev_names) {
        let host_fn = e.symbol_addr(&kfunc.name);
        let dev_str = e.rodata_str_addr(rodata_strings, dev_name);
        let thread_limit = e.const_int(MirType::I32, -1);
        let null_p0 = e.const_int(MirType::Ptr, 0);
        let null_p1 = e.const_int(MirType::Ptr, 0);
        let null_p2 = e.const_int(MirType::Ptr, 0);
        let null_p3 = e.const_int(MirType::Ptr, 0);
        let null_p4 = e.const_int(MirType::Ptr, 0);
        let _ = e.call(
            "__cudaRegisterFunction",
            &[
                handle,
                host_fn,
                dev_str,
                dev_str,
                thread_limit,
                null_p0,
                null_p1,
                null_p2,
                null_p3,
                null_p4,
            ],
            MirType::Void,
        );
    }

    for cvar in cvars {
        let host_var = e.symbol_addr(&cvar.name);
        let dev_name = e.rodata_str_addr(rodata_strings, &cvar.name);
        let ext_flag = e.const_int(MirType::I32, 0);
        let sz_val = e.const_int(MirType::U64, (cvar.byte_size.max(1)) as i64);
        let const_flag = e.const_int(MirType::I32, 1);
        let global_flag = e.const_int(MirType::I32, 0);
        let _ = e.call(
            "__cudaRegisterVar",
            &[
                handle,
                host_var,
                dev_name,
                dev_name,
                ext_flag,
                sz_val,
                const_flag,
                global_flag,
            ],
            MirType::Void,
        );
    }
}

fn build_cuda_module_dtor(dtor_name: &str, handle_sym: &str) -> MirFunc {
    let mut e = RawMirEmitter::new(1);
    e.cur_bb = 0;
    let h_slot = e.symbol_addr(handle_sym);
    let h = e.vreg(MirType::Ptr);
    e.push(MirInst {
        op: MirOp::Load,
        ty: MirType::Ptr,
        aux: 0,
        dst: h,
        src0: h_slot,
        src1: 0,
    });
    let _ = e.call("__cudaUnregisterFatBinary", &[h], MirType::Void);
    e.push(MirInst {
        op: MirOp::Ret,
        ty: MirType::Void,
        aux: 0,
        dst: NO_VREG,
        src0: NO_VREG,
        src1: 0,
    });
    e.finish(
        dtor_name.to_string(),
        SymLinkage::Local,
        MirType::Void,
        Vec::new(),
        Vec::new(),
    )
}

fn build_cuda_module_ctor(
    ctor_name: &str,
    dtor_name: &str,
    handle_sym: &str,
    fatbin_wrapper_sym: &str,
    kernels: &[&MirFunc],
    kernel_dev_names: &[String],
    cvars: &[&MirConstVar],
    rodata_strings: &mut Vec<String>,
) -> MirFunc {
    let mut e = RawMirEmitter::new(1);
    e.cur_bb = 0;
    let wrap_addr = e.symbol_addr(fatbin_wrapper_sym);
    let handle = e.call("__cudaRegisterFatBinary", &[wrap_addr], MirType::Ptr);
    let h_slot = e.symbol_addr(handle_sym);
    e.push(MirInst {
        op: MirOp::Store,
        ty: MirType::Ptr,
        aux: 0,
        dst: NO_VREG,
        src0: h_slot,
        src1: handle,
    });

    emit_entry_registrations(&mut e, handle, kernels, kernel_dev_names, cvars, rodata_strings);

    let _ = e.call("__cudaRegisterFatBinaryEnd", &[handle], MirType::Void);
    let dtor_addr = e.symbol_addr(dtor_name);
    let _ = e.call("atexit", &[dtor_addr], MirType::I32);
    e.push(MirInst {
        op: MirOp::Ret,
        ty: MirType::Void,
        aux: 0,
        dst: NO_VREG,
        src0: NO_VREG,
        src1: 0,
    });
    e.finish(
        ctor_name.to_string(),
        SymLinkage::Local,
        MirType::Void,
        Vec::new(),
        Vec::new(),
    )
}

fn build_rdc_register_callback(
    cb_name: &str,
    kernels: &[&MirFunc],
    kernel_dev_names: &[String],
    cvars: &[&MirConstVar],
    rodata_strings: &mut Vec<String>,
) -> MirFunc {
    let mut e = RawMirEmitter::new(1);
    e.cur_bb = 0;
    let handle = e.vreg(MirType::Ptr);
    e.push(MirInst {
        op: MirOp::Param,
        ty: MirType::Ptr,
        aux: 0,
        dst: handle,
        src0: 0,
        src1: 0,
    });

    emit_entry_registrations(&mut e, handle, kernels, kernel_dev_names, cvars, rodata_strings);

    e.push(MirInst {
        op: MirOp::Ret,
        ty: MirType::Void,
        aux: 0,
        dst: NO_VREG,
        src0: NO_VREG,
        src1: 0,
    });
    e.finish(
        cb_name.to_string(),
        SymLinkage::Global,
        MirType::Void,
        vec![MirType::Ptr],
        vec![None],
    )
}
