//! Declarative [`TargetIsa`] trait and architecture descriptors for `AArch64` (AAPCS64),
//! `x86_64` (System V AMD64 psABI), `NVPTX` (`ptx64`), Vulkan SPIR-V 1.6, and `RISC-V` (`RV64GC` LP64D).

use gpucc_ehframe::Arch as EhArch;
use gpucc_ehframe::cie_fde::{aarch64 as dwarf_aarch64, x86_64 as dwarf_x86_64};
use object::elf::{
    EM_AARCH64, EM_CUDA, EM_RISCV, EM_X86_64, R_AARCH64_CALL26, R_RISCV_CALL_PLT, R_X86_64_PLT32,
};

/// Physical register bank class.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum RegClass {
    /// General-purpose integer / pointer register bank (`x0..x30`, `%rax..%r15`, `%rd*`, `x1..x31`).
    Gpr,
    /// Floating-point and SIMD vector register bank (`v0..v31`, `%xmm0..%xmm15`, `%f*`, `f0..f31`).
    FpSimd128,
}

/// Virtual register storage width and ABI preservation class.
///
/// Crucially separates 64-bit scalar FP (`Fp64`) from 128-bit SIMD vectors (`Simd128`) so that
/// AAPCS64's partial callee-save rule (`d8..d15` low 64 bits preserved, `q8..q15` upper 64 bits
/// caller-clobbered) is enforced structurally across all targets.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VRegKind {
    /// Scalar integer or pointer (`<= 64` bits) in [`RegClass::Gpr`], 8-byte spill slot.
    Gpr64,
    /// Scalar floating-point (`f32` / `f64`, `<= 64` bits) in [`RegClass::FpSimd128`], 8-byte spill slot.
    Fp64,
    /// Full 128-bit SIMD vector (`v128`) in [`RegClass::FpSimd128`], 16-byte aligned 2-word spill slot.
    Simd128,
}

impl VRegKind {
    /// Physical register bank hosting values of this kind.
    #[inline]
    pub const fn reg_class(self) -> RegClass {
        match self {
            Self::Gpr64 => RegClass::Gpr,
            Self::Fp64 | Self::Simd128 => RegClass::FpSimd128,
        }
    }

    /// Spill storage size in bytes.
    #[inline]
    pub const fn byte_size(self) -> u32 {
        match self {
            Self::Gpr64 | Self::Fp64 => 8,
            Self::Simd128 => 16,
        }
    }

    /// Required spill alignment in bytes.
    #[inline]
    pub const fn byte_align(self) -> u32 {
        match self {
            Self::Gpr64 | Self::Fp64 => 8,
            Self::Simd128 => 16,
        }
    }

    /// Number of 8-byte spill words occupied when spilled to the stack.
    #[inline]
    pub const fn spill_words(self) -> u32 {
        match self {
            Self::Gpr64 | Self::Fp64 => 1,
            Self::Simd128 => 2,
        }
    }
}

/// Target-encoded physical register identifier within a [`RegClass`].
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PhysReg(pub u8);

impl PhysReg {
    #[inline]
    pub const fn new(encoding: u8) -> Self {
        Self(encoding)
    }

    #[inline]
    pub const fn index(self) -> u8 {
        self.0
    }
}

/// Canonical architecture identifier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IsaId {
    AArch64,
    X86_64,
    Nvptx64,
    Riscv64,
    Spirv16,
}

/// Target family names, shared with the existing ABI descriptor interface.
pub use IsaId as IsaKind;

/// Stack-frame prologue/addressing discipline used by [`crate::regalloc::plan_stack_frame`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameModel {
    /// SP-relative frame allocated upfront (`sub sp, sp, #total_frame_size`), used by AArch64,
    /// RISC-V, and NVPTX `.local` stack depots. `CFA = SP + total_frame_size`.
    SpRelative,
    /// System V x86-64 frame-pointer-anchored prologue (`push rbp; mov rbp, rsp; push callee...;
    /// sub rsp, #sub_sp_bytes`) after the caller's `call` pushed an 8-byte return address.
    /// `CFA = RBP + 16`.
    FpAnchoredX86_64,
}

/// Declarative target architecture & ABI descriptor consumed by register allocation, stack-frame
/// planning, `.eh_frame` CFI synthesis, and addressing-mode combination.
pub trait TargetIsa: Send + Sync + core::fmt::Debug {
    /// Short canonical target name (`"aarch64"`, `"x86_64"`, `"nvptx64"`, `"spirv16"`, `"riscv64"`).
    fn name(&self) -> &'static str;

    /// Architecture enum tag.
    fn isa_id(&self) -> IsaId;

    /// True for a virtual SSA target whose backend bypasses physical register
    /// allocation and delegates register placement to the device driver.
    fn uses_virtual_ssa(&self) -> bool {
        false
    }

    /// ELF `e_machine` constant if this target emits ELF objects.
    fn elf_machine(&self) -> Option<u16>;

    /// Direct-call ELF relocation type (`R_AARCH64_CALL26`, `R_X86_64_PLT32`, `R_RISCV_CALL_PLT`).
    fn call_reloc_type(&self) -> Option<u32>;

    /// Corresponding `gpucc-ehframe` DWARF `.eh_frame` architecture, when supported.
    fn eh_arch(&self) -> Option<EhArch>;

    /// Prologue/epilogue stack frame layout model.
    fn frame_model(&self) -> FrameModel;

    /// Required stack-pointer alignment in bytes at call boundaries (`16` on AAPCS64, SysV AMD64, RV64GC).
    fn stack_alignment(&self) -> u32;

    /// ABI red-zone size below SP in leaf functions (`0` on AAPCS64, `128` on SysV AMD64).
    fn red_zone_bytes(&self) -> u32;

    /// Whether pure leaf functions with zero stack traffic may elide frame setup entirely.
    fn supports_frameless_leaf(&self) -> bool;

    /// Allocatable caller-saved GPRs (clobbered by calls and `_Unwind_RaiseException`).
    fn caller_saved_gprs(&self) -> &'static [PhysReg];

    /// Allocatable callee-saved GPRs (preserved across calls and restored by DWARF `.eh_frame` CFI).
    fn callee_saved_gprs(&self) -> &'static [PhysReg];

    /// Dedicated scratch GPRs reserved exclusively for spill reloads, large-offset address
    /// materialization, and parallel-move breaking. **Never** allocated to any live interval.
    fn scratch_gprs(&self) -> &'static [PhysReg];

    /// Allocatable caller-saved FP/SIMD registers (all 128 bits clobbered across calls).
    fn caller_saved_fp_simd(&self) -> &'static [PhysReg];

    /// Allocatable callee-saved 64-bit scalar FP registers (`d8..d15` on AAPCS64, `fs0..fs11` on
    /// RV64D, `&[]` on SysV AMD64). Safe for [`VRegKind::Fp64`] across calls, **NOT** for
    /// [`VRegKind::Simd128`] unless also listed in [`Self::callee_saved_v128`].
    fn callee_saved_f64(&self) -> &'static [PhysReg];

    /// Allocatable callee-saved full 128-bit SIMD registers (`&[]` on both AAPCS64 and SysV AMD64!).
    fn callee_saved_v128(&self) -> &'static [PhysReg];

    /// Dedicated scratch FP/SIMD registers reserved for spill reloads and vector shuffles.
    /// **Never** allocated to any live interval.
    fn scratch_fp_simd(&self) -> &'static [PhysReg];

    /// Incoming/outgoing integer argument registers in ABI assignment order.
    fn int_arg_regs(&self) -> &'static [PhysReg];

    /// Incoming/outgoing FP/SIMD argument registers in ABI assignment order.
    fn fp_arg_regs(&self) -> &'static [PhysReg];

    /// Integer return-value registers.
    fn int_ret_regs(&self) -> &'static [PhysReg];

    /// FP/SIMD return-value registers.
    fn fp_ret_regs(&self) -> &'static [PhysReg];

    /// Dedicated indirect-result location register if separate from `int_arg_regs` (`Some(x8)` on AAPCS64).
    fn indirect_result_reg(&self) -> Option<PhysReg>;

    /// Incoming `(exception_object_ptr, handler_selector)` registers at an Itanium ABI `EhPad`
    /// landing-pad entry (`(x0, x1)` on AArch64, `(%rax, %rdx)` on SysV x86-64, `(a0, a1)` on RISC-V).
    fn eh_exception_regs(&self) -> Option<(PhysReg, PhysReg)>;

    /// Architectural stack-pointer register, if addressable as a GPR number.
    fn stack_pointer(&self) -> Option<PhysReg>;

    /// Architectural frame-pointer register.
    fn frame_pointer(&self) -> Option<PhysReg>;

    /// Architectural link / return-address register (for RISC link-register ISAs).
    fn link_register(&self) -> Option<PhysReg>;

    /// DWARF `.eh_frame` register number for a GPR (`x29 -> 29`, `%rbp -> 6`, `%rbx -> 3`).
    fn dwarf_gpr_regnum(&self, reg: PhysReg) -> Option<u16>;

    /// DWARF `.eh_frame` register number for an FP/SIMD register (`v8..v15 -> 72..79`, `%xmm0..15 -> 17..32`).
    fn dwarf_fp_simd_regnum(&self, reg: PhysReg) -> Option<u16>;

    /// DWARF `.eh_frame` frame-pointer column (`29` on AArch64, `6` on x86-64, `8` on RISC-V).
    fn dwarf_fp_reg(&self) -> Option<u16>;

    /// DWARF `.eh_frame` stack-pointer column (`31` on AArch64, `7` on x86-64, `2` on RISC-V).
    fn dwarf_sp_reg(&self) -> Option<u16>;

    /// DWARF `.eh_frame` return-address column (`30` on AArch64, `16` (`RIP`) on x86-64, `1` on RISC-V).
    fn dwarf_ra_reg(&self) -> Option<u16>;

    /// True if `reg` is an architectural GPR valid as a memory base register (`[base + disp]`).
    fn is_valid_base_reg(&self, reg: PhysReg) -> bool;

    /// True if `reg` is an architectural GPR valid as a scaled/unscaled memory index register
    /// (e.g. `false` for `%rsp` (`PhysReg(4)`) in x86-64 SIB and `false` for `sp` (`PhysReg(31)`)
    /// in AArch64 `[Xn, Xm, lsl #shift]` where `Rm == 31` encodes `xzr`).
    fn is_valid_index_reg(&self, reg: PhysReg) -> bool;

    /// True if `[base + offset]` for an access of `access_bytes` can be encoded in a single memory
    /// instruction without materializing the offset into a scratch register.
    fn valid_base_offset(&self, offset: i64, access_bytes: u32) -> bool;

    /// True if `[base + (index << scale_shift) + offset]` is natively supported by a single load/store.
    fn supports_scaled_index(&self, scale_shift: u8, offset: i64, has_base: bool, access_bytes: u32)
    -> bool;

    /// Validate a physical `[base + (index << scale_shift) + offset]` addressing mode, checking
    /// both architectural register constraints (e.g. `%rsp` forbidden as x86-64 SIB index, `sp`
    /// forbidden as AArch64 register-offset index) and immediate/scale encoding bounds.
    fn valid_phys_scaled_index(
        &self,
        base: Option<PhysReg>,
        index: PhysReg,
        scale_shift: u8,
        offset: i64,
        access_bytes: u32,
    ) -> bool {
        base.is_none_or(|b| self.is_valid_base_reg(b))
            && self.is_valid_index_reg(index)
            && self.supports_scaled_index(scale_shift, offset, base.is_some(), access_bytes)
    }

    /// Validate internal disjointness and ABI invariants of this descriptor.
    fn validate(&self) -> Result<(), String> {
        let align = self.stack_alignment();
        if !align.is_power_of_two() || align < 8 {
            return Err(format!(
                "{}: stack_alignment ({align}) must be a power of two >= 8",
                self.name()
            ));
        }

        for &s in self.scratch_gprs() {
            if self.caller_saved_gprs().contains(&s) || self.callee_saved_gprs().contains(&s) {
                return Err(format!(
                    "{}: scratch GPR {:?} overlaps allocatable GPR pool",
                    self.name(),
                    s
                ));
            }
        }
        for &s in self.scratch_fp_simd() {
            if self.caller_saved_fp_simd().contains(&s)
                || self.callee_saved_f64().contains(&s)
                || self.callee_saved_v128().contains(&s)
            {
                return Err(format!(
                    "{}: scratch FP/SIMD {:?} overlaps allocatable FP/SIMD pool",
                    self.name(),
                    s
                ));
            }
        }

        for &r in self.caller_saved_gprs() {
            if self.callee_saved_gprs().contains(&r) {
                return Err(format!(
                    "{}: GPR {:?} listed as both caller-saved and callee-saved",
                    self.name(),
                    r
                ));
            }
        }
        for &r in self.caller_saved_fp_simd() {
            if self.callee_saved_f64().contains(&r) || self.callee_saved_v128().contains(&r) {
                return Err(format!(
                    "{}: FP/SIMD {:?} listed as both caller-saved and callee-saved",
                    self.name(),
                    r
                ));
            }
        }
        for &r in self.callee_saved_v128() {
            if !self.callee_saved_f64().contains(&r) {
                return Err(format!(
                    "{}: 128-bit callee-saved {:?} must also be in callee_saved_f64",
                    self.name(),
                    r
                ));
            }
        }

        for reserved in [
            self.stack_pointer(),
            self.frame_pointer(),
            self.link_register(),
            self.indirect_result_reg(),
        ]
        .into_iter()
        .flatten()
        {
            if self.caller_saved_gprs().contains(&reserved)
                || self.callee_saved_gprs().contains(&reserved)
                || self.scratch_gprs().contains(&reserved)
            {
                return Err(format!(
                    "{}: reserved architectural GPR {:?} overlaps allocatable/scratch pool",
                    self.name(),
                    reserved
                ));
            }
        }

        for &r in self.caller_saved_gprs().iter().chain(self.callee_saved_gprs()) {
            if !self.is_valid_base_reg(r) {
                return Err(format!(
                    "{}: allocatable GPR {:?} is not a valid base register",
                    self.name(),
                    r
                ));
            }
            if self.supports_scaled_index(0, 0, true, 8) && !self.is_valid_index_reg(r) {
                return Err(format!(
                    "{}: allocatable GPR {:?} is forbidden as a scaled-index register",
                    self.name(),
                    r
                ));
            }
        }

        Ok(())
    }
}

/// Canonical AArch64 (`EM_AARCH64`, AAPCS64) physical register constants.
pub mod aarch64_reg {
    use super::PhysReg;

    pub const X0: PhysReg = PhysReg(0);
    pub const X1: PhysReg = PhysReg(1);
    pub const X2: PhysReg = PhysReg(2);
    pub const X3: PhysReg = PhysReg(3);
    pub const X4: PhysReg = PhysReg(4);
    pub const X5: PhysReg = PhysReg(5);
    pub const X6: PhysReg = PhysReg(6);
    pub const X7: PhysReg = PhysReg(7);
    /// Indirect result location register `x8` (`XR`).
    pub const XR: PhysReg = PhysReg(8);
    pub const X9: PhysReg = PhysReg(9);
    pub const X10: PhysReg = PhysReg(10);
    pub const X11: PhysReg = PhysReg(11);
    pub const X12: PhysReg = PhysReg(12);
    pub const X13: PhysReg = PhysReg(13);
    pub const X14: PhysReg = PhysReg(14);
    pub const X15: PhysReg = PhysReg(15);
    /// Intra-procedure-call scratch register `x16` (`IP0`).
    pub const IP0: PhysReg = PhysReg(16);
    /// Intra-procedure-call scratch register `x17` (`IP1`).
    pub const IP1: PhysReg = PhysReg(17);
    /// Platform register `x18` (reserved by AAPCS64).
    pub const PR: PhysReg = PhysReg(18);
    pub const X19: PhysReg = PhysReg(19);
    pub const X20: PhysReg = PhysReg(20);
    pub const X21: PhysReg = PhysReg(21);
    pub const X22: PhysReg = PhysReg(22);
    pub const X23: PhysReg = PhysReg(23);
    pub const X24: PhysReg = PhysReg(24);
    pub const X25: PhysReg = PhysReg(25);
    pub const X26: PhysReg = PhysReg(26);
    pub const X27: PhysReg = PhysReg(27);
    pub const X28: PhysReg = PhysReg(28);
    /// Frame pointer `x29` (`FP`).
    pub const FP: PhysReg = PhysReg(29);
    /// Link register `x30` (`LR`).
    pub const LR: PhysReg = PhysReg(30);
    /// Stack pointer `sp` (`31`).
    pub const SP: PhysReg = PhysReg(31);

    pub const V0: PhysReg = PhysReg(0);
    pub const V1: PhysReg = PhysReg(1);
    pub const V2: PhysReg = PhysReg(2);
    pub const V3: PhysReg = PhysReg(3);
    pub const V4: PhysReg = PhysReg(4);
    pub const V5: PhysReg = PhysReg(5);
    pub const V6: PhysReg = PhysReg(6);
    pub const V7: PhysReg = PhysReg(7);
    pub const V8: PhysReg = PhysReg(8);
    pub const V9: PhysReg = PhysReg(9);
    pub const V10: PhysReg = PhysReg(10);
    pub const V11: PhysReg = PhysReg(11);
    pub const V12: PhysReg = PhysReg(12);
    pub const V13: PhysReg = PhysReg(13);
    pub const V14: PhysReg = PhysReg(14);
    pub const V15: PhysReg = PhysReg(15);
    pub const V16: PhysReg = PhysReg(16);
    pub const V17: PhysReg = PhysReg(17);
    pub const V18: PhysReg = PhysReg(18);
    pub const V19: PhysReg = PhysReg(19);
    pub const V20: PhysReg = PhysReg(20);
    pub const V21: PhysReg = PhysReg(21);
    pub const V22: PhysReg = PhysReg(22);
    pub const V23: PhysReg = PhysReg(23);
    pub const V24: PhysReg = PhysReg(24);
    pub const V25: PhysReg = PhysReg(25);
    pub const V26: PhysReg = PhysReg(26);
    pub const V27: PhysReg = PhysReg(27);
    pub const V28: PhysReg = PhysReg(28);
    pub const V29: PhysReg = PhysReg(29);
    pub const V30: PhysReg = PhysReg(30);
    pub const V31: PhysReg = PhysReg(31);
}

/// Canonical x86-64 (`EM_X86_64`, System V AMD64) machine register encodings (`0..15`).
pub mod x86_64_reg {
    use super::PhysReg;

    pub const RAX: PhysReg = PhysReg(0);
    pub const RCX: PhysReg = PhysReg(1);
    pub const RDX: PhysReg = PhysReg(2);
    pub const RBX: PhysReg = PhysReg(3);
    pub const RSP: PhysReg = PhysReg(4);
    pub const RBP: PhysReg = PhysReg(5);
    pub const RSI: PhysReg = PhysReg(6);
    pub const RDI: PhysReg = PhysReg(7);
    pub const R8: PhysReg = PhysReg(8);
    pub const R9: PhysReg = PhysReg(9);
    /// Dedicated codegen scratch GPR 0 (`%r10`).
    pub const R10: PhysReg = PhysReg(10);
    /// Dedicated codegen scratch GPR 1 (`%r11`).
    pub const R11: PhysReg = PhysReg(11);
    pub const R12: PhysReg = PhysReg(12);
    pub const R13: PhysReg = PhysReg(13);
    pub const R14: PhysReg = PhysReg(14);
    pub const R15: PhysReg = PhysReg(15);

    pub const XMM0: PhysReg = PhysReg(0);
    pub const XMM1: PhysReg = PhysReg(1);
    pub const XMM2: PhysReg = PhysReg(2);
    pub const XMM3: PhysReg = PhysReg(3);
    pub const XMM4: PhysReg = PhysReg(4);
    pub const XMM5: PhysReg = PhysReg(5);
    pub const XMM6: PhysReg = PhysReg(6);
    pub const XMM7: PhysReg = PhysReg(7);
    pub const XMM8: PhysReg = PhysReg(8);
    pub const XMM9: PhysReg = PhysReg(9);
    pub const XMM10: PhysReg = PhysReg(10);
    pub const XMM11: PhysReg = PhysReg(11);
    pub const XMM12: PhysReg = PhysReg(12);
    pub const XMM13: PhysReg = PhysReg(13);
    /// Dedicated codegen scratch XMM 0 (`%xmm14`).
    pub const XMM14: PhysReg = PhysReg(14);
    /// Dedicated codegen scratch XMM 1 (`%xmm15`).
    pub const XMM15: PhysReg = PhysReg(15);
}

/// Canonical RISC-V 64 (`EM_RISCV`, RV64GC LP64D) physical register constants.
pub mod riscv64_reg {
    use super::PhysReg;

    pub const ZERO: PhysReg = PhysReg(0);
    pub const RA: PhysReg = PhysReg(1);
    pub const SP: PhysReg = PhysReg(2);
    pub const GP: PhysReg = PhysReg(3);
    pub const TP: PhysReg = PhysReg(4);
    pub const T0: PhysReg = PhysReg(5);
    pub const T1: PhysReg = PhysReg(6);
    pub const T2: PhysReg = PhysReg(7);
    pub const S0_FP: PhysReg = PhysReg(8);
    pub const S1: PhysReg = PhysReg(9);
    pub const A0: PhysReg = PhysReg(10);
    pub const A1: PhysReg = PhysReg(11);
    pub const A2: PhysReg = PhysReg(12);
    pub const A3: PhysReg = PhysReg(13);
    pub const A4: PhysReg = PhysReg(14);
    pub const A5: PhysReg = PhysReg(15);
    pub const A6: PhysReg = PhysReg(16);
    pub const A7: PhysReg = PhysReg(17);
    pub const S2: PhysReg = PhysReg(18);
    pub const S3: PhysReg = PhysReg(19);
    pub const S4: PhysReg = PhysReg(20);
    pub const S5: PhysReg = PhysReg(21);
    pub const S6: PhysReg = PhysReg(22);
    pub const S7: PhysReg = PhysReg(23);
    pub const S8: PhysReg = PhysReg(24);
    pub const S9: PhysReg = PhysReg(25);
    pub const S10: PhysReg = PhysReg(26);
    pub const S11: PhysReg = PhysReg(27);
    pub const T3: PhysReg = PhysReg(28);
    pub const T4: PhysReg = PhysReg(29);
    pub const T5: PhysReg = PhysReg(30);
    pub const T6: PhysReg = PhysReg(31);

    pub const FT0: PhysReg = PhysReg(0);
    pub const FT1: PhysReg = PhysReg(1);
    pub const FT2: PhysReg = PhysReg(2);
    pub const FT3: PhysReg = PhysReg(3);
    pub const FT4: PhysReg = PhysReg(4);
    pub const FT5: PhysReg = PhysReg(5);
    pub const FT6: PhysReg = PhysReg(6);
    pub const FT7: PhysReg = PhysReg(7);
    pub const FS0: PhysReg = PhysReg(8);
    pub const FS1: PhysReg = PhysReg(9);
    pub const FA0: PhysReg = PhysReg(10);
    pub const FA1: PhysReg = PhysReg(11);
    pub const FA2: PhysReg = PhysReg(12);
    pub const FA3: PhysReg = PhysReg(13);
    pub const FA4: PhysReg = PhysReg(14);
    pub const FA5: PhysReg = PhysReg(15);
    pub const FA6: PhysReg = PhysReg(16);
    pub const FA7: PhysReg = PhysReg(17);
    pub const FS2: PhysReg = PhysReg(18);
    pub const FS3: PhysReg = PhysReg(19);
    pub const FS4: PhysReg = PhysReg(20);
    pub const FS5: PhysReg = PhysReg(21);
    pub const FS6: PhysReg = PhysReg(22);
    pub const FS7: PhysReg = PhysReg(23);
    pub const FS8: PhysReg = PhysReg(24);
    pub const FS9: PhysReg = PhysReg(25);
    pub const FS10: PhysReg = PhysReg(26);
    pub const FS11: PhysReg = PhysReg(27);
    pub const FT8: PhysReg = PhysReg(28);
    pub const FT9: PhysReg = PhysReg(29);
    pub const FT10: PhysReg = PhysReg(30);
    pub const FT11: PhysReg = PhysReg(31);
}

// ---------------------------------------------------------------------------------------------
// AArch64 (AAPCS64) Descriptor
// ---------------------------------------------------------------------------------------------

const AARCH64_CALLER_GPRS: &[PhysReg] = &[
    aarch64_reg::X9,
    aarch64_reg::X10,
    aarch64_reg::X11,
    aarch64_reg::X12,
    aarch64_reg::X13,
    aarch64_reg::X14,
    aarch64_reg::X15,
];
const AARCH64_CALLEE_GPRS: &[PhysReg] = &[
    aarch64_reg::X19,
    aarch64_reg::X20,
    aarch64_reg::X21,
    aarch64_reg::X22,
    aarch64_reg::X23,
    aarch64_reg::X24,
    aarch64_reg::X25,
    aarch64_reg::X26,
    aarch64_reg::X27,
    aarch64_reg::X28,
];
const AARCH64_SCRATCH_GPRS: &[PhysReg] = &[aarch64_reg::IP0, aarch64_reg::IP1];

/// In AAPCS64 §6.1.2, `v0..v7` and `v16..v31` are full 128-bit caller-saved registers.
/// `v16`/`v17` are reserved as dedicated FP/SIMD scratch registers and `v0..v7` serve ABI
/// arguments/returns (plus `v18..v31` + `v2..v7` for general caller-saved allocation).
const AARCH64_CALLER_FP_SIMD: &[PhysReg] = &[
    aarch64_reg::V18,
    aarch64_reg::V19,
    aarch64_reg::V20,
    aarch64_reg::V21,
    aarch64_reg::V22,
    aarch64_reg::V23,
    aarch64_reg::V24,
    aarch64_reg::V25,
    aarch64_reg::V26,
    aarch64_reg::V27,
    aarch64_reg::V28,
    aarch64_reg::V29,
    aarch64_reg::V30,
    aarch64_reg::V31,
];
/// AAPCS64 §6.1.2: **only** the bottom 64 bits (`d8..d15`) of `v8..v15` are preserved across
/// subroutine calls; the upper 64 bits of `q8..q15` are caller-clobbered!
const AARCH64_CALLEE_F64: &[PhysReg] = &[
    aarch64_reg::V8,
    aarch64_reg::V9,
    aarch64_reg::V10,
    aarch64_reg::V11,
    aarch64_reg::V12,
    aarch64_reg::V13,
    aarch64_reg::V14,
    aarch64_reg::V15,
];
const AARCH64_CALLEE_V128: &[PhysReg] = &[];
const AARCH64_SCRATCH_FP_SIMD: &[PhysReg] = &[aarch64_reg::V16, aarch64_reg::V17];
const AARCH64_INT_ARGS: &[PhysReg] = &[
    aarch64_reg::X0,
    aarch64_reg::X1,
    aarch64_reg::X2,
    aarch64_reg::X3,
    aarch64_reg::X4,
    aarch64_reg::X5,
    aarch64_reg::X6,
    aarch64_reg::X7,
];
const AARCH64_FP_ARGS: &[PhysReg] = &[
    aarch64_reg::V0,
    aarch64_reg::V1,
    aarch64_reg::V2,
    aarch64_reg::V3,
    aarch64_reg::V4,
    aarch64_reg::V5,
    aarch64_reg::V6,
    aarch64_reg::V7,
];
const AARCH64_INT_RETS: &[PhysReg] = &[aarch64_reg::X0, aarch64_reg::X1];
const AARCH64_FP_RETS: &[PhysReg] = &[
    aarch64_reg::V0,
    aarch64_reg::V1,
    aarch64_reg::V2,
    aarch64_reg::V3,
];

/// ARM64 (`EM_AARCH64`, AAPCS64) target descriptor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AArch64Isa;

pub const AARCH64_ISA: AArch64Isa = AArch64Isa;

impl AArch64Isa {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl TargetIsa for AArch64Isa {
    fn name(&self) -> &'static str {
        "aarch64"
    }

    fn isa_id(&self) -> IsaId {
        IsaId::AArch64
    }

    fn elf_machine(&self) -> Option<u16> {
        Some(EM_AARCH64)
    }

    fn call_reloc_type(&self) -> Option<u32> {
        Some(R_AARCH64_CALL26)
    }

    fn eh_arch(&self) -> Option<EhArch> {
        Some(EhArch::Aarch64)
    }

    fn frame_model(&self) -> FrameModel {
        FrameModel::SpRelative
    }

    fn stack_alignment(&self) -> u32 {
        16
    }

    fn red_zone_bytes(&self) -> u32 {
        0
    }

    fn supports_frameless_leaf(&self) -> bool {
        true
    }

    fn caller_saved_gprs(&self) -> &'static [PhysReg] {
        AARCH64_CALLER_GPRS
    }

    fn callee_saved_gprs(&self) -> &'static [PhysReg] {
        AARCH64_CALLEE_GPRS
    }

    fn scratch_gprs(&self) -> &'static [PhysReg] {
        AARCH64_SCRATCH_GPRS
    }

    fn caller_saved_fp_simd(&self) -> &'static [PhysReg] {
        AARCH64_CALLER_FP_SIMD
    }

    fn callee_saved_f64(&self) -> &'static [PhysReg] {
        AARCH64_CALLEE_F64
    }

    fn callee_saved_v128(&self) -> &'static [PhysReg] {
        AARCH64_CALLEE_V128
    }

    fn scratch_fp_simd(&self) -> &'static [PhysReg] {
        AARCH64_SCRATCH_FP_SIMD
    }

    fn int_arg_regs(&self) -> &'static [PhysReg] {
        AARCH64_INT_ARGS
    }

    fn fp_arg_regs(&self) -> &'static [PhysReg] {
        AARCH64_FP_ARGS
    }

    fn int_ret_regs(&self) -> &'static [PhysReg] {
        AARCH64_INT_RETS
    }

    fn fp_ret_regs(&self) -> &'static [PhysReg] {
        AARCH64_FP_RETS
    }

    fn indirect_result_reg(&self) -> Option<PhysReg> {
        Some(aarch64_reg::XR)
    }

    fn eh_exception_regs(&self) -> Option<(PhysReg, PhysReg)> {
        Some((aarch64_reg::X0, aarch64_reg::X1))
    }

    fn stack_pointer(&self) -> Option<PhysReg> {
        Some(aarch64_reg::SP)
    }

    fn frame_pointer(&self) -> Option<PhysReg> {
        Some(aarch64_reg::FP)
    }

    fn link_register(&self) -> Option<PhysReg> {
        Some(aarch64_reg::LR)
    }

    fn dwarf_gpr_regnum(&self, reg: PhysReg) -> Option<u16> {
        match reg.0 {
            0..=31 => Some(u16::from(reg.0)),
            _ => None,
        }
    }

    fn dwarf_fp_simd_regnum(&self, reg: PhysReg) -> Option<u16> {
        match reg.0 {
            0..=31 => Some(64 + u16::from(reg.0)),
            _ => None,
        }
    }

    fn dwarf_fp_reg(&self) -> Option<u16> {
        Some(dwarf_aarch64::FP)
    }

    fn dwarf_sp_reg(&self) -> Option<u16> {
        Some(dwarf_aarch64::SP)
    }

    fn dwarf_ra_reg(&self) -> Option<u16> {
        Some(dwarf_aarch64::LR)
    }

    fn is_valid_base_reg(&self, reg: PhysReg) -> bool {
        reg.0 <= 31
    }

    fn is_valid_index_reg(&self, reg: PhysReg) -> bool {
        // In AArch64 `[Xn|SP, Xm, lsl #shift]`, `Rm == 31` encodes `XZR`, never `SP`!
        reg.0 < 31
    }

    fn valid_base_offset(&self, offset: i64, access_bytes: u32) -> bool {
        if !matches!(access_bytes, 1 | 2 | 4 | 8 | 16) {
            return false;
        }
        if (-256..=255).contains(&offset) {
            return true; // unscaled 9-bit signed `ldur` / `stur`
        }
        if offset >= 0 {
            let scale = i64::from(access_bytes);
            if offset % scale == 0 && (offset / scale) <= 4095 {
                return true; // unsigned 12-bit scaled `ldr` / `str [Xn, #imm12 * scale]`
            }
        }
        false
    }

    fn supports_scaled_index(
        &self,
        scale_shift: u8,
        offset: i64,
        has_base: bool,
        access_bytes: u32,
    ) -> bool {
        // AArch64 `[Xn, Xm, lsl #shift]` requires a valid access width, a base register, zero
        // displacement, and either unscaled `shift == 0` or `1 << shift == access_bytes`.
        matches!(access_bytes, 1 | 2 | 4 | 8 | 16)
            && has_base
            && offset == 0
            && (scale_shift == 0
                || (scale_shift <= 4 && (1u32 << u32::from(scale_shift)) == access_bytes))
    }
}

// ---------------------------------------------------------------------------------------------
// x86-64 (System V AMD64 psABI) Descriptor
// ---------------------------------------------------------------------------------------------

const X86_64_CALLER_GPRS: &[PhysReg] = &[
    x86_64_reg::R8,
    x86_64_reg::R9,
    x86_64_reg::RSI,
    x86_64_reg::RDI,
    x86_64_reg::RDX,
    x86_64_reg::RCX,
    x86_64_reg::RAX,
];
const X86_64_EMPTY_REGS: &[PhysReg] = &[];
const X86_64_CALLEE_GPRS: &[PhysReg] = &[
    x86_64_reg::RBX,
    x86_64_reg::R12,
    x86_64_reg::R13,
    x86_64_reg::R14,
    x86_64_reg::R15,
];
const X86_64_SCRATCH_GPRS: &[PhysReg] = &[x86_64_reg::R10, x86_64_reg::R11];
/// System V AMD64: ALL `%xmm0..%xmm15` are caller-saved (`callee_saved_f64 = &[]`,
/// `callee_saved_v128 = &[]`). `%xmm14` and `%xmm15` are reserved as dedicated scratch registers;
/// `%xmm8..%xmm13` are prioritized ahead of incoming argument registers `%xmm0..%xmm7`.
const X86_64_CALLER_FP_SIMD: &[PhysReg] = &[
    x86_64_reg::XMM8,
    x86_64_reg::XMM9,
    x86_64_reg::XMM10,
    x86_64_reg::XMM11,
    x86_64_reg::XMM12,
    x86_64_reg::XMM13,
    x86_64_reg::XMM2,
    x86_64_reg::XMM3,
    x86_64_reg::XMM4,
    x86_64_reg::XMM5,
    x86_64_reg::XMM6,
    x86_64_reg::XMM7,
    x86_64_reg::XMM0,
    x86_64_reg::XMM1,
];
const X86_64_HIGH_CALLER_FP_SIMD: &[PhysReg] = &[
    x86_64_reg::XMM8,
    x86_64_reg::XMM9,
    x86_64_reg::XMM10,
    x86_64_reg::XMM11,
    x86_64_reg::XMM12,
    x86_64_reg::XMM13,
];
const X86_64_SCRATCH_FP_SIMD: &[PhysReg] = &[x86_64_reg::XMM14, x86_64_reg::XMM15];
const X86_64_INT_ARGS: &[PhysReg] = &[
    x86_64_reg::RDI,
    x86_64_reg::RSI,
    x86_64_reg::RDX,
    x86_64_reg::RCX,
    x86_64_reg::R8,
    x86_64_reg::R9,
];
const X86_64_FP_ARGS: &[PhysReg] = &[
    x86_64_reg::XMM0,
    x86_64_reg::XMM1,
    x86_64_reg::XMM2,
    x86_64_reg::XMM3,
    x86_64_reg::XMM4,
    x86_64_reg::XMM5,
    x86_64_reg::XMM6,
    x86_64_reg::XMM7,
];
const X86_64_INT_RETS: &[PhysReg] = &[x86_64_reg::RAX, x86_64_reg::RDX];
const X86_64_FP_RETS: &[PhysReg] = &[x86_64_reg::XMM0, x86_64_reg::XMM1];

/// x86-64 (`EM_X86_64`, System V AMD64 psABI) target descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct X86_64Isa {
    /// When true (default), `%rax, %rcx, %rdx, %rsi, %rdi, %r8, %r9` are available for non-call,
    /// non-`EhPad` GPR intervals and `%xmm0..%xmm13` for FP/SIMD intervals. When false, restricts
    /// GPR allocation to callee-saved `%rbx, %r12..%r15` and XMM allocation to `%xmm8..%xmm13` for
    /// emitters with unpinned implicit `idiv`/`shl %cl` clobbers.
    pub allow_caller_arg_regs: bool,
}

pub const X86_64_ISA: X86_64Isa = X86_64Isa {
    allow_caller_arg_regs: true,
};

impl Default for X86_64Isa {
    #[inline]
    fn default() -> Self {
        X86_64_ISA
    }
}

impl X86_64Isa {
    #[inline]
    pub const fn new() -> Self {
        X86_64_ISA
    }

    /// Conservative emitter mode reserving `%rax/%rcx/%rdx/%rdi/%rsi/%r8/%r9` and `%xmm0..%xmm7`
    /// for implicit instruction operands (`idiv`, `shl %cl`, `blendvps`).
    #[inline]
    pub const fn callee_only_gprs() -> Self {
        Self {
            allow_caller_arg_regs: false,
        }
    }
}

impl TargetIsa for X86_64Isa {
    fn name(&self) -> &'static str {
        "x86_64"
    }

    fn isa_id(&self) -> IsaId {
        IsaId::X86_64
    }

    fn elf_machine(&self) -> Option<u16> {
        Some(EM_X86_64)
    }

    fn call_reloc_type(&self) -> Option<u32> {
        Some(R_X86_64_PLT32)
    }

    fn eh_arch(&self) -> Option<EhArch> {
        Some(EhArch::X86_64)
    }

    fn frame_model(&self) -> FrameModel {
        FrameModel::FpAnchoredX86_64
    }

    fn stack_alignment(&self) -> u32 {
        16
    }

    fn red_zone_bytes(&self) -> u32 {
        128
    }

    fn supports_frameless_leaf(&self) -> bool {
        false
    }

    fn caller_saved_gprs(&self) -> &'static [PhysReg] {
        if self.allow_caller_arg_regs {
            X86_64_CALLER_GPRS
        } else {
            X86_64_EMPTY_REGS
        }
    }

    fn callee_saved_gprs(&self) -> &'static [PhysReg] {
        X86_64_CALLEE_GPRS
    }

    fn scratch_gprs(&self) -> &'static [PhysReg] {
        X86_64_SCRATCH_GPRS
    }

    fn caller_saved_fp_simd(&self) -> &'static [PhysReg] {
        if self.allow_caller_arg_regs {
            X86_64_CALLER_FP_SIMD
        } else {
            X86_64_HIGH_CALLER_FP_SIMD
        }
    }

    fn callee_saved_f64(&self) -> &'static [PhysReg] {
        X86_64_EMPTY_REGS
    }

    fn callee_saved_v128(&self) -> &'static [PhysReg] {
        X86_64_EMPTY_REGS
    }

    fn scratch_fp_simd(&self) -> &'static [PhysReg] {
        X86_64_SCRATCH_FP_SIMD
    }

    fn int_arg_regs(&self) -> &'static [PhysReg] {
        X86_64_INT_ARGS
    }

    fn fp_arg_regs(&self) -> &'static [PhysReg] {
        X86_64_FP_ARGS
    }

    fn int_ret_regs(&self) -> &'static [PhysReg] {
        X86_64_INT_RETS
    }

    fn fp_ret_regs(&self) -> &'static [PhysReg] {
        X86_64_FP_RETS
    }

    fn indirect_result_reg(&self) -> Option<PhysReg> {
        None
    }

    fn eh_exception_regs(&self) -> Option<(PhysReg, PhysReg)> {
        Some((x86_64_reg::RAX, x86_64_reg::RDX))
    }

    fn stack_pointer(&self) -> Option<PhysReg> {
        Some(x86_64_reg::RSP)
    }

    fn frame_pointer(&self) -> Option<PhysReg> {
        Some(x86_64_reg::RBP)
    }

    fn link_register(&self) -> Option<PhysReg> {
        None
    }

    fn dwarf_gpr_regnum(&self, reg: PhysReg) -> Option<u16> {
        // System V AMD64 psABI Figure 3.36 DWARF register mapping (distinct from ModRM encoding!).
        match reg {
            x86_64_reg::RAX => Some(0),
            x86_64_reg::RDX => Some(1),
            x86_64_reg::RCX => Some(2),
            x86_64_reg::RBX => Some(dwarf_x86_64::RBX),
            x86_64_reg::RSI => Some(4),
            x86_64_reg::RDI => Some(5),
            x86_64_reg::RBP => Some(dwarf_x86_64::RBP),
            x86_64_reg::RSP => Some(dwarf_x86_64::RSP),
            PhysReg(r @ 8..=15) => Some(u16::from(r)),
            _ => None,
        }
    }

    fn dwarf_fp_simd_regnum(&self, reg: PhysReg) -> Option<u16> {
        match reg.0 {
            0..=15 => Some(dwarf_x86_64::XMM0 + u16::from(reg.0)),
            _ => None,
        }
    }

    fn dwarf_fp_reg(&self) -> Option<u16> {
        Some(dwarf_x86_64::RBP)
    }

    fn dwarf_sp_reg(&self) -> Option<u16> {
        Some(dwarf_x86_64::RSP)
    }

    fn dwarf_ra_reg(&self) -> Option<u16> {
        Some(dwarf_x86_64::RA)
    }

    fn is_valid_base_reg(&self, reg: PhysReg) -> bool {
        reg.0 < 16
    }

    fn is_valid_index_reg(&self, reg: PhysReg) -> bool {
        // In x86-64 SIB encoding, `REX.X = 0, index = 0b100` (`PhysReg(4)` = `%rsp`) encodes
        // "no index register" — `%rsp` can NEVER be used as an index register (whereas `%r12`
        // `PhysReg(12)` has `REX.X = 1, index = 0b100` and IS valid).
        reg.0 < 16 && reg != x86_64_reg::RSP
    }

    fn valid_base_offset(&self, offset: i64, access_bytes: u32) -> bool {
        matches!(access_bytes, 1 | 2 | 4 | 8 | 16) && i32::try_from(offset).is_ok()
    }

    fn supports_scaled_index(
        &self,
        scale_shift: u8,
        offset: i64,
        _has_base: bool,
        access_bytes: u32,
    ) -> bool {
        // x86-64 SIB `disp32(%base, %index, 1|2|4|8)` supports `scale_shift in 0..=3` with or
        // without a base register and any signed 32-bit displacement.
        matches!(access_bytes, 1 | 2 | 4 | 8 | 16)
            && scale_shift <= 3
            && i32::try_from(offset).is_ok()
    }
}

// ---------------------------------------------------------------------------------------------
// NVPTX (`ptx64` / `EM_CUDA`) Descriptor
// ---------------------------------------------------------------------------------------------

const NVPTX_CALLER_GPRS: &[PhysReg] = &[
    PhysReg(4),
    PhysReg(5),
    PhysReg(6),
    PhysReg(7),
    PhysReg(8),
    PhysReg(9),
    PhysReg(10),
    PhysReg(11),
    PhysReg(12),
    PhysReg(13),
    PhysReg(14),
    PhysReg(15),
    PhysReg(16),
    PhysReg(17),
    PhysReg(18),
    PhysReg(19),
    PhysReg(20),
    PhysReg(21),
    PhysReg(22),
    PhysReg(23),
    PhysReg(24),
    PhysReg(25),
    PhysReg(26),
    PhysReg(27),
    PhysReg(28),
    PhysReg(29),
    PhysReg(30),
    PhysReg(31),
];
const NVPTX_CALLEE_GPRS: &[PhysReg] = &[
    PhysReg(32),
    PhysReg(33),
    PhysReg(34),
    PhysReg(35),
    PhysReg(36),
    PhysReg(37),
    PhysReg(38),
    PhysReg(39),
    PhysReg(40),
    PhysReg(41),
    PhysReg(42),
    PhysReg(43),
    PhysReg(44),
    PhysReg(45),
    PhysReg(46),
    PhysReg(47),
];
const NVPTX_SCRATCH_GPRS: &[PhysReg] = &[PhysReg(60), PhysReg(61)];
const NVPTX_CALLER_FP: &[PhysReg] = &[
    PhysReg(4),
    PhysReg(5),
    PhysReg(6),
    PhysReg(7),
    PhysReg(8),
    PhysReg(9),
    PhysReg(10),
    PhysReg(11),
    PhysReg(12),
    PhysReg(13),
    PhysReg(14),
    PhysReg(15),
    PhysReg(16),
    PhysReg(17),
    PhysReg(18),
    PhysReg(19),
    PhysReg(20),
    PhysReg(21),
    PhysReg(22),
    PhysReg(23),
    PhysReg(24),
    PhysReg(25),
    PhysReg(26),
    PhysReg(27),
    PhysReg(28),
    PhysReg(29),
    PhysReg(30),
    PhysReg(31),
];
const NVPTX_SCRATCH_FP: &[PhysReg] = &[PhysReg(60), PhysReg(61)];
const NVPTX_ARG_REGS: &[PhysReg] = &[PhysReg(0), PhysReg(1), PhysReg(2), PhysReg(3)];
const NVPTX_RET_REGS: &[PhysReg] = &[PhysReg(0)];

/// NVIDIA PTX 64-bit (`ptx64`, `sm_70`+) occupancy-bounded register & `.local` depot descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvptxIsa {
    /// Target SM architecture version (e.g. `80` for `sm_80`, `90` for `sm_90`).
    pub sm_version: u16,
}

pub const NVPTX_ISA: NvptxIsa = NvptxIsa { sm_version: 80 };

impl Default for NvptxIsa {
    #[inline]
    fn default() -> Self {
        NVPTX_ISA
    }
}

impl NvptxIsa {
    #[inline]
    pub const fn new(sm_version: u16) -> Self {
        Self { sm_version }
    }
}

impl TargetIsa for NvptxIsa {
    fn name(&self) -> &'static str {
        "nvptx64"
    }

    fn isa_id(&self) -> IsaId {
        IsaId::Nvptx64
    }

    fn elf_machine(&self) -> Option<u16> {
        Some(EM_CUDA)
    }

    fn call_reloc_type(&self) -> Option<u32> {
        None
    }

    fn eh_arch(&self) -> Option<EhArch> {
        None
    }

    fn frame_model(&self) -> FrameModel {
        FrameModel::SpRelative
    }

    fn stack_alignment(&self) -> u32 {
        16
    }

    fn red_zone_bytes(&self) -> u32 {
        0
    }

    fn supports_frameless_leaf(&self) -> bool {
        true
    }

    fn caller_saved_gprs(&self) -> &'static [PhysReg] {
        NVPTX_CALLER_GPRS
    }

    fn callee_saved_gprs(&self) -> &'static [PhysReg] {
        NVPTX_CALLEE_GPRS
    }

    fn scratch_gprs(&self) -> &'static [PhysReg] {
        NVPTX_SCRATCH_GPRS
    }

    fn caller_saved_fp_simd(&self) -> &'static [PhysReg] {
        NVPTX_CALLER_FP
    }

    fn callee_saved_f64(&self) -> &'static [PhysReg] {
        X86_64_EMPTY_REGS
    }

    fn callee_saved_v128(&self) -> &'static [PhysReg] {
        X86_64_EMPTY_REGS
    }

    fn scratch_fp_simd(&self) -> &'static [PhysReg] {
        NVPTX_SCRATCH_FP
    }

    fn int_arg_regs(&self) -> &'static [PhysReg] {
        NVPTX_ARG_REGS
    }

    fn fp_arg_regs(&self) -> &'static [PhysReg] {
        NVPTX_ARG_REGS
    }

    fn int_ret_regs(&self) -> &'static [PhysReg] {
        NVPTX_RET_REGS
    }

    fn fp_ret_regs(&self) -> &'static [PhysReg] {
        NVPTX_RET_REGS
    }

    fn indirect_result_reg(&self) -> Option<PhysReg> {
        None
    }

    fn eh_exception_regs(&self) -> Option<(PhysReg, PhysReg)> {
        None
    }

    fn stack_pointer(&self) -> Option<PhysReg> {
        Some(PhysReg(63)) // `%SP`
    }

    fn frame_pointer(&self) -> Option<PhysReg> {
        Some(PhysReg(62)) // `%SPL`
    }

    fn link_register(&self) -> Option<PhysReg> {
        None
    }

    fn dwarf_gpr_regnum(&self, _reg: PhysReg) -> Option<u16> {
        None
    }

    fn dwarf_fp_simd_regnum(&self, _reg: PhysReg) -> Option<u16> {
        None
    }

    fn dwarf_fp_reg(&self) -> Option<u16> {
        None
    }

    fn dwarf_sp_reg(&self) -> Option<u16> {
        None
    }

    fn dwarf_ra_reg(&self) -> Option<u16> {
        None
    }

    fn is_valid_base_reg(&self, reg: PhysReg) -> bool {
        reg.0 <= 63
    }

    fn is_valid_index_reg(&self, _reg: PhysReg) -> bool {
        false
    }

    fn valid_base_offset(&self, offset: i64, access_bytes: u32) -> bool {
        // PTX `ld.global.u64 %rd, [%base + imm32]` supports signed 32-bit byte offsets.
        matches!(access_bytes, 1 | 2 | 4 | 8 | 16) && i32::try_from(offset).is_ok()
    }

    fn supports_scaled_index(
        &self,
        _scale_shift: u8,
        _offset: i64,
        _has_base: bool,
        _access_bytes: u32,
    ) -> bool {
        false
    }
}

// ---------------------------------------------------------------------------------------------
// RISC-V 64 (`RV64GC` LP64D psABI) Descriptor
// ---------------------------------------------------------------------------------------------

const RISCV64_CALLER_GPRS: &[PhysReg] = &[
    riscv64_reg::T2,
    riscv64_reg::T3,
    riscv64_reg::T4,
    riscv64_reg::T5,
    riscv64_reg::T6,
];
const RISCV64_CALLEE_GPRS: &[PhysReg] = &[
    riscv64_reg::S1,
    riscv64_reg::S2,
    riscv64_reg::S3,
    riscv64_reg::S4,
    riscv64_reg::S5,
    riscv64_reg::S6,
    riscv64_reg::S7,
    riscv64_reg::S8,
    riscv64_reg::S9,
    riscv64_reg::S10,
    riscv64_reg::S11,
];
const RISCV64_SCRATCH_GPRS: &[PhysReg] = &[riscv64_reg::T0, riscv64_reg::T1];
const RISCV64_CALLER_FP: &[PhysReg] = &[
    riscv64_reg::FT2,
    riscv64_reg::FT3,
    riscv64_reg::FT4,
    riscv64_reg::FT5,
    riscv64_reg::FT6,
    riscv64_reg::FT7,
    riscv64_reg::FT8,
    riscv64_reg::FT9,
    riscv64_reg::FT10,
    riscv64_reg::FT11,
];
const RISCV64_CALLEE_F64: &[PhysReg] = &[
    riscv64_reg::FS0,
    riscv64_reg::FS1,
    riscv64_reg::FS2,
    riscv64_reg::FS3,
    riscv64_reg::FS4,
    riscv64_reg::FS5,
    riscv64_reg::FS6,
    riscv64_reg::FS7,
    riscv64_reg::FS8,
    riscv64_reg::FS9,
    riscv64_reg::FS10,
    riscv64_reg::FS11,
];
const RISCV64_SCRATCH_FP: &[PhysReg] = &[riscv64_reg::FT0, riscv64_reg::FT1];
const RISCV64_INT_ARGS: &[PhysReg] = &[
    riscv64_reg::A0,
    riscv64_reg::A1,
    riscv64_reg::A2,
    riscv64_reg::A3,
    riscv64_reg::A4,
    riscv64_reg::A5,
    riscv64_reg::A6,
    riscv64_reg::A7,
];
const RISCV64_FP_ARGS: &[PhysReg] = &[
    riscv64_reg::FA0,
    riscv64_reg::FA1,
    riscv64_reg::FA2,
    riscv64_reg::FA3,
    riscv64_reg::FA4,
    riscv64_reg::FA5,
    riscv64_reg::FA6,
    riscv64_reg::FA7,
];
const RISCV64_INT_RETS: &[PhysReg] = &[riscv64_reg::A0, riscv64_reg::A1];
const RISCV64_FP_RETS: &[PhysReg] = &[riscv64_reg::FA0, riscv64_reg::FA1];

/// RISC-V 64 (`EM_RISCV`, RV64GC LP64D psABI) target descriptor demonstrating zero-friction
/// multi-target extensibility of [`TargetIsa`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Riscv64Isa;

pub const RISCV64_ISA: Riscv64Isa = Riscv64Isa;

impl Riscv64Isa {
    #[inline]
    pub const fn new() -> Self {
        Self
    }
}

impl TargetIsa for Riscv64Isa {
    fn name(&self) -> &'static str {
        "riscv64"
    }

    fn isa_id(&self) -> IsaId {
        IsaId::Riscv64
    }

    fn elf_machine(&self) -> Option<u16> {
        Some(EM_RISCV)
    }

    fn call_reloc_type(&self) -> Option<u32> {
        Some(R_RISCV_CALL_PLT)
    }

    fn eh_arch(&self) -> Option<EhArch> {
        None
    }

    fn frame_model(&self) -> FrameModel {
        FrameModel::SpRelative
    }

    fn stack_alignment(&self) -> u32 {
        16
    }

    fn red_zone_bytes(&self) -> u32 {
        0
    }

    fn supports_frameless_leaf(&self) -> bool {
        true
    }

    fn caller_saved_gprs(&self) -> &'static [PhysReg] {
        RISCV64_CALLER_GPRS
    }

    fn callee_saved_gprs(&self) -> &'static [PhysReg] {
        RISCV64_CALLEE_GPRS
    }

    fn scratch_gprs(&self) -> &'static [PhysReg] {
        RISCV64_SCRATCH_GPRS
    }

    fn caller_saved_fp_simd(&self) -> &'static [PhysReg] {
        RISCV64_CALLER_FP
    }

    fn callee_saved_f64(&self) -> &'static [PhysReg] {
        RISCV64_CALLEE_F64
    }

    fn callee_saved_v128(&self) -> &'static [PhysReg] {
        X86_64_EMPTY_REGS
    }

    fn scratch_fp_simd(&self) -> &'static [PhysReg] {
        RISCV64_SCRATCH_FP
    }

    fn int_arg_regs(&self) -> &'static [PhysReg] {
        RISCV64_INT_ARGS
    }

    fn fp_arg_regs(&self) -> &'static [PhysReg] {
        RISCV64_FP_ARGS
    }

    fn int_ret_regs(&self) -> &'static [PhysReg] {
        RISCV64_INT_RETS
    }

    fn fp_ret_regs(&self) -> &'static [PhysReg] {
        RISCV64_FP_RETS
    }

    fn indirect_result_reg(&self) -> Option<PhysReg> {
        None
    }

    fn eh_exception_regs(&self) -> Option<(PhysReg, PhysReg)> {
        Some((riscv64_reg::A0, riscv64_reg::A1))
    }

    fn stack_pointer(&self) -> Option<PhysReg> {
        Some(riscv64_reg::SP)
    }

    fn frame_pointer(&self) -> Option<PhysReg> {
        Some(riscv64_reg::S0_FP)
    }

    fn link_register(&self) -> Option<PhysReg> {
        Some(riscv64_reg::RA)
    }

    fn dwarf_gpr_regnum(&self, reg: PhysReg) -> Option<u16> {
        match reg.0 {
            0..=31 => Some(u16::from(reg.0)),
            _ => None,
        }
    }

    fn dwarf_fp_simd_regnum(&self, reg: PhysReg) -> Option<u16> {
        match reg.0 {
            0..=31 => Some(32 + u16::from(reg.0)),
            _ => None,
        }
    }

    fn dwarf_fp_reg(&self) -> Option<u16> {
        Some(8)
    }

    fn dwarf_sp_reg(&self) -> Option<u16> {
        Some(2)
    }

    fn dwarf_ra_reg(&self) -> Option<u16> {
        Some(1)
    }

    fn is_valid_base_reg(&self, reg: PhysReg) -> bool {
        reg.0 <= 31
    }

    fn is_valid_index_reg(&self, _reg: PhysReg) -> bool {
        false
    }

    fn valid_base_offset(&self, offset: i64, access_bytes: u32) -> bool {
        // RV64I signed 12-bit immediate `imm12(rs1)`.
        matches!(access_bytes, 1 | 2 | 4 | 8 | 16) && (-2048..=2047).contains(&offset)
    }

    fn supports_scaled_index(
        &self,
        _scale_shift: u8,
        _offset: i64,
        _has_base: bool,
        _access_bytes: u32,
    ) -> bool {
        false
    }
}

/// Vulkan 1.4 compute: `PhysicalStorageBuffer64` addresses, a single
/// `PushConstant` parameter block and native four-lane i32/f32 vectors.
/// There are no physical pools, stack, ELF or unwind ABI. [`crate::spirv16`]
/// emits SSA result IDs directly rather than running the native allocator.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Spirv16Isa;

pub const SPIRV16_ISA: Spirv16Isa = Spirv16Isa;

impl Spirv16Isa {
    pub const ADDRESS_BITS: u32 = 64;
    pub const VECTOR_BITS: u32 = 128;

    pub const fn new() -> Self {
        Self
    }
}

impl TargetIsa for Spirv16Isa {
    fn name(&self) -> &'static str {
        "spirv16"
    }

    fn isa_id(&self) -> IsaId {
        IsaId::Spirv16
    }

    fn uses_virtual_ssa(&self) -> bool {
        true
    }

    fn elf_machine(&self) -> Option<u16> {
        None
    }

    fn call_reloc_type(&self) -> Option<u32> {
        None
    }

    fn eh_arch(&self) -> Option<EhArch> {
        None
    }

    fn frame_model(&self) -> FrameModel {
        FrameModel::SpRelative
    }

    fn stack_alignment(&self) -> u32 {
        16
    }

    fn red_zone_bytes(&self) -> u32 {
        0
    }

    fn supports_frameless_leaf(&self) -> bool {
        true
    }

    fn caller_saved_gprs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn callee_saved_gprs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn scratch_gprs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn caller_saved_fp_simd(&self) -> &'static [PhysReg] {
        &[]
    }

    fn callee_saved_f64(&self) -> &'static [PhysReg] {
        &[]
    }

    fn callee_saved_v128(&self) -> &'static [PhysReg] {
        &[]
    }

    fn scratch_fp_simd(&self) -> &'static [PhysReg] {
        &[]
    }

    fn int_arg_regs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn fp_arg_regs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn int_ret_regs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn fp_ret_regs(&self) -> &'static [PhysReg] {
        &[]
    }

    fn indirect_result_reg(&self) -> Option<PhysReg> {
        None
    }

    fn eh_exception_regs(&self) -> Option<(PhysReg, PhysReg)> {
        None
    }

    fn stack_pointer(&self) -> Option<PhysReg> {
        None
    }

    fn frame_pointer(&self) -> Option<PhysReg> {
        None
    }

    fn link_register(&self) -> Option<PhysReg> {
        None
    }

    fn dwarf_gpr_regnum(&self, _reg: PhysReg) -> Option<u16> {
        None
    }

    fn dwarf_fp_simd_regnum(&self, _reg: PhysReg) -> Option<u16> {
        None
    }

    fn dwarf_fp_reg(&self) -> Option<u16> {
        None
    }

    fn dwarf_sp_reg(&self) -> Option<u16> {
        None
    }

    fn dwarf_ra_reg(&self) -> Option<u16> {
        None
    }

    fn is_valid_base_reg(&self, _reg: PhysReg) -> bool {
        false
    }

    fn is_valid_index_reg(&self, _reg: PhysReg) -> bool {
        false
    }

    fn valid_base_offset(&self, offset: i64, access_bytes: u32) -> bool {
        // OpLoad/OpStore consume a single address. Offsets must be computed
        // explicitly before the OpConvertUToPtr, not folded into the access.
        offset == 0 && matches!(access_bytes, 1 | 2 | 4 | 8 | 16)
    }

    fn supports_scaled_index(
        &self,
        _scale_shift: u8,
        _offset: i64,
        _has_base: bool,
        _access_bytes: u32,
    ) -> bool {
        false
    }
}
