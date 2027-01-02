//! Target-independent, optimized columnar MIR and target ABI descriptors.

#![forbid(unsafe_code)]

pub mod constexpr_eval;
pub mod cuda_abi;
pub mod lower_cir;
pub mod mir;
pub mod mir_rewrite;

pub use lower_cir::{
    CirSymbols, lower_cir_cuda_module_to_mir, lower_cir_cuda_with_symbols, lower_cir_module_to_mir,
    lower_cir_to_mir, lower_cir_with_symbols,
};

use gpucc_cir::TargetLayoutConfig;
use mir::{MirModule, SplitMirModules};

/// Target-ABI-dependent C language options that must be fixed before type resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FrontendOptions {
    /// Plain `char` is unsigned (AArch64 AAPCS64); `false` gives the x86-64 SysV signed `char`.
    pub char_is_unsigned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetArch {
    AArch64,
    X86_64,
    Ptx,
}

impl TargetArch {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s {
            "aarch64" | "arm64" => Ok(Self::AArch64),
            "x86_64" | "amd64" => Ok(Self::X86_64),
            "ptx" | "sm_90" | "nvptx64" => Ok(Self::Ptx),
            other => Err(format!(
                "unknown target `{other}` (expected `aarch64`, `x86_64`, or `ptx`)"
            )),
        }
    }

    /// Whether plain `char` is unsigned in this target's C ABI: `true` for AArch64 (AAPCS64, as
    /// `gcc`/`clang` implement on `aarch64-linux`), `false` for x86-64 SysV and for device PTX.
    pub fn plain_char_is_unsigned(self) -> bool {
        let layout = match self {
            Self::AArch64 => TargetLayoutConfig::aapcs64(),
            Self::X86_64 => TargetLayoutConfig::sysv_amd64(),
            Self::Ptx => TargetLayoutConfig::nvptx64(),
        };
        layout.char_is_unsigned
    }

    /// Target-ABI language options for the frontend.
    pub fn frontend_options(self) -> FrontendOptions {
        FrontendOptions {
            char_is_unsigned: self.plain_char_is_unsigned(),
        }
    }
}

/// Optimized unified MIR and its host/device split, independent of any source-language trees.
#[derive(Clone, Debug)]
pub struct MirPipeline {
    pub mir: MirModule,
    pub split: SplitMirModules,
}
