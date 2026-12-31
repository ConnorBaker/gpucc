//! Target Architecture & Language Mode Predefined Macros (`predefs.rs`).
//!
//! Populates standard LP64 C11 / C++17 / C++20 / GNU / CUDA predefined macros for:
//! - `PreprocTarget`: `AArch64Linux`, `X86_64Linux`, `Nvptx64 { sm_arch }`
//! - `LangMode`: `C11`, `Cxx17`, `Cxx20`, `CudaHost { sm_arch }`, `CudaDevice { sm_arch }`

/// Target architecture & ABI environment for predefined macros.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PreprocTarget {
    AArch64Linux,
    X86_64Linux,
    Nvptx64 { sm_arch: u32 },
}

impl PreprocTarget {
    /// Detect host Linux architecture (`AArch64Linux` on `aarch64`, otherwise `X86_64Linux`).
    pub const fn host_linux() -> Self {
        if cfg!(target_arch = "aarch64") {
            Self::AArch64Linux
        } else {
            Self::X86_64Linux
        }
    }

    /// True if plain `char` is unsigned on this target: `true` on `AArch64Linux` (AAPCS64),
    /// `false` on `X86_64Linux` (System V) and `Nvptx64`.
    #[inline]
    pub const fn char_is_unsigned(self) -> bool {
        matches!(self, Self::AArch64Linux)
    }

    /// True if `wchar_t` is unsigned on this target (`unsigned int` on `AArch64Linux`, `int` on
    /// `X86_64Linux` and `Nvptx64`), consistent with the predefined `__WCHAR_TYPE__`.
    #[inline]
    pub const fn wchar_is_unsigned(self) -> bool {
        matches!(self, Self::AArch64Linux)
    }

    /// GNU multiarch architecture name used in `/usr/include/<arch>-linux-gnu` and
    /// `/usr/lib/gcc/<arch>-linux-gnu`. NVPTX device passes see the host's headers.
    pub const fn linux_multiarch_cpu(self) -> &'static str {
        match self {
            Self::AArch64Linux => "aarch64",
            Self::X86_64Linux => "x86_64",
            Self::Nvptx64 { .. } => {
                if cfg!(target_arch = "aarch64") {
                    "aarch64"
                } else {
                    "x86_64"
                }
            }
        }
    }
}

/// Source language standard & CUDA compilation pass mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LangMode {
    C11,
    Cxx17,
    Cxx20,
    CudaHost { sm_arch: u32 },
    CudaDevice { sm_arch: u32 },
}

impl LangMode {
    /// True for C++ and CUDA modes (`Cxx17`, `Cxx20`, `CudaHost`, `CudaDevice`).
    #[inline]
    pub const fn is_cxx(self) -> bool {
        !matches!(self, Self::C11)
    }

    /// True for CUDA host or device passes.
    #[inline]
    pub const fn is_cuda(self) -> bool {
        matches!(self, Self::CudaHost { .. } | Self::CudaDevice { .. })
    }

    /// True if `char8_t` exists (C++20 modes), making `u8'x'` an unsigned `char8_t` constant.
    #[inline]
    pub const fn has_char8_t(self) -> bool {
        matches!(
            self,
            Self::Cxx20 | Self::CudaHost { .. } | Self::CudaDevice { .. }
        )
    }
}

/// CUDA toolkit version `(major, minor, build)` predefined by default as
/// `__CUDACC_VER_MAJOR__` / `__CUDACC_VER_MINOR__` / `__CUDACC_VER_BUILD__` in CUDA modes.
///
/// It must match the toolkit headers on the include path: CCCL's
/// `cuda/std/__cccl/cuda_toolkit.h` raises `#error "CUDA compiler and CUDA toolkit headers are
/// incompatible"` when the compiler's major/minor differ from `CUDART_VERSION`.
pub const DEFAULT_CUDA_VERSION: (u32, u32, u32) = (13, 5, 0);

/// Knobs of the predefined-macro set that are independent of target and language standard.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PredefOptions {
    /// `(major, minor, build)` reported through `__CUDACC_VER_*__` in CUDA modes.
    pub cuda_version: (u32, u32, u32),
    /// GNU dialect (`-std=gnu*`, the GCC / Clang default). When `false` (strict ISO,
    /// `-std=c*` / `-ansi`), `__STRICT_ANSI__` is predefined to `1`.
    pub gnu_extensions: bool,
}

impl Default for PredefOptions {
    fn default() -> Self {
        Self {
            cuda_version: DEFAULT_CUDA_VERSION,
            gnu_extensions: true,
        }
    }
}

/// Normalize an SM architecture number (`80`, `90`, `100`, `120` or pre-scaled `800`, `900`) into
/// NVCC's `__CUDA_ARCH__` integer literal value (`sm_80 -> 800`, `sm_90 -> 900`, `sm_100 -> 1000`).
#[inline]
pub const fn normalize_cuda_arch_value(sm_arch: u32) -> u32 {
    if sm_arch > 0 && sm_arch < 300 {
        sm_arch * 10
    } else {
        sm_arch
    }
}

/// Predefined macro entries for `(target, lang)` with default [`PredefOptions`] (CUDA 13.5,
/// GNU dialect). See [`build_predefined_macros_with`].
pub fn build_predefined_macros(target: PreprocTarget, lang: LangMode) -> Vec<(String, String)> {
    build_predefined_macros_with(target, lang, PredefOptions::default())
}

/// Predefined macro entry `(definition_signature, replacement_value)`, e.g. `("__LP64__", "1")` or
/// `("__INT64_C(c)", "c ## L")`.
pub fn build_predefined_macros_with(
    target: PreprocTarget,
    lang: LangMode,
    options: PredefOptions,
) -> Vec<(String, String)> {
    let mut defs: Vec<(String, String)> = Vec::with_capacity(96);
    let (cuda_major, cuda_minor, cuda_build) = options.cuda_version;
    let cuda_major = cuda_major.to_string();
    let cuda_minor = cuda_minor.to_string();
    let cuda_build = cuda_build.to_string();

    let mut push = |sig: &str, val: &str| {
        defs.push((sig.to_string(), val.to_string()));
    };

    // Standard conformance & GNU compatibility baseline.
    push("__STDC__", "1");
    push("__STDC_HOSTED__", "1");
    push("__GNUC__", "13");
    push("__GNUC_MINOR__", "0");
    push("__GNUC_PATCHLEVEL__", "0");
    push("__USER_LABEL_PREFIX__", "");
    if !options.gnu_extensions {
        // Strict ISO mode (`-std=c11` / `-std=c++20` / `-ansi`), as GCC and Clang predefine.
        push("__STRICT_ANSI__", "1");
    }

    // LP64 data model & endianness (shared across AArch64Linux, X86_64Linux, and 64-bit NVPTX).
    push("__LP64__", "1");
    push("_LP64", "1");
    push("__CHAR_BIT__", "8");
    push("__ORDER_LITTLE_ENDIAN__", "1234");
    push("__ORDER_BIG_ENDIAN__", "4321");
    push("__ORDER_PDP_ENDIAN__", "3412");
    push("__BYTE_ORDER__", "__ORDER_LITTLE_ENDIAN__");

    push("__SIZEOF_SHORT__", "2");
    push("__SIZEOF_INT__", "4");
    push("__SIZEOF_LONG__", "8");
    push("__SIZEOF_LONG_LONG__", "8");
    push("__SIZEOF_POINTER__", "8");
    push("__SIZEOF_SIZE_T__", "8");
    push("__SIZEOF_PTRDIFF_T__", "8");
    push("__SIZEOF_WCHAR_T__", "4");
    push("__SIZEOF_WINT_T__", "4");
    push("__SIZEOF_FLOAT__", "4");
    push("__SIZEOF_DOUBLE__", "8");
    push("__SIZEOF_LONG_DOUBLE__", "16");
    push("__SIZEOF_INT128__", "16");

    push("__SCHAR_WIDTH__", "8");
    push("__SHRT_WIDTH__", "16");
    push("__INT_WIDTH__", "32");
    push("__LONG_WIDTH__", "64");
    push("__LONG_LONG_WIDTH__", "64");
    push("__PTRDIFF_WIDTH__", "64");
    push("__SIG_ATOMIC_WIDTH__", "32");
    push("__SIZE_WIDTH__", "64");
    push("__WCHAR_WIDTH__", "32");
    push("__WINT_WIDTH__", "32");
    push("__INTMAX_WIDTH__", "64");
    push("__INTPTR_WIDTH__", "64");

    // Standard integer limit & `<stdint.h>` / `<limits.h>` / `<stddef.h>` builtin type macros.
    push("__SCHAR_MAX__", "0x7f");
    push("__SHRT_MAX__", "0x7fff");
    push("__INT_MAX__", "0x7fffffff");
    push("__LONG_MAX__", "0x7fffffffffffffffL");
    push("__LONG_LONG_MAX__", "0x7fffffffffffffffLL");
    push("__INTMAX_MAX__", "0x7fffffffffffffffL");
    push("__UINTMAX_MAX__", "0xffffffffffffffffUL");
    push("__SIZE_MAX__", "0xffffffffffffffffUL");
    push("__PTRDIFF_MAX__", "0x7fffffffffffffffL");

    push("__SIZE_TYPE__", "long unsigned int");
    push("__PTRDIFF_TYPE__", "long int");
    push("__WINT_TYPE__", "unsigned int");
    push("__INTMAX_TYPE__", "long int");
    push("__UINTMAX_TYPE__", "long unsigned int");
    push("__INTPTR_TYPE__", "long int");
    push("__UINTPTR_TYPE__", "long unsigned int");

    push("__INT8_TYPE__", "signed char");
    push("__INT16_TYPE__", "short int");
    push("__INT32_TYPE__", "int");
    push("__INT64_TYPE__", "long int");
    push("__UINT8_TYPE__", "unsigned char");
    push("__UINT16_TYPE__", "short unsigned int");
    push("__UINT32_TYPE__", "unsigned int");
    push("__UINT64_TYPE__", "long unsigned int");

    push("__INT_LEAST8_TYPE__", "signed char");
    push("__INT_LEAST16_TYPE__", "short int");
    push("__INT_LEAST32_TYPE__", "int");
    push("__INT_LEAST64_TYPE__", "long int");
    push("__UINT_LEAST8_TYPE__", "unsigned char");
    push("__UINT_LEAST16_TYPE__", "short unsigned int");
    push("__UINT_LEAST32_TYPE__", "unsigned int");
    push("__UINT_LEAST64_TYPE__", "long unsigned int");

    push("__INT_FAST8_TYPE__", "signed char");
    push("__INT_FAST16_TYPE__", "long int");
    push("__INT_FAST32_TYPE__", "long int");
    push("__INT_FAST64_TYPE__", "long int");
    push("__UINT_FAST8_TYPE__", "unsigned char");
    push("__UINT_FAST16_TYPE__", "long unsigned int");
    push("__UINT_FAST32_TYPE__", "long unsigned int");
    push("__UINT_FAST64_TYPE__", "long unsigned int");

    push("__SIG_ATOMIC_TYPE__", "int");
    push("__SIG_ATOMIC_MAX__", "0x7fffffff");
    push("__WINT_MAX__", "0xffffffffU");
    push("__WINT_MIN__", "0U");

    push("__INT8_C(c)", "c");
    push("__INT16_C(c)", "c");
    push("__INT32_C(c)", "c");
    push("__INT64_C(c)", "c ## L");
    push("__UINT8_C(c)", "c");
    push("__UINT16_C(c)", "c");
    push("__UINT32_C(c)", "c ## U");
    push("__UINT64_C(c)", "c ## UL");
    push("__INTMAX_C(c)", "c ## L");
    push("__UINTMAX_C(c)", "c ## UL");

    // Target-specific architecture & OS macros.
    let mut cuda_device_arch: Option<u32> = None;
    match target {
        PreprocTarget::AArch64Linux => {
            push("__aarch64__", "1");
            push("__ARM_64BIT_STATE", "1");
            push("__ARM_ARCH", "8");
            push("__ARM_NEON", "1");
            push("__ARM_NEON_FP", "14");
            push("__CHAR_UNSIGNED__", "1");
            push("__WCHAR_TYPE__", "unsigned int");
            push("__WCHAR_MAX__", "0xffffffffU");
            push("__WCHAR_MIN__", "0U");
            push("__ELF__", "1");
            push("__linux__", "1");
            push("__linux", "1");
            push("__gnu_linux__", "1");
            push("__unix__", "1");
            push("__unix", "1");
        }
        PreprocTarget::X86_64Linux => {
            push("__x86_64__", "1");
            push("__x86_64", "1");
            push("__amd64__", "1");
            push("__amd64", "1");
            push("__MMX__", "1");
            push("__SSE__", "1");
            push("__SSE2__", "1");
            push("__SSE_MATH__", "1");
            push("__SSE2_MATH__", "1");
            push("__SSE3__", "1");
            push("__SSSE3__", "1");
            push("__SSE4_1__", "1");
            push("__WCHAR_TYPE__", "int");
            push("__WCHAR_MAX__", "0x7fffffff");
            push("__WCHAR_MIN__", "(-__WCHAR_MAX__ - 1)");
            push("__ELF__", "1");
            push("__linux__", "1");
            push("__linux", "1");
            push("__gnu_linux__", "1");
            push("__unix__", "1");
            push("__unix", "1");
        }
        PreprocTarget::Nvptx64 { sm_arch } => {
            push("__NVPTX__", "1");
            push("__PTX__", "1");
            push("__WCHAR_TYPE__", "int");
            push("__WCHAR_MAX__", "0x7fffffff");
            push("__WCHAR_MIN__", "(-__WCHAR_MAX__ - 1)");
            cuda_device_arch = Some(normalize_cuda_arch_value(sm_arch));
        }
    }

    // Language standard & CUDA host/device macros.
    match lang {
        LangMode::C11 => {
            push("__STDC_VERSION__", "201112L");
        }
        LangMode::Cxx17 => {
            push("__cplusplus", "201703L");
            push("__GNUG__", "13");
            push("__STDCPP_DEFAULT_NEW_ALIGNMENT__", "16UL");
        }
        LangMode::Cxx20 => {
            push("__cplusplus", "202002L");
            push("__GNUG__", "13");
            push("__STDCPP_DEFAULT_NEW_ALIGNMENT__", "16UL");
        }
        LangMode::CudaHost { sm_arch: _ } => {
            push("__cplusplus", "202002L");
            push("__GNUG__", "13");
            push("__STDCPP_DEFAULT_NEW_ALIGNMENT__", "16UL");
            push("__CUDACC__", "1");
            push("__NVCC__", "1");
            push("__CUDACC_VER_MAJOR__", &cuda_major);
            push("__CUDACC_VER_MINOR__", &cuda_minor);
            push("__CUDACC_VER_BUILD__", &cuda_build);
        }
        LangMode::CudaDevice { sm_arch } => {
            push("__cplusplus", "202002L");
            push("__GNUG__", "13");
            push("__STDCPP_DEFAULT_NEW_ALIGNMENT__", "16UL");
            push("__CUDACC__", "1");
            push("__NVCC__", "1");
            push("__CUDACC_VER_MAJOR__", &cuda_major);
            push("__CUDACC_VER_MINOR__", &cuda_minor);
            push("__CUDACC_VER_BUILD__", &cuda_build);
            cuda_device_arch = Some(normalize_cuda_arch_value(sm_arch));
        }
    }

    if let Some(arch_val) = cuda_device_arch {
        defs.push(("__CUDA_ARCH__".to_string(), arch_val.to_string()));
    }

    defs
}
