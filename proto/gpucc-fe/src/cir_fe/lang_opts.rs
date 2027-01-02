use super::{Language, TargetArch, TargetLayoutConfig};

/// The dialect, not the file suffix. CUDA uses a C++ dialect with a different
/// language (e.g. launch delimiters and execution-space specifiers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Standard {
    C89,
    Gnu89,
    C95,
    C99,
    Gnu99,
    C11,
    Gnu11,
    C17,
    Gnu17,
    C23,
    Gnu23,
    Cxx11,
    GnuCxx11,
    Cxx14,
    GnuCxx14,
    Cxx17,
    GnuCxx17,
    Cxx20,
    GnuCxx20,
    Cxx23,
    GnuCxx23,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrontendLangOpts {
    pub language: Language,
    pub standard: Standard,
    pub gnu_extensions: bool,
    pub char_is_unsigned: bool,
    pub target: TargetArch,
}

impl FrontendLangOpts {
    pub fn new(language: Language, standard: Standard, target: TargetArch) -> Self {
        use Standard::*;
        Self {
            language,
            standard,
            target,
            gnu_extensions: matches!(
                standard,
                Gnu89
                    | Gnu99
                    | Gnu11
                    | Gnu17
                    | Gnu23
                    | GnuCxx11
                    | GnuCxx14
                    | GnuCxx17
                    | GnuCxx20
                    | GnuCxx23
            ),
            char_is_unsigned: target.plain_char_is_unsigned(),
        }
    }
    pub fn c(target: TargetArch, standard: Standard) -> Self {
        Self::new(Language::C, standard, target)
    }
    pub fn c23(self) -> bool {
        matches!(self.standard, Standard::C23 | Standard::Gnu23)
    }
    pub fn layout(self) -> TargetLayoutConfig {
        let mut layout = match self.target {
            TargetArch::AArch64 => TargetLayoutConfig::aapcs64(),
            TargetArch::X86_64 => TargetLayoutConfig::sysv_amd64(),
            TargetArch::Ptx => TargetLayoutConfig::nvptx64(),
        };
        layout.char_is_unsigned = self.char_is_unsigned;
        layout
    }
}
