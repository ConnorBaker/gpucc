//! C / C++ / CUDA language-standard matrix (`-std=<val>`).
//!
//! One flat [`LanguageStandard`] enum covers every ISO and GNU dialect from C89 to GNU23 and from
//! C++98 to GNU++26, so an invalid combination (there is no `gnu` flavour of
//! `iso9899:199409`) cannot be built. For each dialect this module gives:
//!
//! - every `-std=` spelling that selects it ([`LanguageStandard::accepted_spellings`]);
//! - the value of `__STDC_VERSION__` / `__cplusplus` and whether `__STRICT_ANSI__` is defined;
//! - a [`StandardFeatures`] summary of what the ISO base standard contains;
//! - the default dialect for a source extension or `-x <language>` name.
//!
//! Macro values follow GCC 14 and later (`202311L` for C23, `202302L` for C++23, `202400L` for
//! C++26). CUDA sources are C++ translation units: `.cu` defaults to strict `c++17`, which is
//! what `nvcc` hands to `cudafe++` (`--c++17`).

use std::fmt;
use std::path::Path;

/// Whether a dialect is C or C++ (CUDA is C++).
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LanguageFamily {
    C,
    Cxx,
}

/// One language dialect selectable with `-std=`.
///
/// Variants are ordered C before C++, oldest first, with the strict ISO dialect before its GNU
/// counterpart.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LanguageStandard {
    /// `c89`, `c90`, `iso9899:1990` (and `-ansi` for C).
    C89,
    /// `gnu89`, `gnu90`.
    Gnu89,
    /// `iso9899:199409` (C90 with Amendment 1). It has no GNU counterpart.
    C95,
    /// `c99`, `iso9899:1999`, and the deprecated `c9x`, `iso9899:199x`.
    C99,
    /// `gnu99`, and the deprecated `gnu9x`.
    Gnu99,
    /// `c11`, `iso9899:2011`, and the deprecated `c1x`.
    C11,
    /// `gnu11`, and the deprecated `gnu1x`.
    Gnu11,
    /// `c17`, `c18`, `iso9899:2017`, `iso9899:2018`.
    C17,
    /// `gnu17`, `gnu18`.
    Gnu17,
    /// `c23`, `c2x`, `iso9899:2024`.
    C23,
    /// `gnu23`, `gnu2x`.
    Gnu23,
    /// `c++98`, `c++03` (and `-ansi` for C++).
    Cxx98,
    /// `gnu++98`, `gnu++03`.
    GnuCxx98,
    /// `c++11`, `c++0x`.
    Cxx11,
    /// `gnu++11`, `gnu++0x`.
    GnuCxx11,
    /// `c++14`, `c++1y`.
    Cxx14,
    /// `gnu++14`, `gnu++1y`.
    GnuCxx14,
    /// `c++17`, `c++1z`.
    Cxx17,
    /// `gnu++17`, `gnu++1z`.
    GnuCxx17,
    /// `c++20`, `c++2a`.
    Cxx20,
    /// `gnu++20`, `gnu++2a`.
    GnuCxx20,
    /// `c++23`, `c++2b`.
    Cxx23,
    /// `gnu++23`, `gnu++2b`.
    GnuCxx23,
    /// `c++26`, `c++2c`.
    Cxx26,
    /// `gnu++26`, `gnu++2c`.
    GnuCxx26,
}

/// What the ISO base standard of a dialect contains.
///
/// Each field except [`has_gnu_extensions`](Self::has_gnu_extensions) describes the ISO base
/// standard, so `gnu11` and `c11` agree on all of them. GCC and Clang also accept some of these
/// features in older modes as extensions (`__VA_OPT__` and `#elifdef` with a `-pedantic`
/// diagnostic, for example); that leniency is deliberately not recorded here.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct StandardFeatures {
    /// C23 made `bool`, `true`, `false`, `nullptr`, `constexpr`, `typeof`, `static_assert`,
    /// `alignas`, `alignof` and `thread_local` keywords. True only for C23 and GNU23.
    pub c23_keywords_bool_nullptr_constexpr_typeof: bool,
    /// `int f()` declares a function taking no arguments: true in C23 and in every C++ standard.
    /// Before C23 it declares a function with unspecified arguments.
    pub empty_parens_is_void: bool,
    /// `__VA_OPT__` in variadic macros: C23 and C++20.
    pub has_va_opt: bool,
    /// `#elifdef` and `#elifndef`: C23 and C++23.
    pub has_elifdef: bool,
    /// `char8_t`: a distinct built-in type from C++20, and in C23 the `<uchar.h>` typedef that is
    /// the element type of `u8""` literals.
    pub has_char8_t: bool,
    /// The dialect is a `gnu*` one, so `__STRICT_ANSI__` is not defined.
    pub has_gnu_extensions: bool,
    /// Concepts and coroutines: C++20.
    pub has_concepts_and_coroutines: bool,
    /// `if constexpr` and fold expressions: C++17.
    pub has_if_constexpr_and_fold_exprs: bool,
    /// Deducing `this` and `if consteval`: C++23.
    pub has_deducing_this_and_if_consteval: bool,
}

impl LanguageStandard {
    /// Every dialect, in declaration order.
    pub const ALL: [Self; 25] = [
        Self::C89,
        Self::Gnu89,
        Self::C95,
        Self::C99,
        Self::Gnu99,
        Self::C11,
        Self::Gnu11,
        Self::C17,
        Self::Gnu17,
        Self::C23,
        Self::Gnu23,
        Self::Cxx98,
        Self::GnuCxx98,
        Self::Cxx11,
        Self::GnuCxx11,
        Self::Cxx14,
        Self::GnuCxx14,
        Self::Cxx17,
        Self::GnuCxx17,
        Self::Cxx20,
        Self::GnuCxx20,
        Self::Cxx23,
        Self::GnuCxx23,
        Self::Cxx26,
        Self::GnuCxx26,
    ];

    /// Every `-std=` value that selects this dialect. The first one is the
    /// [canonical name](Self::canonical_name).
    pub const fn accepted_spellings(self) -> &'static [&'static str] {
        match self {
            Self::C89 => &["c89", "c90", "iso9899:1990"],
            Self::Gnu89 => &["gnu89", "gnu90"],
            Self::C95 => &["iso9899:199409"],
            Self::C99 => &["c99", "iso9899:1999", "c9x", "iso9899:199x"],
            Self::Gnu99 => &["gnu99", "gnu9x"],
            Self::C11 => &["c11", "iso9899:2011", "c1x"],
            Self::Gnu11 => &["gnu11", "gnu1x"],
            Self::C17 => &["c17", "c18", "iso9899:2017", "iso9899:2018"],
            Self::Gnu17 => &["gnu17", "gnu18"],
            Self::C23 => &["c23", "c2x", "iso9899:2024"],
            Self::Gnu23 => &["gnu23", "gnu2x"],
            Self::Cxx98 => &["c++98", "c++03"],
            Self::GnuCxx98 => &["gnu++98", "gnu++03"],
            Self::Cxx11 => &["c++11", "c++0x"],
            Self::GnuCxx11 => &["gnu++11", "gnu++0x"],
            Self::Cxx14 => &["c++14", "c++1y"],
            Self::GnuCxx14 => &["gnu++14", "gnu++1y"],
            Self::Cxx17 => &["c++17", "c++1z"],
            Self::GnuCxx17 => &["gnu++17", "gnu++1z"],
            Self::Cxx20 => &["c++20", "c++2a"],
            Self::GnuCxx20 => &["gnu++20", "gnu++2a"],
            Self::Cxx23 => &["c++23", "c++2b"],
            Self::GnuCxx23 => &["gnu++23", "gnu++2b"],
            Self::Cxx26 => &["c++26", "c++2c"],
            Self::GnuCxx26 => &["gnu++26", "gnu++2c"],
        }
    }

    /// The spelling used when this dialect is written back out as a flag, such as `gnu17` or
    /// `c++20`.
    pub const fn canonical_name(self) -> &'static str {
        self.accepted_spellings()[0]
    }

    /// The canonical `-std=<name>` flag for this dialect.
    pub fn canonical_flag(self) -> String {
        format!("-std={}", self.canonical_name())
    }

    /// Parse the value of a `-std=` flag (`"gnu++17"`, `"iso9899:2011"`). Matching is
    /// case-sensitive, as it is in GCC and Clang.
    pub fn parse(value: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|std| std.accepted_spellings().contains(&value))
    }

    pub const fn family(self) -> LanguageFamily {
        match self {
            Self::C89
            | Self::Gnu89
            | Self::C95
            | Self::C99
            | Self::Gnu99
            | Self::C11
            | Self::Gnu11
            | Self::C17
            | Self::Gnu17
            | Self::C23
            | Self::Gnu23 => LanguageFamily::C,
            Self::Cxx98
            | Self::GnuCxx98
            | Self::Cxx11
            | Self::GnuCxx11
            | Self::Cxx14
            | Self::GnuCxx14
            | Self::Cxx17
            | Self::GnuCxx17
            | Self::Cxx20
            | Self::GnuCxx20
            | Self::Cxx23
            | Self::GnuCxx23
            | Self::Cxx26
            | Self::GnuCxx26 => LanguageFamily::Cxx,
        }
    }

    pub const fn is_c(self) -> bool {
        matches!(self.family(), LanguageFamily::C)
    }

    pub const fn is_cxx(self) -> bool {
        matches!(self.family(), LanguageFamily::Cxx)
    }

    /// True for the `gnu*` dialects.
    pub const fn has_gnu_extensions(self) -> bool {
        matches!(
            self,
            Self::Gnu89
                | Self::Gnu99
                | Self::Gnu11
                | Self::Gnu17
                | Self::Gnu23
                | Self::GnuCxx98
                | Self::GnuCxx11
                | Self::GnuCxx14
                | Self::GnuCxx17
                | Self::GnuCxx20
                | Self::GnuCxx23
                | Self::GnuCxx26
        )
    }

    /// Whether the compiler defines `__STRICT_ANSI__`: true for every ISO dialect and false for
    /// every `gnu*` one.
    pub const fn strict_ansi(self) -> bool {
        !self.has_gnu_extensions()
    }

    /// The value of `__STDC_VERSION__`. `None` for C89 and GNU89, which do not define it, and for
    /// every C++ dialect.
    pub const fn stdc_version_macro(self) -> Option<&'static str> {
        match self {
            Self::C95 => Some("199409L"),
            Self::C99 | Self::Gnu99 => Some("199901L"),
            Self::C11 | Self::Gnu11 => Some("201112L"),
            Self::C17 | Self::Gnu17 => Some("201710L"),
            Self::C23 | Self::Gnu23 => Some("202311L"),
            _ => None,
        }
    }

    /// The value of `__cplusplus`. `None` for every C dialect.
    pub const fn cplusplus_macro(self) -> Option<&'static str> {
        match self {
            Self::Cxx98 | Self::GnuCxx98 => Some("199711L"),
            Self::Cxx11 | Self::GnuCxx11 => Some("201103L"),
            Self::Cxx14 | Self::GnuCxx14 => Some("201402L"),
            Self::Cxx17 | Self::GnuCxx17 => Some("201703L"),
            Self::Cxx20 | Self::GnuCxx20 => Some("202002L"),
            Self::Cxx23 | Self::GnuCxx23 => Some("202302L"),
            Self::Cxx26 | Self::GnuCxx26 => Some("202400L"),
            _ => None,
        }
    }

    /// What the ISO base standard of this dialect contains.
    pub const fn features(self) -> StandardFeatures {
        let is_c23 = matches!(self, Self::C23 | Self::Gnu23);
        let is_cxx = self.is_cxx();
        // `__cplusplus >= 201703L`, `>= 202002L` and `>= 202302L` respectively.
        let cxx17_up = matches!(
            self,
            Self::Cxx17
                | Self::GnuCxx17
                | Self::Cxx20
                | Self::GnuCxx20
                | Self::Cxx23
                | Self::GnuCxx23
                | Self::Cxx26
                | Self::GnuCxx26
        );
        let cxx20_up = matches!(
            self,
            Self::Cxx20
                | Self::GnuCxx20
                | Self::Cxx23
                | Self::GnuCxx23
                | Self::Cxx26
                | Self::GnuCxx26
        );
        let cxx23_up = matches!(
            self,
            Self::Cxx23 | Self::GnuCxx23 | Self::Cxx26 | Self::GnuCxx26
        );
        StandardFeatures {
            c23_keywords_bool_nullptr_constexpr_typeof: is_c23,
            empty_parens_is_void: is_c23 || is_cxx,
            has_va_opt: is_c23 || cxx20_up,
            has_elifdef: is_c23 || cxx23_up,
            has_char8_t: is_c23 || cxx20_up,
            has_gnu_extensions: self.has_gnu_extensions(),
            has_concepts_and_coroutines: cxx20_up,
            has_if_constexpr_and_fold_exprs: cxx17_up,
            has_deducing_this_and_if_consteval: cxx23_up,
        }
    }

    /// The dialect `-ansi` selects: `c90` for C and `c++98` for C++.
    pub const fn ansi_for(family: LanguageFamily) -> Self {
        match family {
            LanguageFamily::C => Self::C89,
            LanguageFamily::Cxx => Self::Cxx98,
        }
    }

    /// The default dialect for a source extension (`"c"`, `".cpp"`, `"cu"`) or a `-x <language>`
    /// name (`"c++"`, `"c-header"`, `"cuda"`).
    ///
    /// - C sources and headers: `gnu23`, the GCC 15 and 16 default.
    /// - C++ sources, headers and module units: `gnu++17`, the GCC and Clang default.
    /// - CUDA sources: strict `c++17`, which `nvcc` passes to `cudafe++`.
    ///
    /// Returns `None` for anything that is not a C-family source (`"o"`, `"s"`, `"a"`). The match
    /// is case-sensitive because `.c` is C while `.C` is C++.
    pub fn default_for_extension(ext_or_x_lang: &str) -> Option<Self> {
        let key = ext_or_x_lang.strip_prefix('.').unwrap_or(ext_or_x_lang);
        match key {
            // C: sources, preprocessed output, headers, then `-x` names.
            "c" | "i" | "h" | "c-header" | "cpp-output" => Some(Self::Gnu23),
            // C++: sources, preprocessed output, headers, module units, then `-x` names.
            "cc" | "cp" | "cxx" | "cpp" | "CPP" | "c++" | "C" | "ii" | "hh" | "H" | "hp"
            | "hxx" | "hpp" | "HPP" | "h++" | "tcc" | "cppm" | "ixx" | "ccm" | "cxxm" | "c++m"
            | "c++-header" | "c++-system-header" | "c++-user-header" | "c++-cpp-output"
            | "c++-module" => Some(Self::GnuCxx17),
            // CUDA: sources, headers, preprocessed output, then `-x` names (`-x cu` is nvcc's).
            "cu" | "cuh" | "cui" | "cuda" | "cuda-cpp-output" => Some(Self::Cxx17),
            _ => None,
        }
    }

    /// The default dialect for a source file, taken from its extension.
    pub fn default_for_path(path: &Path) -> Option<Self> {
        Self::default_for_extension(path.extension()?.to_str()?)
    }

    /// A stable one-byte identifier, folded into ABI digests. A dialect keeps its value across
    /// releases even if variants are added or reordered.
    pub const fn abi_code(self) -> u8 {
        match self {
            Self::C89 => 0x01,
            Self::Gnu89 => 0x02,
            Self::C95 => 0x03,
            Self::C99 => 0x04,
            Self::Gnu99 => 0x05,
            Self::C11 => 0x06,
            Self::Gnu11 => 0x07,
            Self::C17 => 0x08,
            Self::Gnu17 => 0x09,
            Self::C23 => 0x0A,
            Self::Gnu23 => 0x0B,
            Self::Cxx98 => 0x41,
            Self::GnuCxx98 => 0x42,
            Self::Cxx11 => 0x43,
            Self::GnuCxx11 => 0x44,
            Self::Cxx14 => 0x45,
            Self::GnuCxx14 => 0x46,
            Self::Cxx17 => 0x47,
            Self::GnuCxx17 => 0x48,
            Self::Cxx20 => 0x49,
            Self::GnuCxx20 => 0x4A,
            Self::Cxx23 => 0x4B,
            Self::GnuCxx23 => 0x4C,
            Self::Cxx26 => 0x4D,
            Self::GnuCxx26 => 0x4E,
        }
    }
}

impl fmt::Display for LanguageStandard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.canonical_name())
    }
}
