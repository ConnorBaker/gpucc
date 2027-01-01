//! Exact GCC `gcc/gcc.cc:1277` & `libcpp/mkdeps.cc` `.d` Makefile Dependency Formatter.
//!
//! Supports `-M`, `-MM`, `-MD`, `-MMD`, `-MF`, `-MT`, `-MQ`, and `-MP`:
//! - `escape_makefile_target_mq` implements GCC `libcpp/mkdeps.cc` `munge()` + GNU Make target
//!   colon escaping: spaces, tabs, `#`, and `:` are preceded by `2 * N + 1` backslashes (doubling
//!   any `N` immediately preceding `\` characters), `$` is escaped as `$$`, and any trailing
//!   backslashes at end-of-string are doubled so they can never escape a rule delimiter (`:` or EOL).
//! - Default `.d` path derivation matches `gcc/gcc.cc:1277`: under `-MD` / `-MMD` without `-MF`,
//!   `-o dir/sub/foo.o` derives `dir/sub/foo.d` (preserving directory prefix!), or `<stem>.d` in
//!   the current working directory when `-o` is omitted (preserving multi-dot stems such as
//!   `src/model.pb.cc` -> `model.pb.d`).
//! - `-MM` / `-MMD` exclude system headers (`-isystem`, builtin resource-dir, `-idirafter`).
//! - `-MP` emits empty phony targets for all dependency headers (excluding the primary source TU).

use std::path::{Path, PathBuf};

use rustc_hash::FxHashSet;

/// Explicit Makefile target entry specified via `-MT` (raw/literal) or `-MQ` (Makefile-quoted).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DepTarget {
    /// `-MT <target>`: emitted verbatim without escaping Makefile metacharacters.
    LiteralMt(String),
    /// `-MQ <target>`: escaped via [`escape_makefile_target_mq`].
    QuotedMq(String),
}

/// Included header dependency recorded during preprocessing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DepInclude {
    pub path: String,
    /// `true` for `-isystem`, compiler builtin resource-dir, and `-idirafter` tiers;
    /// `false` for relative `""`, `-iquote`, and `-I` tiers.
    pub is_system: bool,
}

/// Complete GCC-compatible dependency generation configuration.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DepfileOptions {
    /// Whether any of `-M`, `-MM`, `-MD`, `-MMD` was enabled.
    pub enabled: bool,
    /// `true` for `-M` / `-MM` (implies `-E`, emit dependencies instead of object compilation);
    /// `false` for `-MD` / `-MMD` (emit `.d` side-effect alongside compilation).
    pub preprocess_only: bool,
    /// `true` for `-MM` / `-MMD` (omit system headers); `false` for `-M` / `-MD`.
    pub exclude_system: bool,
    /// `-MP`: emit `<header>:` phony rules for every non-primary header dependency.
    pub phony_targets: bool,
    /// `-MF <file>`: explicit output destination for the `.d` depfile.
    pub output_file: Option<PathBuf>,
    /// Ordered list of `-MT` / `-MQ` target overrides (replaces default `.o` target if non-empty).
    pub targets: Vec<DepTarget>,
}

/// Escape a Makefile target or prerequisite string per GCC `libcpp/mkdeps.cc` (`munge()`):
/// - `' '`, `'\t'`, `'#'`, and `':'` are preceded by `2 * N + 1` backslashes (doubling any `N`
///   immediately preceding `'\\'` characters, plus one `'\\'` escaping the metacharacter itself);
/// - `'$'` is escaped as `"$$"`;
/// - Any trailing `'\\'` characters at the end of `raw` are doubled (`2 * N` total) so a trailing
///   backslash never escapes the Makefile `:` rule separator or end-of-line newline.
pub fn escape_makefile_target_mq(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len() + 8);
    let mut trailing_backslashes: usize = 0;

    for ch in raw.chars() {
        match ch {
            '\\' => {
                trailing_backslashes += 1;
                out.push('\\');
            }
            ' ' | '\t' | '#' | ':' => {
                for _ in 0..trailing_backslashes {
                    out.push('\\');
                }
                out.push('\\');
                out.push(ch);
                trailing_backslashes = 0;
            }
            '$' => {
                out.push('$');
                out.push('$');
                trailing_backslashes = 0;
            }
            _ => {
                out.push(ch);
                trailing_backslashes = 0;
            }
        }
    }

    // Double any trailing backslashes at end-of-string so they cannot escape `:` or `\n`.
    for _ in 0..trailing_backslashes {
        out.push('\\');
    }

    out
}

/// Derive the `.d` output file path according to GCC `gcc/gcc.cc:1277`:
/// 1. If `-MF <path>` is set, return `Some(path)`.
/// 2. If `-MD` or `-MMD` (side-effect mode):
///    - With `-o dir/sub/foo.o`, return `Some("dir/sub/foo.d")` (preserving directory prefix!).
///    - Without `-o`, strip source directory and append `.d` to the single-extension stem
///      (`src/foo.c` -> `foo.d`, `src/model.pb.cc` -> `model.pb.d`).
/// 3. If `-M` or `-MM` without `-MF`:
///    - With `-o <path>`, return `Some(path)`.
///    - Without `-o`, return `None` (GCC writes `-M` / `-MM` to `stdout`).
pub fn derive_depfile_output_path(
    opts: &DepfileOptions,
    source_path: &Path,
    compile_output: Option<&Path>,
) -> Option<PathBuf> {
    if !opts.enabled {
        return None;
    }
    if let Some(mf) = &opts.output_file {
        return Some(mf.clone());
    }
    if opts.preprocess_only {
        return compile_output.map(Path::to_path_buf);
    }
    if let Some(out_obj) = compile_output {
        Some(replace_or_add_d_extension(out_obj))
    } else {
        let stem = source_path
            .file_stem()
            .unwrap_or_else(|| source_path.as_os_str())
            .to_string_lossy();
        Some(PathBuf::from(format!("{stem}.d")))
    }
}

fn replace_or_add_d_extension(path: &Path) -> PathBuf {
    let mut out = path.to_path_buf();
    out.set_extension("d");
    out
}

fn derive_default_target_name(
    opts: &DepfileOptions,
    source_path: &Path,
    compile_output: Option<&Path>,
) -> String {
    if !opts.preprocess_only {
        if let Some(out_obj) = compile_output {
            return escape_makefile_target_mq(&out_obj.to_string_lossy());
        }
    }
    let stem = source_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "a".to_string());
    escape_makefile_target_mq(&format!("{stem}.o"))
}

/// Format a complete GCC/Ninja-compatible `.d` Makefile dependency file.
pub fn format_depfile(
    opts: &DepfileOptions,
    source_path: &Path,
    compile_output: Option<&Path>,
    includes: &[DepInclude],
) -> String {
    // 1. Render target header (`target1 target2:`).
    let target_str = if opts.targets.is_empty() {
        derive_default_target_name(opts, source_path, compile_output)
    } else {
        let mut rendered = Vec::with_capacity(opts.targets.len());
        for t in &opts.targets {
            match t {
                DepTarget::LiteralMt(s) => rendered.push(s.clone()),
                DepTarget::QuotedMq(s) => rendered.push(escape_makefile_target_mq(s)),
            }
        }
        rendered.join(" ")
    };

    // 2. Collect ordered, deduplicated prerequisites (primary source file first, then headers).
    let primary_src = source_path.to_string_lossy();
    let mut seen: FxHashSet<String> =
        FxHashSet::with_capacity_and_hasher(includes.len() + 1, Default::default());
    let mut escaped_deps: Vec<String> = Vec::with_capacity(includes.len() + 1);

    seen.insert(primary_src.as_ref().to_string());
    escaped_deps.push(escape_makefile_target_mq(&primary_src));

    for inc in includes {
        if opts.exclude_system && inc.is_system {
            continue;
        }
        if seen.insert(inc.path.clone()) {
            escaped_deps.push(escape_makefile_target_mq(&inc.path));
        }
    }

    // 3. Emit rule with GCC `mkdeps.cc` 75-column continuation wrapping.
    const MAX_COL: usize = 75;
    let mut out = String::with_capacity(target_str.len() + escaped_deps.len() * 32);
    out.push_str(&target_str);
    out.push(':');
    let mut col = target_str.len() + 1;

    for dep in &escaped_deps {
        if col > 1 && col + 1 + dep.len() > MAX_COL {
            out.push_str(" \\\n ");
            col = 1;
        } else {
            out.push(' ');
            col += 1;
        }
        out.push_str(dep);
        col += dep.len();
    }
    out.push('\n');

    // 4. `-MP`: emit empty phony targets for all included headers (`escaped_deps[1..]`).
    if opts.phony_targets && escaped_deps.len() > 1 {
        for header_dep in &escaped_deps[1..] {
            out.push('\n');
            out.push_str(header_dep);
            out.push_str(":\n");
        }
    }

    out
}
