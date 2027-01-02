#![deny(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::process;

use gpucc_ld::{
    default_backend, link_cli_file_specs_with_backend, push_exclude_libs, resolve_library_in_dirs,
    BuildIdStyle, CliFileSpec,
    IcfMode, LinkerConfig, OutputKind, SymbolicMode, UnresolvedSymbolsPolicy,
};

fn print_usage() {
    eprintln!(
        "Usage: gpucc-ld <inputs.o / inputs.a / inputs.so ...> -o <out_bin> [options]\n\
         \n\
         Options:\n\
         \x20 -o <path>                 Output ELF64 executable or shared library path\n\
         \x20 -shared                   Emit position-independent shared library (ET_DYN .so)\n\
         \x20 -pie / -no-pie            Emit position-independent (ET_DYN) or fixed-base (ET_EXEC) executable\n\
         \x20 -static                   Force static linking (search only lib<name>.a, omit PT_INTERP)\n\
         \x20 -e, --entry <sym>         Entry point symbol (default: _start)\n\
         \x20 -init <sym>, -fini <sym>  Set DT_INIT / DT_FINI initializer and finalizer symbol names\n\
         \x20 -u, --undefined <sym>     Force symbol to enter link as an undefined root\n\
         \x20 -L <dir>, -l<lib>         Search lib<lib>.so then lib<lib>.a (or lib<lib>.a under -static)\n\
         \x20 --as-needed               Emit DT_NEEDED only for .so libraries resolving live symbols\n\
         \x20 --no-as-needed            Always emit DT_NEEDED for linked .so libraries\n\
         \x20 --whole-archive           Eagerly include all object members from subsequent .a archives\n\
         \x20 --no-whole-archive        Restore demand-driven .a archive member extraction\n\
         \x20 --start-group, -(         Begin positional archive group (resolved to fixed point)\n\
         \x20 --end-group, -)           End positional archive group\n\
         \x20 --exclude-libs <libs>     Demote STV_DEFAULT definitions from matching .a archives (or ALL) to STV_HIDDEN\n\
         \x20 -E, --export-dynamic      Export all defined global/weak symbols of an executable into .dynsym\n\
         \x20 -Bsymbolic                In -shared, bind defined symbols locally and emit DT_SYMBOLIC / DF_SYMBOLIC\n\
         \x20 -Bsymbolic-functions      In -shared, bind defined STT_FUNC symbols locally\n\
         \x20 --eh-frame-hdr            Construct binary-search .eh_frame_hdr and emit PT_GNU_EH_FRAME\n\
         \x20 --build-id[=STYLE]        Emit .note.gnu.build-id + PT_NOTE (none, fast, md5, sha1, uuid, 0xHEX)\n\
         \x20 -rpath <dir>, -rpath=<d>  Append runtime library search path (DT_RUNPATH)\n\
         \x20 -soname <name>            Set shared library DT_SONAME\n\
         \x20 --dynamic-linker <path>   Set ELF PT_INTERP dynamic linker path\n\
         \x20 --sysroot=<dir>           Sysroot directory for GNU ld linker script paths\n\
         \x20 --gc-sections             Prune unreachable sections via parallel frontier BFS\n\
         \x20 --no-gc-sections          Disable dead section elimination\n\
         \x20 --icf, --icf=all          Fold all identical code & readonly sections via 128-bit Merkle ICF\n\
         \x20 --icf=safe                Fold only non-address-taken executable sections\n\
         \x20 --no-icf                  Disable identical code folding\n\
         \x20 --no-merge-strings        Disable SHF_MERGE | SHF_STRINGS string literal deduplication\n\
         \x20 --veneer-range <bytes>    AArch64 CALL26/JUMP26 veneer threshold (default: 0x8000000 = 128 MiB)\n\
         \x20 --fatbin-after-bss        Force post-.bss high-VMA PT_LOAD placement for .nv_fatbin\n\
         \x20 -z now / -z lazy          Bind PLT imports at load time (DT_BIND_NOW, .got.plt in RELRO) or lazily (default)\n\
         \x20 --version-script=<file>   GNU ld version script: export control (global:/local:) and symbol versions\n\
         \x20 --dynamic-list=<file>     In -shared, keep only the listed symbols preemptible\n\
         \x20 --retain-symbols-file=<f> Keep only the listed symbols in .symtab\n\
         \x20 --no-tls-optimize         Keep __tls_get_addr General/Local-Dynamic sequences in executables\n\
         \x20 --tls-optimize            Relax them to Local-Exec / Initial-Exec (default)\n\
         \x20 --symbol-ordering-file=<f> Place the sections defining the listed symbols first, in file order\n\
         \x20 -z defs, --no-undefined   Report unresolved references from object files (also in -shared)\n\
         \x20 -z undefs                 Allow them again in -shared (default)\n\
         \x20 --[no-]allow-shlib-undefined  Allow (default) / report undefined symbols of linked shared libraries\n\
         \x20 --unresolved-symbols=<m>  ignore-all, report-all, ignore-in-object-files, ignore-in-shared-libs\n\
         \x20 -z muldefs, --allow-multiple-definition  The first definition of a symbol wins\n\
         \x20 -Map=<file>, -Map <file>  Write a deterministic link map\n\
         \x20 --warn-common, --fatal-warnings, -O<n>, --threads[=N]  Accepted and ignored\n\
         \x20 --base-addr <hex>         Base virtual address for ET_EXEC (default: 0x400000)\n\
         \x20 --stats                   Print per-stage parallel linker statistics\n\
         \x20 -h, --help                Show this help message"
    );
}

fn parse_u64(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex value '{s}': {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid integer '{s}': {e}"))
    }
}

/// `-z defs` / `--no-undefined`: the last option on the command line wins over an earlier
/// `--unresolved-symbols=ignore-*` for object files (as in GNU ld).
fn set_no_undefined(config: &mut LinkerConfig) {
    config.no_undefined = true;
    config.unresolved_symbols = match config.unresolved_symbols {
        UnresolvedSymbolsPolicy::IgnoreAll => UnresolvedSymbolsPolicy::IgnoreInSharedLibs,
        UnresolvedSymbolsPolicy::IgnoreInObjectFiles => UnresolvedSymbolsPolicy::ReportAll,
        other => other,
    };
}

/// `--allow-shlib-undefined` / `--no-allow-shlib-undefined`: likewise adjusts the shared
/// library half of an earlier `--unresolved-symbols=` mode.
fn set_allow_shlib_undefined(config: &mut LinkerConfig, allow: bool) {
    config.allow_shlib_undefined = Some(allow);
    config.unresolved_symbols = match (config.unresolved_symbols, allow) {
        (UnresolvedSymbolsPolicy::ReportAll, true) => UnresolvedSymbolsPolicy::IgnoreInSharedLibs,
        (UnresolvedSymbolsPolicy::IgnoreInObjectFiles, true) => UnresolvedSymbolsPolicy::IgnoreAll,
        (UnresolvedSymbolsPolicy::IgnoreAll, false) => {
            UnresolvedSymbolsPolicy::IgnoreInObjectFiles
        }
        (UnresolvedSymbolsPolicy::IgnoreInSharedLibs, false) => UnresolvedSymbolsPolicy::ReportAll,
        (other, _) => other,
    };
}

/// Apply a `-z <keyword>` option; unknown keywords are accepted and ignored.
fn apply_z_keyword(config: &mut LinkerConfig, keyword: &str) {
    match keyword {
        "now" => config.bind_now = true,
        "lazy" => config.bind_now = false,
        "defs" => set_no_undefined(config),
        "undefs" => config.no_undefined = false,
        "muldefs" => config.allow_multiple_definition = true,
        _ => {}
    }
}

/// Options taking a symbol-control file, as `--opt=<file>` or `--opt <file>`.
const SYMBOL_FILE_OPTIONS: [&str; 8] = [
    "--symbol-ordering-file",
    "-symbol-ordering-file",
    "--version-script",
    "-version-script",
    "--dynamic-list",
    "-dynamic-list",
    "--retain-symbols-file",
    "-retain-symbols-file",
];

fn apply_symbol_file_option(
    config: &mut LinkerConfig,
    option: &str,
    path: &str,
) -> Result<(), String> {
    if path.is_empty() {
        return Err(format!("{option} requires a file path"));
    }
    match option.trim_start_matches('-') {
        "version-script" => config.load_version_script(path),
        "dynamic-list" => config.load_dynamic_list(path),
        "symbol-ordering-file" => config.load_symbol_ordering_file(path),
        _ => config.load_retain_symbols_file(path),
    }
    .map_err(|e| e.to_string())
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("missing input files".to_string());
    }

    let mut config = LinkerConfig::default();
    let mut out_path: Option<PathBuf> = None;
    let mut inputs: Vec<CliFileSpec> = Vec::new();
    let mut print_stats = false;

    let mut static_flag_forced = false;
    let mut allow_shared_lib_search = true;
    let mut cur_as_needed: Option<bool> = None;
    let mut cur_whole_archive = false;
    let mut group_depth: usize = 0;
    let mut next_group_id: u32 = 0;
    let mut cur_group_id: Option<u32> = None;
    let mut state_stack: Vec<(Option<bool>, bool, bool)> = Vec::new();

    let mut i = 0usize;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage();
                return Ok(());
            }
            "-o" => {
                i += 1;
                if i >= args.len() {
                    return Err("-o requires an output path".to_string());
                }
                out_path = Some(PathBuf::from(&args[i]));
            }
            "-shared" | "--shared" | "-Bshareable" => {
                config.output_kind = OutputKind::SharedLib;
                static_flag_forced = false;
                allow_shared_lib_search = true;
            }
            "-pie" | "--pie" => {
                config.output_kind = OutputKind::PieExec;
                static_flag_forced = false;
                allow_shared_lib_search = true;
            }
            "-no-pie" | "--no-pie" => {
                if config.output_kind == OutputKind::PieExec {
                    config.output_kind = OutputKind::StaticExec;
                }
            }
            "-static" => {
                config.output_kind = OutputKind::StaticExec;
                static_flag_forced = true;
                allow_shared_lib_search = false;
            }
            "-Bstatic" | "-dn" | "-non_shared" => {
                allow_shared_lib_search = false;
            }
            "-Bdynamic" | "-dy" | "-call_shared" => {
                allow_shared_lib_search = true;
            }
            "--as-needed" => {
                cur_as_needed = Some(true);
                config.as_needed = true;
            }
            "--no-as-needed" => {
                cur_as_needed = Some(false);
            }
            "--whole-archive" | "-whole-archive" => {
                cur_whole_archive = true;
            }
            "--no-whole-archive" | "-no-whole-archive" => {
                cur_whole_archive = false;
            }
            "--start-group" | "-start-group" | "-(" => {
                if group_depth == 0 {
                    cur_group_id = Some(next_group_id);
                    next_group_id += 1;
                }
                group_depth += 1;
            }
            "--end-group" | "-end-group" | "-)" => {
                if group_depth == 0 {
                    return Err(format!("unmatched '{arg}' without preceding --start-group / -("));
                }
                group_depth -= 1;
                if group_depth == 0 {
                    cur_group_id = None;
                }
            }
            "--exclude-libs" | "-exclude-libs" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a library list"));
                }
                push_exclude_libs(&mut config.exclude_libs, &args[i]);
            }
            "-E" | "--export-dynamic" | "-export-dynamic" | "-rdynamic" => {
                config.export_dynamic = true;
            }
            "--no-export-dynamic" | "-no-export-dynamic" => {
                config.export_dynamic = false;
            }
            "-Bsymbolic" | "--Bsymbolic" => {
                config.symbolic = SymbolicMode::All;
            }
            "-Bsymbolic-functions" | "--Bsymbolic-functions" => {
                config.symbolic = SymbolicMode::Functions;
            }
            "-Bno-symbolic" | "--no-Bsymbolic" => {
                config.symbolic = SymbolicMode::None;
            }
            "--eh-frame-hdr" | "-eh-frame-hdr" => {
                config.eh_frame_hdr = true;
            }
            "--no-eh-frame-hdr" => {
                config.eh_frame_hdr = false;
            }
            "--build-id" | "-build-id" => {
                config.build_id = BuildIdStyle::Sha1;
            }
            "--push-state" => {
                state_stack.push((cur_as_needed, allow_shared_lib_search, cur_whole_archive));
            }
            "--pop-state" => {
                if let Some((saved_an, saved_sh, saved_wa)) = state_stack.pop() {
                    cur_as_needed = saved_an;
                    allow_shared_lib_search = saved_sh;
                    cur_whole_archive = saved_wa;
                }
            }
            "-rpath" | "--rpath" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a directory"));
                }
                config.rpaths.push(args[i].clone());
            }
            "-soname" | "--soname" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a library soname"));
                }
                config.soname = Some(args[i].clone());
            }
            "--dynamic-linker" | "-dynamic-linker" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires an interpreter path"));
                }
                config.dynamic_linker = Some(args[i].clone());
            }
            "--sysroot" => {
                i += 1;
                if i >= args.len() {
                    return Err("--sysroot requires a directory".to_string());
                }
                config.sysroot = Some(PathBuf::from(&args[i]));
            }
            "-e" | "--entry" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.entry_symbol = args[i].clone();
            }
            "-init" | "--init" => {
                i += 1;
                if i >= args.len() || args[i].is_empty() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.init_symbol = Some(args[i].clone());
            }
            "-fini" | "--fini" => {
                i += 1;
                if i >= args.len() || args[i].is_empty() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.fini_symbol = Some(args[i].clone());
            }
            "-u" | "--undefined" | "-undefined" => {
                i += 1;
                if i >= args.len() || args[i].is_empty() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.undefined_symbols.push(args[i].clone());
            }
            "--gc-sections" => config.gc_sections = true,
            "--no-gc-sections" => config.gc_sections = false,
            "--icf" | "--icf=all" => config.icf = IcfMode::All,
            "--icf=safe" => config.icf = IcfMode::Safe,
            "--no-icf" | "--icf=none" => config.icf = IcfMode::None,
            "--no-merge-strings" => config.merge_strings = false,
            "--fatbin-after-bss" => config.fatbin_after_bss = true,
            "--stats" => print_stats = true,
            "--tls-optimize" => config.tls_optimize = true,
            "--no-tls-optimize" => config.tls_optimize = false,
            "--base-addr" => {
                i += 1;
                if i >= args.len() {
                    return Err("--base-addr requires an address".to_string());
                }
                config.base_addr = parse_u64(&args[i])?;
            }
            "--veneer-range" => {
                i += 1;
                if i >= args.len() {
                    return Err("--veneer-range requires a byte count".to_string());
                }
                config.veneer_range_bytes = parse_u64(&args[i])?;
            }
            "-L" => {
                i += 1;
                if i >= args.len() {
                    return Err("-L requires a directory".to_string());
                }
                config.search_dirs.push(PathBuf::from(&args[i]));
            }
            "-z" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires an argument"));
                }
                apply_z_keyword(&mut config, &args[i]);
            }
            "--version-script"
            | "-version-script"
            | "--dynamic-list"
            | "-dynamic-list"
            | "--retain-symbols-file"
            | "-retain-symbols-file"
            | "--symbol-ordering-file"
            | "-symbol-ordering-file" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a file path"));
                }
                apply_symbol_file_option(&mut config, arg, &args[i])?;
            }
            "-m" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires an argument"));
                }
            }
            "--no-undefined" | "-no-undefined" => set_no_undefined(&mut config),
            "--allow-shlib-undefined" | "-allow-shlib-undefined" => {
                set_allow_shlib_undefined(&mut config, true);
            }
            "--no-allow-shlib-undefined" | "-no-allow-shlib-undefined" => {
                set_allow_shlib_undefined(&mut config, false);
            }
            "--allow-multiple-definition" | "-allow-multiple-definition" => {
                config.allow_multiple_definition = true;
            }
            "--unresolved-symbols" | "-unresolved-symbols" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a mode"));
                }
                config.unresolved_symbols = UnresolvedSymbolsPolicy::parse(&args[i])?;
            }
            "-Map" | "--Map" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a file path"));
                }
                config.map_file = Some(PathBuf::from(&args[i]));
            }
            // GNU ld takes the optimization level as a separate word too.
            "-O" | "--thread-count" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires an argument"));
                }
            }
            "-nostdlib"
            | "-EL"
            | "-X"
            | "--fix-cortex-a53-843419"
            | "--warn-common"
            | "--no-warn-common"
            | "--fatal-warnings"
            | "--no-fatal-warnings"
            | "--warn-symbol-ordering"
            | "--no-warn-symbol-ordering"
            | "--threads"
            | "--no-threads" => {}
            _ if arg.starts_with("--threads=") || arg.starts_with("--thread-count=") => {}
            _ if arg.len() > 2
                && arg.starts_with("-O")
                && arg[2..].chars().all(|c| c.is_ascii_alphanumeric()) => {}
            _ if arg.starts_with("--unresolved-symbols=") => {
                config.unresolved_symbols =
                    UnresolvedSymbolsPolicy::parse(&arg["--unresolved-symbols=".len()..])?;
            }
            _ if arg.starts_with("-unresolved-symbols=") => {
                config.unresolved_symbols =
                    UnresolvedSymbolsPolicy::parse(&arg["-unresolved-symbols=".len()..])?;
            }
            _ if arg.starts_with("--undefined=") || arg.starts_with("-undefined=") => {
                let (_, sym) = arg.split_once('=').unwrap_or((arg, ""));
                if sym.is_empty() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.undefined_symbols.push(sym.to_string());
            }
            _ if arg.starts_with("-u") && arg.len() > 2 => {
                config.undefined_symbols.push(arg[2..].to_string());
            }
            _ if arg.starts_with("-Map=") || arg.starts_with("--Map=") => {
                let (_, path) = arg.split_once('=').unwrap_or((arg, ""));
                if path.is_empty() {
                    return Err("-Map requires a file path".to_string());
                }
                config.map_file = Some(PathBuf::from(path));
            }
            _ if arg.starts_with("-o") => {
                out_path = Some(PathBuf::from(&arg[2..]));
            }
            _ if arg.starts_with("-e") && arg.len() > 2 => {
                config.entry_symbol = arg[2..].to_string();
            }
            _ if arg.starts_with("--entry=") => {
                config.entry_symbol = arg["--entry=".len()..].to_string();
            }
            _ if arg.starts_with("-init=") || arg.starts_with("--init=") => {
                let (_, sym) = arg.split_once('=').unwrap_or((arg, ""));
                if sym.is_empty() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.init_symbol = Some(sym.to_string());
            }
            _ if arg.starts_with("-fini=") || arg.starts_with("--fini=") => {
                let (_, sym) = arg.split_once('=').unwrap_or((arg, ""));
                if sym.is_empty() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.fini_symbol = Some(sym.to_string());
            }
            _ if arg.starts_with("-rpath=") => {
                config.rpaths.push(arg["-rpath=".len()..].to_string());
            }
            _ if arg.starts_with("--rpath=") => {
                config.rpaths.push(arg["--rpath=".len()..].to_string());
            }
            _ if arg.starts_with("-soname=") => {
                config.soname = Some(arg["-soname=".len()..].to_string());
            }
            _ if arg.starts_with("--soname=") => {
                config.soname = Some(arg["--soname=".len()..].to_string());
            }
            _ if arg.starts_with("--dynamic-linker=") => {
                config.dynamic_linker = Some(arg["--dynamic-linker=".len()..].to_string());
            }
            _ if arg.starts_with("-dynamic-linker=") => {
                config.dynamic_linker = Some(arg["-dynamic-linker=".len()..].to_string());
            }
            _ if arg.starts_with("--sysroot=") => {
                config.sysroot = Some(PathBuf::from(&arg["--sysroot=".len()..]));
            }
            _ if arg.starts_with("--veneer-range=") => {
                config.veneer_range_bytes = parse_u64(&arg["--veneer-range=".len()..])?;
            }
            _ if arg.starts_with("--base-addr=") => {
                config.base_addr = parse_u64(&arg["--base-addr=".len()..])?;
            }
            _ if SYMBOL_FILE_OPTIONS
                .iter()
                .any(|opt| arg.strip_prefix(opt).is_some_and(|rest| rest.starts_with('='))) =>
            {
                let (opt, path) = arg.split_once('=').unwrap_or((arg, ""));
                apply_symbol_file_option(&mut config, opt, path)?;
            }
            _ if arg.starts_with("-z") => apply_z_keyword(&mut config, &arg[2..]),
            _ if arg.starts_with("--exclude-libs=") => {
                push_exclude_libs(&mut config.exclude_libs, &arg["--exclude-libs=".len()..]);
            }
            _ if arg.starts_with("-exclude-libs=") => {
                push_exclude_libs(&mut config.exclude_libs, &arg["-exclude-libs=".len()..]);
            }
            _ if arg.starts_with("--build-id=") => {
                config.build_id = BuildIdStyle::parse(&arg["--build-id=".len()..])?;
            }
            _ if arg.starts_with("-build-id=") => {
                config.build_id = BuildIdStyle::parse(&arg["-build-id=".len()..])?;
            }
            _ if arg.starts_with("--hash-style=") || arg.starts_with("-m") => {}
            _ if arg.starts_with("-L") => {
                config.search_dirs.push(PathBuf::from(&arg[2..]));
            }
            _ if arg.starts_with("-l") => {
                let lib_name = if arg.len() > 2 {
                    &arg[2..]
                } else {
                    i += 1;
                    if i >= args.len() {
                        return Err("-l requires a library name".to_string());
                    }
                    &args[i]
                };
                let resolved = resolve_library_in_dirs(
                    lib_name,
                    &config.search_dirs,
                    allow_shared_lib_search && !static_flag_forced,
                )
                .map_err(|e| e.to_string())?;
                inputs.push(CliFileSpec {
                    path: resolved,
                    as_needed: cur_as_needed,
                    whole_archive: cur_whole_archive,
                    group_id: cur_group_id,
                });
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unrecognized option '{arg}'"));
            }
            _ => {
                inputs.push(CliFileSpec {
                    path: PathBuf::from(arg),
                    as_needed: cur_as_needed,
                    whole_archive: cur_whole_archive,
                    group_id: cur_group_id,
                });
            }
        }
        i += 1;
    }

    if group_depth != 0 {
        return Err("unclosed --start-group / -( without matching --end-group / -)".to_string());
    }
    if inputs.is_empty() {
        return Err("no input object, archive, or shared library files specified".to_string());
    }
    let out = out_path.unwrap_or_else(|| PathBuf::from("a.out"));

    let backend = default_backend();
    let stats = link_cli_file_specs_with_backend(&inputs, &out, &config, !static_flag_forced, backend)
        .map_err(|e| e.to_string())?;
    if print_stats {
        eprintln!(
            "gpucc-ld: {} | gpu_dispatches={} wave_relocs={}",
            backend.describe(),
            backend.stats().gpu_dispatches,
            stats.wave_relocs,
        );
        eprintln!(
            "gpucc-ld [{}]: objs={} dsos={}/{} (archive_rounds={}, extracted={}), secs={} (gc_removed={}, icf_folded={}, str_dedup={}, comdat_dropped={}), relocs={}, got={}, plt={}, veneers={}, out_bytes={} | ingest={}us resolve={}us gc_icf={}us emit={}us",
            stats.arch_name,
            stats.active_objects,
            stats.needed_shared_libraries,
            stats.shared_libraries,
            stats.archive_rounds,
            stats.extracted_archive_members,
            stats.total_input_sections,
            stats.gc_dead_sections_removed,
            stats.icf_folded_sections,
            stats.strings_deduplicated,
            stats.discarded_comdat_groups,
            stats.total_input_relocs,
            stats.got_entries,
            stats.plt_entries,
            stats.veneers_inserted,
            stats.output_bytes,
            stats.ingest_us,
            stats.resolve_us,
            stats.gc_icf_us,
            stats.layout_emit_us,
        );
    }
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("gpucc-ld: error: {err}");
        process::exit(1);
    }
}
