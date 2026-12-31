#![deny(unsafe_code)]

use std::env;
use std::path::PathBuf;
use std::process;

use gpucc_ld::{link_files, IcfMode, LinkerConfig};

fn print_usage() {
    eprintln!(
        "Usage: gpucc-ld <inputs.o / inputs.a ...> -o <out_bin> [options]\n\
         \n\
         Options:\n\
         \x20 -o <path>            Output static ELF64 executable path\n\
         \x20 -e, --entry <sym>    Entry point symbol (default: _start)\n\
         \x20 --gc-sections        Prune unreachable sections via parallel frontier BFS\n\
         \x20 --no-gc-sections     Disable dead section elimination\n\
         \x20 --icf, --icf=all     Fold all identical code & readonly sections via 128-bit Merkle ICF\n\
         \x20 --icf=safe           Fold only non-address-taken executable sections\n\
         \x20 --no-icf             Disable identical code folding\n\
         \x20 --no-merge-strings   Disable SHF_MERGE | SHF_STRINGS string literal deduplication\n\
         \x20 --base-addr <hex>    Base virtual address (default: 0x400000)\n\
         \x20 -L <dir>, -l<lib>    Search static library lib<lib>.a in <dir> paths\n\
         \x20 --stats              Print per-stage parallel linker statistics\n\
         \x20 -h, --help           Show this help message"
    );
}

fn parse_u64(s: &str) -> Result<u64, String> {
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("invalid hex address '{s}': {e}"))
    } else {
        s.parse::<u64>()
            .map_err(|e| format!("invalid address '{s}': {e}"))
    }
}

fn resolve_lib(name: &str, search_dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let filename = if let Some(stripped) = name.strip_prefix(':') {
        stripped.to_string()
    } else {
        format!("lib{name}.a")
    };
    for dir in search_dirs {
        let candidate = dir.join(&filename);
        if candidate.is_file() {
            return Ok(candidate);
        }
    }
    Err(format!(
        "unable to find static archive '{filename}' in -L search paths"
    ))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_usage();
        return Err("missing input files".to_string());
    }

    let mut config = LinkerConfig::default();
    let mut out_path: Option<PathBuf> = None;
    let mut inputs: Vec<PathBuf> = Vec::new();
    let mut search_dirs: Vec<PathBuf> = Vec::new();
    let mut print_stats = false;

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
            "-e" | "--entry" => {
                i += 1;
                if i >= args.len() {
                    return Err(format!("{arg} requires a symbol name"));
                }
                config.entry_symbol = args[i].clone();
            }
            "--gc-sections" => config.gc_sections = true,
            "--no-gc-sections" => config.gc_sections = false,
            "--icf" | "--icf=all" => config.icf = IcfMode::All,
            "--icf=safe" => config.icf = IcfMode::Safe,
            "--no-icf" | "--icf=none" => config.icf = IcfMode::None,
            "--no-merge-strings" => config.merge_strings = false,
            "--stats" => print_stats = true,
            "--base-addr" => {
                i += 1;
                if i >= args.len() {
                    return Err("--base-addr requires an address".to_string());
                }
                config.base_addr = parse_u64(&args[i])?;
            }
            "-L" => {
                i += 1;
                if i >= args.len() {
                    return Err("-L requires a directory".to_string());
                }
                search_dirs.push(PathBuf::from(&args[i]));
            }
            "-static" | "-nostdlib" => {}
            _ if arg.starts_with("-o") => {
                out_path = Some(PathBuf::from(&arg[2..]));
            }
            _ if arg.starts_with("-e") && arg.len() > 2 => {
                config.entry_symbol = arg[2..].to_string();
            }
            _ if arg.starts_with("--entry=") => {
                config.entry_symbol = arg["--entry=".len()..].to_string();
            }
            _ if arg.starts_with("-L") => {
                search_dirs.push(PathBuf::from(&arg[2..]));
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
                inputs.push(resolve_lib(lib_name, &search_dirs)?);
            }
            _ if arg.starts_with('-') => {
                return Err(format!("unrecognized option '{arg}'"));
            }
            _ => {
                inputs.push(PathBuf::from(arg));
            }
        }
        i += 1;
    }

    if inputs.is_empty() {
        return Err("no input object or archive files specified".to_string());
    }
    let out = out_path.unwrap_or_else(|| PathBuf::from("a.out"));

    let stats = link_files(&inputs, &out, &config).map_err(|e| e.to_string())?;
    if print_stats {
        eprintln!(
            "gpucc-ld [{}]: objs={} (archive_rounds={}, extracted={}), secs={} (gc_removed={}, icf_folded={}, str_dedup={}, comdat_dropped={}), relocs={}, got={}, out_bytes={} | ingest={}us resolve={}us gc_icf={}us emit={}us",
            stats.arch_name,
            stats.active_objects,
            stats.archive_rounds,
            stats.extracted_archive_members,
            stats.total_input_sections,
            stats.gc_dead_sections_removed,
            stats.icf_folded_sections,
            stats.strings_deduplicated,
            stats.discarded_comdat_groups,
            stats.total_input_relocs,
            stats.got_entries,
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
