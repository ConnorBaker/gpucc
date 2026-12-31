#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};

use gpucc_clang_bridge::{
    ClangAstConfig, SourceDialect, collect_header_dependencies, compile_batch_to_artifacts,
    discover_clang_binary,
};
use gpucc_driver::{
    DepInclude, DepfileOptions, FatbinImage, FatbinPackOptions, HostElfArch,
    derive_depfile_output_path, expand_response_args, format_depfile, pack_fatbin_elf_object,
};
use gpucc_ir::TargetArch;

const COMPAT_GCC_VERSION: &str = "13.3.0";
const BRIDGE_VERSION: &str = "0.1.0";

fn default_host_target() -> (TargetArch, HostElfArch, &'static str) {
    if cfg!(target_arch = "aarch64") {
        (
            TargetArch::AArch64,
            HostElfArch::AArch64,
            "aarch64-unknown-linux-gnu",
        )
    } else {
        (
            TargetArch::X86_64,
            HostElfArch::X86_64,
            "x86_64-unknown-linux-gnu",
        )
    }
}

fn target_info_from_arch(arch: TargetArch) -> (HostElfArch, &'static str) {
    match arch {
        TargetArch::AArch64 => (HostElfArch::AArch64, "aarch64-unknown-linux-gnu"),
        TargetArch::X86_64 => (HostElfArch::X86_64, "x86_64-unknown-linux-gnu"),
        TargetArch::Ptx => {
            let (_, h, t) = default_host_target();
            (h, t)
        }
    }
}

fn is_source_path(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()),
        Some("c" | "cc" | "cpp" | "cxx" | "c++" | "C" | "cu" | "i" | "ii")
    )
}

fn is_cuda_source(p: &Path) -> bool {
    matches!(p.extension().and_then(|e| e.to_str()), Some("cu"))
}

fn is_cpp_or_cuda_source(p: &Path) -> bool {
    matches!(
        p.extension().and_then(|e| e.to_str()),
        Some("cc" | "cpp" | "cxx" | "c++" | "C" | "cu" | "ii")
    )
}

fn parse_sm_number(arch: &str) -> u32 {
    arch.trim_start_matches("sm_")
        .trim_start_matches("compute_")
        .trim_end_matches('a')
        .parse::<u32>()
        .unwrap_or(90)
}

fn run_expand_response_params(raw_args: &[String]) -> ExitCode {
    let tokens = expand_response_args(raw_args).unwrap_or_else(|_| raw_args.to_vec());
    let mut out = io::stdout().lock();
    for tok in tokens {
        let _ = out.write_all(tok.as_bytes());
        let _ = out.write_all(&[0]);
    }
    let _ = out.flush();
    ExitCode::SUCCESS
}

fn print_help() {
    println!(
        "gpucc-clang-bridge — Zero-Dependency Parallel Clang C11/C++20/CUDA AST->MIR Compiler Driver\n\
         Usage:\n\
           gpucc-clang-bridge [options] <inputs.c/.cpp/.cu/.o/.a...> [-o <output>]\n\n\
         Options:\n\
           --target=<aarch64|x86_64|ptx>      Target architecture (default: host native)\n\
           -c                                 Compile to ELF64 .o (or .ptx) without linking\n\
           -std=<gnu11|c++17|c++20>           Language standard passed to Clang AST frontend\n\
           --cuda-gpu-arch=<sm_XX> / -arch .. CUDA SM target for .cu device kernels (default: sm_90)\n\
           --ptxas <path>                     Assemble SASS cubin into .nv_fatbin via ptxas\n\
           --clang <path>                     Explicit unwrapped clang++ binary path\n\
           --freestanding                     Emit freestanding _start wrapper on main()\n\
           --stats                            Report cross-TU STB_WEAK template deduplication stats\n\
           -v / --version / -dumpmachine      GCC/Clang/CMake compiler identification probes"
    );
}

fn assemble_ptx_with_ptxas(ptxas_bin: &Path, ptx_bytes: &[u8], sm_arch: &str) -> Result<Vec<u8>, String> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let ptx_path = env::temp_dir().join(format!("gpucc_bridge_{pid}_{nanos}_{sm_arch}.ptx"));
    let cubin_path = env::temp_dir().join(format!("gpucc_bridge_{pid}_{nanos}_{sm_arch}.cubin"));
    fs::write(&ptx_path, ptx_bytes)
        .map_err(|e| format!("failed writing temp PTX `{}`: {e}", ptx_path.display()))?;
    let out = Command::new(ptxas_bin)
        .arg(format!("-arch={sm_arch}"))
        .arg(&ptx_path)
        .arg("-o")
        .arg(&cubin_path)
        .output();
    let _ = fs::remove_file(&ptx_path);
    let out = out.map_err(|e| format!("failed executing ptxas `{}`: {e}", ptxas_bin.display()))?;
    if !out.status.success() {
        let _ = fs::remove_file(&cubin_path);
        return Err(format!(
            "ptxas failed for `{sm_arch}`:\n{}",
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let bytes = fs::read(&cubin_path)
        .map_err(|e| format!("failed reading cubin `{}`: {e}", cubin_path.display()))?;
    let _ = fs::remove_file(&cubin_path);
    Ok(bytes)
}

fn merge_relocatable_objects(obj_a: &[u8], obj_b: &[u8], out_path: &Path) -> Result<(), String> {
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pa = env::temp_dir().join(format!("gpucc_rel_a_{pid}_{nanos}.o"));
    let pb = env::temp_dir().join(format!("gpucc_rel_b_{pid}_{nanos}.o"));
    fs::write(&pa, obj_a).map_err(|e| format!("failed writing temp obj: {e}"))?;
    fs::write(&pb, obj_b).map_err(|e| format!("failed writing temp obj: {e}"))?;

    let ld_bin = env::var("GPUCC_TARGET_LD")
        .or_else(|_| env::var("LD"))
        .unwrap_or_else(|_| "ld".to_string());
    let status = Command::new(&ld_bin)
        .arg("-r")
        .arg(&pa)
        .arg(&pb)
        .arg("-o")
        .arg(out_path)
        .status();
    let _ = fs::remove_file(&pa);
    let _ = fs::remove_file(&pb);
    let st = status.map_err(|e| format!("failed invoking `{ld_bin} -r`: {e}"))?;
    if !st.success() {
        return Err(format!("`{ld_bin} -r` exited with {:?}", st.code()));
    }
    Ok(())
}

fn main() -> ExitCode {
    let argv0 = env::args().next().unwrap_or_default();
    let prog_base = Path::new(&argv0)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("gpucc-clang-bridge");

    let raw_args: Vec<String> = env::args().skip(1).collect();
    if prog_base == "expand-response-params" {
        return run_expand_response_params(&raw_args);
    }

    let invoked_as_cxx = prog_base.ends_with("++")
        || prog_base.ends_with("g++")
        || prog_base.ends_with("c++");

    let args = match expand_response_args(&raw_args) {
        Ok(a) => a,
        Err(e) => {
            eprintln!("{prog_base}: @response error: {e}");
            return ExitCode::FAILURE;
        }
    };

    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_help();
        return ExitCode::SUCCESS;
    }

    let (mut target_arch, _, _) = default_host_target();
    let mut compile_only = false;
    let mut preprocess_only = false;
    let mut syntax_only = false;
    let mut freestanding = false;
    let mut print_stats = false;
    let mut verbose_probe = false;
    let mut version_probe = false;
    let mut dumpmachine_probe = false;
    let mut dumpversion_probe = false;
    let mut output_path: Option<PathBuf> = None;
    let mut clang_bin: Option<PathBuf> = None;
    let mut ptxas_bin: Option<PathBuf> = env::var_os("PTXAS").map(PathBuf::from);
    let mut std_flag: Option<String> = None;
    let mut cuda_gpu_arch = "sm_90".to_string();
    let mut cuda_path: Option<PathBuf> = None;
    let mut prefer_synthetic_cuda = true;
    let mut explicit_x_lang: Option<String> = None;
    let mut frontend_args: Vec<String> = Vec::new();
    let mut linker_args: Vec<String> = Vec::new();
    let mut source_inputs: Vec<PathBuf> = Vec::new();
    let mut object_inputs: Vec<PathBuf> = Vec::new();
    let mut dep_opts = DepfileOptions::default();

    let mut i = 0usize;
    while i < args.len() {
        let a = &args[i];
        match a.as_str() {
            "-v" => verbose_probe = true,
            "--version" | "-V" => version_probe = true,
            "-dumpmachine" => dumpmachine_probe = true,
            "-dumpversion" | "-dumpfullversion" => dumpversion_probe = true,
            "-c" => compile_only = true,
            "-E" => preprocess_only = true,
            "-fsyntax-only" => syntax_only = true,
            "--freestanding" => freestanding = true,
            "--stats" => print_stats = true,
            "-nocudainc" => prefer_synthetic_cuda = true,
            "-M" | "-MM" => {
                dep_opts.enabled = true;
                dep_opts.preprocess_only = true;
                dep_opts.exclude_system = a == "-MM";
            }
            "-MD" | "-MMD" => {
                dep_opts.enabled = true;
                dep_opts.exclude_system = a == "-MMD";
            }
            "-MP" => dep_opts.phony_targets = true,
            "-MF" if i + 1 < args.len() => {
                dep_opts.output_file = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "-MT" if i + 1 < args.len() => {
                dep_opts
                    .targets
                    .push(gpucc_driver::DepTarget::LiteralMt(args[i + 1].clone()));
                i += 1;
            }
            "-MQ" if i + 1 < args.len() => {
                dep_opts
                    .targets
                    .push(gpucc_driver::DepTarget::QuotedMq(args[i + 1].clone()));
                i += 1;
            }
            "-o" if i + 1 < args.len() => {
                output_path = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--clang" if i + 1 < args.len() => {
                clang_bin = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "--ptxas" if i + 1 < args.len() => {
                ptxas_bin = Some(PathBuf::from(&args[i + 1]));
                i += 1;
            }
            "-arch" if i + 1 < args.len() => {
                cuda_gpu_arch = args[i + 1].clone();
                i += 1;
            }
            "-x" if i + 1 < args.len() => {
                explicit_x_lang = Some(args[i + 1].clone());
                i += 1;
            }
            "-target" if i + 1 < args.len() => {
                let t = &args[i + 1];
                if t.starts_with("aarch64") || t.starts_with("arm64") {
                    target_arch = TargetArch::AArch64;
                } else if t.starts_with("x86_64") {
                    target_arch = TargetArch::X86_64;
                } else if t.starts_with("nvptx") || t == "ptx" {
                    target_arch = TargetArch::Ptx;
                }
                i += 1;
            }
            "-I" | "-isystem" | "-idirafter" | "-include" | "-D" | "-U" if i + 1 < args.len() => {
                frontend_args.push(a.clone());
                frontend_args.push(args[i + 1].clone());
                i += 1;
            }
            "-L" | "-l" | "-Wl" | "-Xlinker" | "-rpath" if i + 1 < args.len() => {
                linker_args.push(a.clone());
                linker_args.push(args[i + 1].clone());
                i += 1;
            }
            "-B" if i + 1 < args.len() => {
                linker_args.push(a.clone());
                linker_args.push(args[i + 1].clone());
                i += 1;
            }
            _ if a.starts_with("--target=") => {
                let t = &a["--target=".len()..];
                if t.starts_with("aarch64") || t.starts_with("arm64") {
                    target_arch = TargetArch::AArch64;
                } else if t.starts_with("x86_64") {
                    target_arch = TargetArch::X86_64;
                } else if t.starts_with("nvptx") || t == "ptx" || t.starts_with("sm_") {
                    target_arch = TargetArch::Ptx;
                }
            }
            _ if a.starts_with("--clang=") => {
                clang_bin = Some(PathBuf::from(&a["--clang=".len()..]));
            }
            _ if a.starts_with("--ptxas=") => {
                ptxas_bin = Some(PathBuf::from(&a["--ptxas=".len()..]));
            }
            _ if a.starts_with("--cuda-gpu-arch=") => {
                cuda_gpu_arch = a["--cuda-gpu-arch=".len()..].to_string();
            }
            _ if a.starts_with("-arch=") => {
                cuda_gpu_arch = a["-arch=".len()..].to_string();
            }
            _ if a.starts_with("--cuda-path=") => {
                cuda_path = Some(PathBuf::from(&a["--cuda-path=".len()..]));
                prefer_synthetic_cuda = false;
            }
            _ if a.starts_with("-std=") => {
                std_flag = Some(a.clone());
            }
            _ if a.starts_with("-I")
                || a.starts_with("-D")
                || a.starts_with("-U")
                || a.starts_with("-isystem") =>
            {
                frontend_args.push(a.clone());
            }
            _ if a.starts_with("-L")
                || a.starts_with("-l")
                || a.starts_with("-Wl,")
                || a.starts_with("-B")
                || a == "-pthread"
                || a == "-shared"
                || a == "-static"
                || a == "-pie"
                || a == "-no-pie"
                || a == "-rdynamic" =>
            {
                linker_args.push(a.clone());
            }
            _ if a.starts_with('-') => {
                // Tolerate standard GCC/Clang optimization & warning flags (-O2, -g, -Wall, -fPIC, etc.)
                if a.starts_with("-W") && !a.starts_with("-Wl,") && a != "-Werror" {
                    frontend_args.push(a.clone());
                }
            }
            _ => {
                let p = PathBuf::from(a);
                if explicit_x_lang.is_some() || is_source_path(&p) {
                    source_inputs.push(p);
                } else {
                    object_inputs.push(p);
                }
            }
        }
        i += 1;
    }

    let (host_elf_arch, target_triple) = target_info_from_arch(target_arch);

    if dumpmachine_probe {
        println!("{target_triple}");
        return ExitCode::SUCCESS;
    }
    if dumpversion_probe {
        println!("{COMPAT_GCC_VERSION}");
        return ExitCode::SUCCESS;
    }
    if version_probe {
        let role = if invoked_as_cxx { "g++" } else { "gcc" };
        println!(
            "{prog_base} (gpucc-ng/gpucc-clang-bridge {BRIDGE_VERSION}, {role}-compatible) {COMPAT_GCC_VERSION}\n\
             Copyright (C) 2026 gpucc contributors (MIT OR Apache-2.0)"
        );
        return ExitCode::SUCCESS;
    }
    if verbose_probe {
        eprintln!(
            "gpucc-clang-bridge version {BRIDGE_VERSION} (GCC-compatible {COMPAT_GCC_VERSION})\n\
             Target: {target_triple}\n\
             Thread model: posix\n\
             gcc version {COMPAT_GCC_VERSION} (gpucc-ng {BRIDGE_VERSION})"
        );
        if source_inputs.is_empty() && object_inputs.is_empty() {
            return ExitCode::SUCCESS;
        }
    }

    if source_inputs.is_empty() && object_inputs.is_empty() {
        eprintln!("{prog_base}: error: no input files");
        return ExitCode::FAILURE;
    }

    // Forward `-E` or `-fsyntax-only` directly to unwrapped `clang++`/`clang`.
    if preprocess_only || syntax_only {
        let clang = match discover_clang_binary(clang_bin.as_deref()) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{prog_base}: {e}");
                return ExitCode::FAILURE;
            }
        };
        let mut cmd = Command::new(clang);
        if preprocess_only {
            cmd.arg("-E");
        } else {
            cmd.arg("-fsyntax-only");
        }
        if let Some(s) = &std_flag {
            cmd.arg(s);
        }
        if let Some(xl) = &explicit_x_lang {
            cmd.arg("-x").arg(xl);
        }
        cmd.args(&frontend_args);
        for sp in &source_inputs {
            cmd.arg(sp);
        }
        if let Some(out) = &output_path {
            cmd.arg("-o").arg(out);
        }
        return match cmd.status() {
            Ok(st) if st.success() => ExitCode::SUCCESS,
            _ => ExitCode::FAILURE,
        };
    }

    // `-x <lang>` forces the language of every input; otherwise each file's extension decides
    // (so `g++ a.cpp probe.c` and `gpucc-ng-c++ probe.c` both parse `probe.c` as C11).
    let forced_dialect = explicit_x_lang
        .as_deref()
        .and_then(SourceDialect::from_x_language);

    let ast_cfg = ClangAstConfig {
        clang_bin,
        // Only what the user actually wrote. The per-dialect default (`-std=gnu11` for C,
        // `-std=c++20` for C++/CUDA) is chosen per input file by `SourceDialect::std_flag`, which
        // also drops an explicit flag of the other language family: being invoked as `g++` must
        // never turn into `-x c -std=c++20`.
        std_flag,
        target_triple: Some(target_triple.to_string()),
        cuda_gpu_arch: cuda_gpu_arch.clone(),
        cuda_path,
        prefer_synthetic_cuda_prelude: prefer_synthetic_cuda,
        extra_frontend_args: frontend_args,
        forced_dialect,
        // `-c` hands every object out on its own: each must define the inline functions and
        // template instantiations it uses. Only a link in this same invocation sees all objects.
        cross_tu_weak_dedup: !compile_only,
    };

    // Emit Makefile `.d` dependency files (`-MD` / `-MMD` / `-M` / `-MM`).
    if dep_opts.enabled {
        for sp in &source_inputs {
            let dialect =
                forced_dialect.unwrap_or_else(|| SourceDialect::detect_for_path(sp, false));
            let headers = match collect_header_dependencies(
                sp,
                dialect,
                &ast_cfg,
                dep_opts.exclude_system,
            ) {
                Ok(h) => h,
                Err(e) => {
                    eprintln!("{prog_base}: {e}");
                    return ExitCode::FAILURE;
                }
            };
            // System headers were already left out by the scan itself under `-MM` / `-MMD`.
            let includes: Vec<DepInclude> = headers
                .into_iter()
                .map(|path| DepInclude {
                    path,
                    is_system: false,
                })
                .collect();
            let dep_text = format_depfile(&dep_opts, sp, output_path.as_deref(), &includes);
            if dep_opts.preprocess_only && dep_opts.output_file.is_none() && output_path.is_none() {
                print!("{dep_text}");
            } else if let Some(dep_out) =
                derive_depfile_output_path(&dep_opts, sp, output_path.as_deref())
            {
                if let Some(parent) = dep_out.parent() && !parent.as_os_str().is_empty() {
                    let _ = fs::create_dir_all(parent);
                }
                if let Err(e) = fs::write(&dep_out, dep_text) {
                    eprintln!("{prog_base}: failed writing depfile `{}`: {e}", dep_out.display());
                    return ExitCode::FAILURE;
                }
            }
        }
        if dep_opts.preprocess_only {
            return ExitCode::SUCCESS;
        }
    }

    // Pure PTX emission mode (`--target=ptx` / `--target=nvptx64`).
    if target_arch == TargetArch::Ptx {
        let (ptx_blobs, _) =
            match compile_batch_to_artifacts(&source_inputs, TargetArch::Ptx, false, &ast_cfg) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{prog_base}: PTX lowering error: {e}");
                    return ExitCode::FAILURE;
                }
            };
        let mut combined = Vec::new();
        for (_, bytes) in ptx_blobs {
            combined.extend_from_slice(&bytes);
        }
        let out = output_path.unwrap_or_else(|| PathBuf::from("a.ptx"));
        if let Err(e) = fs::write(&out, combined) {
            eprintln!("{prog_base}: failed writing `{}`: {e}", out.display());
            return ExitCode::FAILURE;
        }
        return ExitCode::SUCCESS;
    }

    // Compile all host C / C++20 / CUDA-host TUs in parallel with Cross-TU `STB_WEAK` deduplication!
    let mut compiled_host_objs: Vec<(PathBuf, Vec<u8>)> = Vec::new();
    let mut fatbin_images: Vec<FatbinImage> = Vec::new();

    if !source_inputs.is_empty() {
        let (objs, stats) = match compile_batch_to_artifacts(
            &source_inputs,
            target_arch,
            freestanding,
            &ast_cfg,
        ) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{prog_base}: compilation error: {e}");
                return ExitCode::FAILURE;
            }
        };
        if print_stats {
            eprintln!(
                "[gpucc-clang-bridge] tus={} weak_seen={} unique_compiled={} cross_tu_dedup_skipped={}",
                stats.tu_count,
                stats.total_weak_instances_seen,
                stats.unique_weak_instances_compiled,
                stats.deduplicated_weak_instances_skipped
            );
        }
        compiled_host_objs = objs;

        // For any single-source `.cu` inputs, also lower their `--cuda-device-only` kernels to PTX 8.0 (+ cubin via ptxas)!
        let cuda_inputs: Vec<PathBuf> = source_inputs
            .iter()
            .filter(|p| is_cuda_source(p) || explicit_x_lang.as_deref() == Some("cuda"))
            .cloned()
            .collect();
        if !cuda_inputs.is_empty() {
            let (ptx_units, _) = match compile_batch_to_artifacts(
                &cuda_inputs,
                TargetArch::Ptx,
                false,
                &ast_cfg,
            ) {
                Ok(r) => r,
                Err(e) => {
                    eprintln!("{prog_base}: CUDA device lowering error: {e}");
                    return ExitCode::FAILURE;
                }
            };
            let sm_num = parse_sm_number(&cuda_gpu_arch);
            for (_, ptx_bytes) in ptx_units {
                let ptx_str = String::from_utf8_lossy(&ptx_bytes);
                if ptx_str.contains(".entry ") || ptx_str.contains(".func ") {
                    if let Some(ptxas) = &ptxas_bin {
                        match assemble_ptx_with_ptxas(ptxas, &ptx_bytes, &cuda_gpu_arch) {
                            Ok(cubin) => fatbin_images.push(FatbinImage::cubin(sm_num, cubin)),
                            Err(e) => {
                                eprintln!("{prog_base}: ptxas error: {e}");
                                return ExitCode::FAILURE;
                            }
                        }
                    }
                    fatbin_images.push(FatbinImage::ptx(sm_num, 8, 0, ptx_bytes));
                }
            }
        }
    }

    // `-c` Compile-only mode: write `.o` output(s)!
    if compile_only {
        if compiled_host_objs.len() > 1 && output_path.is_some() {
            eprintln!("{prog_base}: cannot specify `-o` with `-c` when compiling multiple files");
            return ExitCode::FAILURE;
        }
        let fatbin_obj_opt = if !fatbin_images.is_empty() {
            match pack_fatbin_elf_object(
                &fatbin_images,
                &FatbinPackOptions {
                    host_arch: host_elf_arch,
                    rdc: false,
                    ..FatbinPackOptions::default()
                },
            ) {
                Ok(fb) => Some(fb),
                Err(e) => {
                    eprintln!("{prog_base}: fatbin packaging error: {e}");
                    return ExitCode::FAILURE;
                }
            }
        } else {
            None
        };

        for (idx, (src_path, host_bytes)) in compiled_host_objs.iter().enumerate() {
            let out_file = if let Some(explicit) = &output_path {
                explicit.clone()
            } else {
                let stem = src_path
                    .file_stem()
                    .map(|s| s.to_string_lossy().into_owned())
                    .unwrap_or_else(|| format!("out_{idx}"));
                PathBuf::from(format!("{stem}.o"))
            };
            if let Some(parent) = out_file.parent() && !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
            if idx == 0
                && let Some(fb_bytes) = &fatbin_obj_opt
            {
                if let Err(e) = merge_relocatable_objects(host_bytes, fb_bytes, &out_file) {
                    eprintln!("{prog_base}: relocatable fatbin merge error: {e}");
                    return ExitCode::FAILURE;
                }
            } else if let Err(e) = fs::write(&out_file, host_bytes) {
                eprintln!("{prog_base}: failed writing `{}`: {e}", out_file.display());
                return ExitCode::FAILURE;
            }
        }
        return ExitCode::SUCCESS;
    }

    // Link stage: materialize temporary `.o` files (including any packaged `.nv_fatbin` ELF64 `.o`)
    // and link via target system driver (`GPUCC_TARGET_CXX` / `GPUCC_TARGET_CC` / `g++` / `cc`).
    let pid = std::process::id();
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let temp_dir = env::temp_dir().join(format!("gpucc_bridge_link_{pid}_{nanos}"));
    if let Err(e) = fs::create_dir_all(&temp_dir) {
        eprintln!("{prog_base}: failed creating temp link dir: {e}");
        return ExitCode::FAILURE;
    }

    let mut temp_objs: Vec<PathBuf> = Vec::new();
    for (idx, (_, bytes)) in compiled_host_objs.iter().enumerate() {
        let p = temp_dir.join(format!("tu_{idx}.o"));
        if let Err(e) = fs::write(&p, bytes) {
            let _ = fs::remove_dir_all(&temp_dir);
            eprintln!("{prog_base}: failed staging object: {e}");
            return ExitCode::FAILURE;
        }
        temp_objs.push(p);
    }

    if !fatbin_images.is_empty() {
        match pack_fatbin_elf_object(
            &fatbin_images,
            &FatbinPackOptions {
                host_arch: host_elf_arch,
                rdc: false,
                global_wrapper_symbol: Some("__gpucc_fatbin_wrapper".to_string()),
                scrub_nix_store_paths: true,
                ..FatbinPackOptions::default()
            },
        ) {
            Ok(fb_bytes) => {
                let p = temp_dir.join("gpucc_device_fatbin.o");
                if let Err(e) = fs::write(&p, fb_bytes) {
                    let _ = fs::remove_dir_all(&temp_dir);
                    eprintln!("{prog_base}: failed staging fatbin object: {e}");
                    return ExitCode::FAILURE;
                }
                temp_objs.push(p);
            }
            Err(e) => {
                let _ = fs::remove_dir_all(&temp_dir);
                eprintln!("{prog_base}: fatbin packaging error: {e}");
                return ExitCode::FAILURE;
            }
        }
    }

    let needs_cxx_link = invoked_as_cxx
        || source_inputs.iter().any(|p| is_cpp_or_cuda_source(p))
        || explicit_x_lang
            .as_deref()
            .map(|x| x.contains("c++") || x == "cuda")
            .unwrap_or(false);

    let link_driver = if needs_cxx_link {
        env::var("GPUCC_TARGET_CXX").unwrap_or_else(|_| "g++".to_string())
    } else {
        env::var("GPUCC_TARGET_CC").unwrap_or_else(|_| "gcc".to_string())
    };

    let out_exe = output_path.unwrap_or_else(|| PathBuf::from("a.out"));
    if let Some(parent) = out_exe.parent() && !parent.as_os_str().is_empty() {
        let _ = fs::create_dir_all(parent);
    }

    let mut link_cmd = Command::new(&link_driver);
    for p in &temp_objs {
        link_cmd.arg(p);
    }
    for p in &object_inputs {
        link_cmd.arg(p);
    }
    if freestanding {
        link_cmd.arg("-nostdlib");
    }
    link_cmd.args(&linker_args);
    link_cmd.arg("-o").arg(&out_exe);

    let status = link_cmd.status();
    let _ = fs::remove_dir_all(&temp_dir);

    match status {
        Ok(st) if st.success() => ExitCode::SUCCESS,
        Ok(st) => {
            eprintln!(
                "{prog_base}: linker `{link_driver}` failed with status {:?}",
                st.code()
            );
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("{prog_base}: failed invoking linker `{link_driver}`: {e}");
            ExitCode::FAILURE
        }
    }
}
