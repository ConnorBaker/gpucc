//! CLI driver for `gpucc-ir`:
//! `gpucc-ir compile <inputs.c/cu...> --target=aarch64|x86_64|ptx -o <out> [--freestanding] [--gpu-arch=sm_90]`

use std::env;
use std::fs;
use std::process;

use gpucc_ir::algebra::{ParallelCpuBackend, RuntimeBackend, SequentialBackend};
use gpucc_ir::{
    compile_pipeline_for_target, emit_target_artifact_with_backend, EmitOptions, TargetArch,
};

fn print_usage() {
    eprintln!(
        "Usage:\n  gpucc-ir compile <inputs.c/cu...> --target=aarch64|x86_64|ptx -o <output> [--freestanding] [--fpic|-fPIC] [--gpu-arch=sm_90] [--backend=parallel|sequential] [--stats]"
    );
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        process::exit(if args.is_empty() { 1 } else { 0 });
    }

    if args[0] != "compile" {
        eprintln!("error: unknown subcommand `{}` (expected `compile`)", args[0]);
        print_usage();
        process::exit(1);
    }

    let mut inputs: Vec<String> = Vec::new();
    let mut target_str: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut use_seq = false;
    let mut show_stats = false;
    let mut opts = EmitOptions::default();

    let mut i = 1usize;
    while i < args.len() {
        let arg = &args[i];
        if let Some(t) = arg.strip_prefix("--target=") {
            target_str = Some(t.to_string());
        } else if arg == "--target" || arg == "-t" {
            i += 1;
            if i >= args.len() {
                eprintln!("error: missing value after `{arg}`");
                process::exit(1);
            }
            target_str = Some(args[i].clone());
        } else if let Some(o) = arg.strip_prefix("-o=") {
            out_path = Some(o.to_string());
        } else if arg == "-o" || arg == "--output" {
            i += 1;
            if i >= args.len() {
                eprintln!("error: missing path after `{arg}`");
                process::exit(1);
            }
            out_path = Some(args[i].clone());
        } else if let Some(b) = arg.strip_prefix("--backend=") {
            use_seq = match b {
                "sequential" | "seq" => true,
                "parallel" | "par" => false,
                other => {
                    eprintln!("error: unknown backend `{other}`");
                    process::exit(1);
                }
            };
        } else if arg == "--freestanding" {
            opts.freestanding = true;
        } else if arg == "--fpic" || arg == "-fPIC" || arg == "-fpic" {
            opts.pic = true;
        } else if let Some(arch) = arg.strip_prefix("--gpu-arch=") {
            opts.gpu_arch = arch.to_string();
        } else if arg == "--gpu-arch" {
            i += 1;
            if i >= args.len() {
                eprintln!("error: missing value after `--gpu-arch`");
                process::exit(1);
            }
            opts.gpu_arch = args[i].clone();
        } else if arg == "--stats" {
            show_stats = true;
        } else if arg.starts_with('-') {
            eprintln!("error: unrecognized flag `{arg}`");
            print_usage();
            process::exit(1);
        } else {
            inputs.push(arg.clone());
        }
        i += 1;
    }

    if inputs.is_empty() {
        eprintln!("error: no input `.c`/`.cu` files specified");
        print_usage();
        process::exit(1);
    }
    let Some(t_str) = target_str else {
        eprintln!("error: `--target=aarch64|x86_64|ptx` is required");
        process::exit(1);
    };
    let target = match TargetArch::parse(&t_str) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("error: {e}");
            process::exit(1);
        }
    };
    let Some(out_file) = out_path else {
        eprintln!("error: `-o <output>` is required");
        process::exit(1);
    };

    let mut loaded: Vec<(String, String)> = Vec::with_capacity(inputs.len());
    for path in &inputs {
        match fs::read_to_string(path) {
            Ok(content) => loaded.push((path.clone(), content)),
            Err(e) => {
                eprintln!("error: failed to read `{path}`: {e}");
                process::exit(1);
            }
        }
    }

    let pairs: Vec<(&str, &str)> = loaded
        .iter()
        .map(|(p, c)| (p.as_str(), c.as_str()))
        .collect();

    let backend = if use_seq {
        RuntimeBackend::Sequential(SequentialBackend)
    } else {
        RuntimeBackend::Parallel(ParallelCpuBackend::default())
    };

    let pipeline = match compile_pipeline_for_target(&pairs, target, &backend) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("compilation error: {e}");
            process::exit(1);
        }
    };

    if show_stats {
        eprintln!(
            "[gpucc-ir] TUs={} | HIR funcs={} | template calls={} -> unique monomorphizations={} | Host MIR funcs={} | GPU MIR funcs={}",
            pairs.len(),
            pipeline.hir.funcs.len(),
            pipeline.hir.monomorph_stats.total_call_sites,
            pipeline.hir.monomorph_stats.unique_instantiations,
            pipeline.split.host.funcs.len(),
            pipeline.split.device.funcs.len(),
        );
    }

    let bytes = match emit_target_artifact_with_backend(&pipeline, target, &opts, &backend) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("codegen error: {e}");
            process::exit(1);
        }
    };

    if let Err(e) = fs::write(&out_file, &bytes) {
        eprintln!("error: failed to write `{out_file}`: {e}");
        process::exit(1);
    }
}
