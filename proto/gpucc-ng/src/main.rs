#![forbid(unsafe_code)]

use std::path::PathBuf;
use std::process::ExitCode;

use gpucc_driver::parse_cli_with_response_files;
use gpucc_ld::IcfMode;
use gpucc_ng::{NgBuildOptions, execute_build};
use gpucc_vk::device::VulkanInstance;

fn print_vk_probe() -> Result<(), String> {
    let inst = VulkanInstance::new()?;
    let probes = inst.probe_devices()?;
    println!(
        "gpucc-ng Vulkan 1.4 HAL Probe ({} physical device(s)):",
        probes.len()
    );
    for (idx, p) in probes.iter().enumerate() {
        println!(
            "  [#{idx}] {} | Vulkan {} | subgroupSize={} | bda={} | unifiedCached={} ({:.2} GiB)",
            p.device_name,
            p.api_version_string(),
            p.subgroup_size,
            p.supports_gpucc_bda_compute(),
            p.has_coherent_cached_unified_memory(),
            (p.max_unified_heap_bytes as f64) / (1024.0 * 1024.0 * 1024.0)
        );
    }
    Ok(())
}

fn main() -> ExitCode {
    let raw_args: Vec<String> = std::env::args().skip(1).collect();
    if raw_args.is_empty() || raw_args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "gpucc-ng — Unified Next-Gen Multi-Target C/C++/CUDA Zero-.o Compiler & Parallel Linker\n\
             Usage:\n\
               gpucc-ng [options] <inputs.c/.cu/.o/.a...> [-o <output>]\n\
               gpucc-ng --vk-probe\n\n\
             Options:\n\
               --target=<aarch64|x86_64|nvptx64>  Target architecture (default: host native)\n\
               -c                                 Compile to .o without linking\n\
               --freestanding                     Emit freestanding _start entry wrapper around main()\n\
               -arch <sm_XX> / -gencode ...       CUDA device SM target(s) for .cu device kernels\n\
               --ptxas <path>                     Assemble SASS cubins into .nv_fatbin via ptxas\n\
               --vk-accel                         Run zero-copy Vulkan UnifiedBuffer<LexEndo16> prescan\n\
               --gc-sections / --no-gc-sections   Enable/disable frontier-BFS dead section GC (default: on)\n\
               --icf=<none|safe|all>              Enable 128-bit Merkle Identical Code Folding (default: safe)\n\
               -MMD / -MD / -MF <d> / -MQ <t>     Emit GCC/Ninja-compatible .d dependency files\n\
               --stats                            Print compile + zero-copy SealedMemfd link timings"
        );
        return ExitCode::SUCCESS;
    }

    if raw_args.iter().any(|a| a == "--vk-probe") {
        return match print_vk_probe() {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("gpucc-ng: Vulkan probe error: {e}");
                ExitCode::FAILURE
            }
        };
    }

    let mut gc_sections = true;
    let mut icf = IcfMode::Safe;
    let mut use_vulkan_lex_prescan = false;
    let mut print_stats = false;
    let mut ptxas_bin: Option<PathBuf> = std::env::var_os("PTXAS").map(PathBuf::from);
    let mut entry_symbol = gpucc_ld::DEFAULT_ENTRY_SYMBOL.to_string();

    let mut driver_args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0usize;
    while i < raw_args.len() {
        let a = &raw_args[i];
        match a.as_str() {
            "--gc-sections" => gc_sections = true,
            "--no-gc-sections" => gc_sections = false,
            "--icf" | "--icf=all" => icf = IcfMode::All,
            "--icf=safe" => icf = IcfMode::Safe,
            "--icf=none" | "--no-icf" => icf = IcfMode::None,
            "--vk-accel" => use_vulkan_lex_prescan = true,
            "--stats" => print_stats = true,
            "--ptxas" if i + 1 < raw_args.len() => {
                ptxas_bin = Some(PathBuf::from(&raw_args[i + 1]));
                i += 1;
            }
            "-e" if i + 1 < raw_args.len() => {
                entry_symbol = raw_args[i + 1].clone();
                i += 1;
            }
            _ if a.starts_with("--ptxas=") => {
                ptxas_bin = Some(PathBuf::from(&a["--ptxas=".len()..]));
            }
            _ => driver_args.push(a.clone()),
        }
        i += 1;
    }

    let parsed = match parse_cli_with_response_files(&driver_args) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("gpucc-ng: CLI error: {e}");
            return ExitCode::FAILURE;
        }
    };

    let build_opts = NgBuildOptions {
        parsed,
        gc_sections,
        icf,
        merge_strings: true,
        entry_symbol,
        ptxas_bin,
        use_vulkan_lex_prescan,
        print_stats,
    };

    match execute_build(&build_opts) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("gpucc-ng: error: {e}");
            ExitCode::FAILURE
        }
    }
}
