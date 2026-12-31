#![forbid(unsafe_code)]

use std::process::ExitCode;

use gpucc_ng::run_driver_argv;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    match run_driver_argv(&argv) {
        Ok(_) => ExitCode::SUCCESS,
        Err(e) => {
            let prog = argv
                .first()
                .and_then(|s| s.rsplit('/').next())
                .unwrap_or("gpucc-ng");
            eprintln!("{prog}: error: {e}");
            ExitCode::FAILURE
        }
    }
}
