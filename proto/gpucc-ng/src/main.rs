#![forbid(unsafe_code)]

use std::process::ExitCode;

use gpucc_ng::run_driver_argv_with_code;

fn main() -> ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    match run_driver_argv_with_code(&argv) {
        Ok(_) => ExitCode::SUCCESS,
        Err((code, e)) => {
            let prog = argv
                .first()
                .and_then(|s| s.rsplit('/').next())
                .unwrap_or("gpucc-ng");
            eprintln!("{prog}: error: {e}");
            ExitCode::from((code.clamp(1, 255)) as u8)
        }
    }
}
