//! `gpucc-as [-o out.o] [--target=aarch64|x86_64] input.s`

#![forbid(unsafe_code)]

use std::io::Read;
use std::process::ExitCode;

use gpucc_as::{Arch, assemble};

const USAGE: &str = "usage: gpucc-as [-o out.o] [--target=aarch64|x86_64] input.s
  -o FILE              output object (default: a.out)
  --target=ARCH        aarch64 or x86_64 (default: host architecture)
  -                    read the source from standard input
  --version, --help";

fn main() -> ExitCode {
    let mut output = String::from("a.out");
    let mut target: Option<String> = None;
    let mut input: Option<String> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = |name: &str| {
            args.next().ok_or_else(|| format!("gpucc-as: option `{name}` needs an argument"))
        };
        let r = match a.as_str() {
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            "--version" => {
                println!("gpucc-as {}", env!("CARGO_PKG_VERSION"));
                return ExitCode::SUCCESS;
            }
            "-o" => value("-o").map(|v| output = v),
            "--target" => value("--target").map(|v| target = Some(v)),
            // GNU as options that do not change what this assembler produces.
            "-I" => value("-I").map(|_| ()),
            "--64" | "--noexecstack" | "-g" | "-EL" | "-W" | "--fatal-warnings" | "-c" => Ok(()),
            s if s.starts_with("--target=") => {
                target = Some(s["--target=".len()..].to_string());
                Ok(())
            }
            s if s.starts_with("-o") && s.len() > 2 => {
                output = s[2..].to_string();
                Ok(())
            }
            s if ["-march=", "-mcpu=", "-mabi=", "-mtune=", "-I", "-D"].iter().any(|p| s.starts_with(p)) => {
                Ok(())
            }
            s if s.starts_with('-') && s != "-" => Err(format!("gpucc-as: unknown option `{s}`\n{USAGE}")),
            s => match &input {
                None => {
                    input = Some(s.to_string());
                    Ok(())
                }
                Some(_) => Err("gpucc-as: only one input file is supported".to_string()),
            },
        };
        if let Err(e) = r {
            eprintln!("{e}");
            return ExitCode::from(2);
        }
    }
    let Some(input) = input else {
        eprintln!("gpucc-as: no input file\n{USAGE}");
        return ExitCode::from(2);
    };
    let arch = match &target {
        Some(t) => Arch::parse(t),
        None => Arch::host(),
    };
    let Some(arch) = arch else {
        eprintln!(
            "gpucc-as: unsupported target `{}` (expected aarch64 or x86_64)",
            target.as_deref().unwrap_or("host")
        );
        return ExitCode::from(2);
    };
    let src = if input == "-" {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s).map(|_| s)
    } else {
        std::fs::read_to_string(&input)
    };
    let src = match src {
        Ok(s) => s,
        Err(e) => {
            eprintln!("gpucc-as: cannot read `{input}`: {e}");
            return ExitCode::FAILURE;
        }
    };
    match assemble(&src, arch) {
        Ok(obj) => match std::fs::write(&output, obj) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("gpucc-as: cannot write `{output}`: {e}");
                ExitCode::FAILURE
            }
        },
        Err(err) => {
            for d in &err.diagnostics {
                eprintln!("{input}:{}: Error: {}", d.line, d.message);
            }
            ExitCode::FAILURE
        }
    }
}
