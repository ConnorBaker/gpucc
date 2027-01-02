//! Shared integration-test helpers: pure-sandbox-aware external tool discovery, live NVIDIA GB10
//! gating, and a dependency-free ELF64 reader so ELF assertions never need `readelf`.
//!
//! Every external step (`ptxas`, `nvlink`, `gcc`, `readelf`, `objdump`, a live GPU run) must be
//! reached through one of the `Option`-returning probes below. Inside a pure Nix `doCheck`
//! sandbox (`GPUCC_PURE_SANDBOX` set, no `/usr/bin`, no GPU device nodes) they all return `None`
//! and callers skip ONLY the external step, after their pure-Rust PTX / ELF assertions ran.
//!
//! Also included by `gpucc-ng`'s tests via `#[path]`.

#![allow(dead_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use gpucc_algebra::{ComputeBackend, ParallelCpuBackend};
use gpucc_codegen::{EmitOptions, emit_target_artifact_with_backend};
use gpucc_fe::compile_pipeline_for_target;
use gpucc_ir::TargetArch;

/// Compile one or more `.c`/`.cu` translation units directly to target artifact bytes.
pub fn compile_to_target<B: ComputeBackend>(
    sources: &[(&str, &str)],
    target: TargetArch,
    backend: &B,
) -> Result<Vec<u8>, String> {
    let pipeline = compile_pipeline_for_target(sources, target, backend)?.into_mir_pipeline();
    emit_target_artifact_with_backend(&pipeline, target, &EmitOptions::default(), backend)
}

/// Convenience entry point using the default multi-threaded `ParallelCpuBackend`.
pub fn compile_parallel(sources: &[(&str, &str)], target: TargetArch) -> Result<Vec<u8>, String> {
    let backend = ParallelCpuBackend::default();
    compile_to_target(sources, target, &backend)
}

pub const NIX_PTXAS: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/ptxas";
pub const NIX_NVLINK: &str =
    "/nix/store/2gg9bplwmbxjpd7fzy1bsrw9p29di8g1-cuda13.5-cuda_nvcc-13.5.37/bin/nvlink";
pub const NIX_CUDART_LIBDIR: &str =
    "/nix/store/apv40pd7j1dzs1m7yzfs2zhhkm35sd6l-cuda13.5-cuda_cudart-13.5.76/lib";

/// `true` inside a pure Nix `checkPhase` (`nix/gpucc-proto.nix` exports `GPUCC_PURE_SANDBOX=1`).
pub fn pure_sandbox() -> bool {
    std::env::var_os("GPUCC_PURE_SANDBOX").is_some()
}

/// Print a uniform skip note (visible with `--nocapture`).
pub fn skip_note(test: &str, what: &str) {
    eprintln!("[SKIP] {test}: {what}");
}

fn is_executable_file(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::metadata(p)
            .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        p.is_file()
    }
}

/// Locate `name` by scanning `PATH` (never spawns a process).
pub fn tool_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(name))
        .find(|cand| is_executable_file(cand))
}

/// Host tool (`gcc`, `readelf`, `objdump`, ...) from `PATH`; `None` in a pure sandbox.
pub fn host_tool(name: &str) -> Option<PathBuf> {
    if pure_sandbox() {
        return None;
    }
    tool_on_path(name)
}

/// Non-panicking replacement for the old `resolve_tool`: `PATH` first, then the pinned Nix store
/// fallback; always `None` in a pure sandbox.
pub fn try_resolve_tool(name: &str, fallback: &str) -> Option<PathBuf> {
    if pure_sandbox() {
        return None;
    }
    if let Some(p) = tool_on_path(name) {
        return Some(p);
    }
    let fb = PathBuf::from(fallback);
    is_executable_file(&fb).then_some(fb)
}

pub fn try_ptxas() -> Option<PathBuf> {
    try_resolve_tool("ptxas", NIX_PTXAS)
}

pub fn try_nvlink() -> Option<PathBuf> {
    try_resolve_tool("nvlink", NIX_NVLINK)
}

/// `gcc` able to link + run the `EM_AARCH64` objects we emit natively on this machine.
pub fn native_aarch64_gcc() -> Option<PathBuf> {
    if !cfg!(target_arch = "aarch64") {
        return None;
    }
    host_tool("gcc")
}

/// Everything needed to link against `libcudart.so` and execute on the live NVIDIA GB10.
pub struct LiveGb10 {
    pub gcc: PathBuf,
    pub ptxas: PathBuf,
    pub cudart_libdir: PathBuf,
}

/// `Some` only outside pure sandboxes, on an AArch64 host with `/dev/nvidia0`, `gcc` on `PATH`,
/// `ptxas`, and `libcudart.so` present.
pub fn live_gb10() -> Option<LiveGb10> {
    if pure_sandbox() || !cfg!(target_arch = "aarch64") {
        return None;
    }
    if !Path::new("/dev/nvidia0").exists() {
        return None;
    }
    let gcc = host_tool("gcc")?;
    let ptxas = try_ptxas()?;
    let cudart_libdir = PathBuf::from(NIX_CUDART_LIBDIR);
    if !cudart_libdir.join("libcudart.so").exists() {
        return None;
    }
    Some(LiveGb10 {
        gcc,
        ptxas,
        cudart_libdir,
    })
}

pub fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("gpucc-test-{}-{tag}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp test dir");
    dir
}

/// Assemble `ptx` with NVIDIA `ptxas` (`-c` when `rdc`), panicking with the PTX text on failure.
pub fn assemble_ptx_with(
    ptxas: &Path,
    dir: &Path,
    stem: &str,
    ptx: &str,
    sm_arch: &str,
    rdc: bool,
) -> Vec<u8> {
    let ptx_path = dir.join(format!("{stem}.ptx"));
    let cubin_path = dir.join(format!("{stem}.cubin"));
    fs::write(&ptx_path, ptx).expect("write ptx");

    let mut cmd = Command::new(ptxas);
    cmd.arg(format!("-arch={sm_arch}"));
    if rdc {
        cmd.arg("-c");
    }
    cmd.arg(&ptx_path).arg("-o").arg(&cubin_path);
    let out = cmd.output().expect("invoke ptxas");
    assert!(
        out.status.success(),
        "ptxas failed on `{stem}` (-arch={sm_arch}, rdc={rdc}):\nPTX:\n{ptx}\nstderr:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    fs::read(&cubin_path).expect("read cubin")
}

/// Result of running a linked test executable.
pub struct RunOutput {
    pub code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

/// `gcc <inputs...> -o <exe>` then execute; panics if the link fails.
pub fn gcc_link_and_run(gcc: &Path, inputs: &[&Path], extra_args: &[String], exe: &Path) -> RunOutput {
    let mut cmd = Command::new(gcc);
    for i in inputs {
        cmd.arg(i);
    }
    cmd.args(extra_args).arg("-o").arg(exe);
    let link = cmd.output().expect("invoke gcc");
    assert!(
        link.status.success(),
        "gcc link failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&link.stdout),
        String::from_utf8_lossy(&link.stderr)
    );
    let run = Command::new(exe).output().expect("execute linked binary");
    RunOutput {
        code: run.status.code(),
        stdout: String::from_utf8_lossy(&run.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&run.stderr).into_owned(),
    }
}

/// Link `objs` against `libcudart.so` and execute live on the GB10.
pub fn link_cudart_and_run(live: &LiveGb10, objs: &[&Path], exe: &Path) -> RunOutput {
    let libdir = live.cudart_libdir.display();
    let extra = vec![
        format!("-L{libdir}"),
        "-lcudart".to_string(),
        // Never put the host's entire driver directory ahead of the compiler's libc.
        // libcudart dlopens libcuda using its own search path, not this RUNPATH.
        format!("-Wl,-rpath,{libdir}"),
    ];
    gcc_link_and_run(&live.gcc, objs, &extra, exe)
}

// ---------------------------------------------------------------------------------------------
// Dependency-free ELF64 little-endian reader (sections, symbols, relocations).
// ---------------------------------------------------------------------------------------------

pub const ET_REL: u16 = 1;
pub const EM_X86_64: u16 = 62;
pub const EM_AARCH64: u16 = 183;
pub const SHT_SYMTAB: u32 = 2;
pub const SHT_RELA: u32 = 4;
pub const SHT_INIT_ARRAY: u32 = 14;
pub const STB_LOCAL: u8 = 0;
pub const STB_GLOBAL: u8 = 1;
pub const SHN_UNDEF: u16 = 0;
pub const R_X86_64_64: u32 = 1;
pub const R_X86_64_PC32: u32 = 2;
pub const R_X86_64_PLT32: u32 = 4;
pub const R_AARCH64_ABS64: u32 = 257;
pub const R_AARCH64_CALL26: u32 = 283;

#[derive(Debug, Clone)]
pub struct ElfSection {
    pub name: String,
    pub sh_type: u32,
    pub flags: u64,
    pub offset: usize,
    pub size: usize,
    pub link: u32,
    pub info: u32,
}

#[derive(Debug, Clone)]
pub struct ElfSymbol {
    pub name: String,
    pub bind: u8,
    pub sym_type: u8,
    pub shndx: u16,
    pub value: u64,
    pub size: u64,
}

#[derive(Debug, Clone)]
pub struct ElfReloc {
    /// Name of the `SHT_RELA` section holding this entry (e.g. `.rela.init_array`).
    pub section: String,
    pub offset: u64,
    pub r_type: u32,
    pub symbol: String,
    pub addend: i64,
}

#[derive(Debug, Clone)]
pub struct ElfInfo {
    pub e_type: u16,
    pub e_machine: u16,
    pub sections: Vec<ElfSection>,
    pub symbols: Vec<ElfSymbol>,
    pub relocs: Vec<ElfReloc>,
}

fn rd_u16(b: &[u8], o: usize) -> u16 {
    u16::from_le_bytes([b[o], b[o + 1]])
}
fn rd_u32(b: &[u8], o: usize) -> u32 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap())
}
fn rd_u64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}
fn c_str(b: &[u8], o: usize) -> String {
    let end = b[o..].iter().position(|&c| c == 0).map_or(b.len(), |n| o + n);
    String::from_utf8_lossy(&b[o..end]).into_owned()
}

/// Parse an ELF64 little-endian image; panics (test helper) on malformed input.
pub fn parse_elf64(b: &[u8]) -> ElfInfo {
    assert!(b.len() >= 64 && &b[0..4] == b"\x7fELF", "not an ELF image");
    assert_eq!(b[4], 2, "expected ELFCLASS64");
    assert_eq!(b[5], 1, "expected ELFDATA2LSB");
    let e_type = rd_u16(b, 16);
    let e_machine = rd_u16(b, 18);
    let shoff = rd_u64(b, 40) as usize;
    let shentsize = rd_u16(b, 58) as usize;
    let shnum = rd_u16(b, 60) as usize;
    let shstrndx = rd_u16(b, 62) as usize;

    struct RawSh {
        name_off: u32,
        sh_type: u32,
        flags: u64,
        offset: usize,
        size: usize,
        link: u32,
        info: u32,
        entsize: usize,
    }
    let raw: Vec<RawSh> = (0..shnum)
        .map(|i| {
            let o = shoff + i * shentsize;
            RawSh {
                name_off: rd_u32(b, o),
                sh_type: rd_u32(b, o + 4),
                flags: rd_u64(b, o + 8),
                offset: rd_u64(b, o + 24) as usize,
                size: rd_u64(b, o + 32) as usize,
                link: rd_u32(b, o + 40),
                info: rd_u32(b, o + 44),
                entsize: rd_u64(b, o + 56) as usize,
            }
        })
        .collect();
    let shstr_off = raw.get(shstrndx).map_or(0, |s| s.offset);
    let sections: Vec<ElfSection> = raw
        .iter()
        .map(|s| ElfSection {
            name: c_str(b, shstr_off + s.name_off as usize),
            sh_type: s.sh_type,
            flags: s.flags,
            offset: s.offset,
            size: s.size,
            link: s.link,
            info: s.info,
        })
        .collect();

    let mut symbols = Vec::new();
    let mut symtab_idx = None;
    for (i, s) in raw.iter().enumerate() {
        if s.sh_type != SHT_SYMTAB {
            continue;
        }
        symtab_idx = Some(i);
        let str_off = raw[s.link as usize].offset;
        let ent = if s.entsize == 0 { 24 } else { s.entsize };
        for k in 0..s.size / ent {
            let o = s.offset + k * ent;
            let info = b[o + 4];
            let shndx = rd_u16(b, o + 6);
            let mut name = c_str(b, str_off + rd_u32(b, o) as usize);
            // `STT_SECTION` symbols are unnamed: report the section's name instead.
            if name.is_empty() && info & 0xf == 3 && (shndx as usize) < sections.len() {
                name = sections[shndx as usize].name.clone();
            }
            symbols.push(ElfSymbol {
                name,
                bind: info >> 4,
                sym_type: info & 0xf,
                shndx,
                value: rd_u64(b, o + 8),
                size: rd_u64(b, o + 16),
            });
        }
    }

    let mut relocs = Vec::new();
    for (i, s) in raw.iter().enumerate() {
        if s.sh_type != SHT_RELA || Some(s.link as usize) != symtab_idx {
            continue;
        }
        let ent = if s.entsize == 0 { 24 } else { s.entsize };
        for k in 0..s.size / ent {
            let o = s.offset + k * ent;
            let info = rd_u64(b, o + 8);
            let sym_idx = (info >> 32) as usize;
            relocs.push(ElfReloc {
                section: sections[i].name.clone(),
                offset: rd_u64(b, o),
                r_type: info as u32,
                symbol: symbols.get(sym_idx).map(|s| s.name.clone()).unwrap_or_default(),
                addend: rd_u64(b, o + 16) as i64,
            });
        }
    }

    ElfInfo {
        e_type,
        e_machine,
        sections,
        symbols,
        relocs,
    }
}

impl ElfInfo {
    pub fn section(&self, name: &str) -> Option<&ElfSection> {
        self.sections.iter().find(|s| s.name == name)
    }
    pub fn has_section(&self, name: &str) -> bool {
        self.section(name).is_some()
    }
    pub fn symbol(&self, name: &str) -> Option<&ElfSymbol> {
        self.symbols.iter().find(|s| s.name == name)
    }
    pub fn has_symbol(&self, name: &str) -> bool {
        self.symbol(name).is_some()
    }
    /// A symbol defined in this object (`st_shndx != SHN_UNDEF`).
    pub fn defined_symbol(&self, name: &str) -> Option<&ElfSymbol> {
        self.symbols.iter().find(|s| s.name == name && s.shndx != SHN_UNDEF)
    }
    pub fn has_reloc_type(&self, r_type: u32) -> bool {
        self.relocs.iter().any(|r| r.r_type == r_type)
    }
    pub fn has_reloc_in(&self, rela_section: &str, r_type: u32) -> bool {
        self.relocs
            .iter()
            .any(|r| r.section == rela_section && r.r_type == r_type)
    }
    pub fn has_reloc_against(&self, symbol: &str) -> bool {
        self.relocs.iter().any(|r| r.symbol == symbol)
    }
}
