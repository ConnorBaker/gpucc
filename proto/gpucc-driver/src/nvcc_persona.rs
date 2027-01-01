//! Driver personas and the `nvcc` persona CMake identifies as `CMAKE_CUDA_COMPILER_ID="NVIDIA"`.
//!
//! 1. [`DriverPersona`] is chosen from the `argv[0]` basename (`nvcc`, `aarch64-linux-gnu-g++`,
//!    `clang++-23`) and can be overridden with `--driver-mode=`.
//! 2. [`format_nvcc_version_banner`] renders `nvcc --version` / `nvcc -V`. CMake reads it with
//!    two regexes: the vendor check `nvcc: NVIDIA \(R\) Cuda compiler driver`
//!    (`CMakeDetermineCUDACompiler.cmake`) and the version check `V([0-9]+\.[0-9]+\.[0-9]+)`
//!    (`Internal/CMakeCUDAFindToolkit.cmake`).
//! 3. [`format_nvcc_verbose_preamble`] and [`format_nvcc_verbose_trace`] render the `#$ ` lines of
//!    `nvcc -v`. CMake reads these in `Internal/CMakeCUDAFindToolkit.cmake` (`#$ TOP=`,
//!    `#$ NVVMIR_LIBRARY_DIR=`) and `Internal/CMakeNVCCParseImplicitInfo.cmake` (`#$ PATH=`,
//!    `#$ LIBRARIES=`, `#$ INCLUDES=`, `#$ SYSTEM_INCLUDES=`, `-arch compute_NN`, and the host
//!    link line). A toolkit split across several prefixes, as in Nixpkgs, is described by listing
//!    each directory in [`NvccToolkitLayout`].
//!
//! Besides this text, CMake's compiler identification also needs the preprocessor to define
//! [`NvccVersion::predefined_macros`]; the version CMake reports comes from those macros.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::standards::{LanguageFamily, LanguageStandard};

// ============================================================
// Driver persona
// ============================================================

/// Which compiler driver this process is standing in for.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DriverPersona {
    /// `gcc`, `cc`: C driver.
    Gcc,
    /// `g++`, `c++`: C++ driver, which also compiles `.c` files as C++.
    Gxx,
    /// `clang`.
    Clang,
    /// `clang++`.
    Clangxx,
    /// `nvcc`: NVIDIA CUDA compiler driver.
    Nvcc,
    /// The native `gpucc-ng` command line. Used when the name matches nothing else.
    GpuccNg,
}

impl DriverPersona {
    pub const ALL: [Self; 6] = [
        Self::Gcc,
        Self::Gxx,
        Self::Clang,
        Self::Clangxx,
        Self::Nvcc,
        Self::GpuccNg,
    ];

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Gcc => "gcc",
            Self::Gxx => "g++",
            Self::Clang => "clang",
            Self::Clangxx => "clang++",
            Self::Nvcc => "nvcc",
            Self::GpuccNg => "gpucc-ng",
        }
    }

    /// Choose a persona from `argv[0]`.
    ///
    /// Only the basename is used. A Nixpkgs wrapper name (`.nvcc-wrapped`) and a trailing version
    /// (`gcc-15`, `clang++-23`, `g++-13.3.0`) are removed first, and a target prefix is allowed
    /// (`x86_64-unknown-linux-gnu-g++`, `aarch64-linux-gnu-nvcc`). An unrecognised name gives
    /// [`DriverPersona::GpuccNg`].
    pub fn from_argv0(argv0: &str) -> Self {
        let base = argv0.rsplit('/').next().unwrap_or(argv0);
        let base = base
            .strip_prefix('.')
            .and_then(|b| b.strip_suffix("-wrapped"))
            .unwrap_or(base);
        let stem = strip_version_suffix(base);

        let is_tool = |tool: &str| {
            stem == tool
                || stem
                    .strip_suffix(tool)
                    .is_some_and(|prefix| prefix.ends_with('-'))
        };
        if is_tool("gpucc-ng++") || is_tool("gpucc++") {
            Self::Gxx
        } else if is_tool("gpucc-ng") || is_tool("gpucc") {
            Self::GpuccNg
        } else if is_tool("nvcc") {
            Self::Nvcc
        } else if is_tool("clang++") {
            Self::Clangxx
        } else if is_tool("clang") {
            Self::Clang
        } else if is_tool("g++") || is_tool("c++") {
            Self::Gxx
        } else if is_tool("gcc") || is_tool("cc") {
            Self::Gcc
        } else {
            Self::GpuccNg
        }
    }

    /// Parse the value of `--driver-mode=`: `gcc`, `g++`, `gpucc-ng++`, `nvcc`, `clang`, `clang++`, `gpucc-ng`.
    pub fn from_driver_mode(value: &str) -> Option<Self> {
        match value {
            "gpucc-ng++" | "gpucc++" | "c++" => Some(Self::Gxx),
            "cc" => Some(Self::Gcc),
            _ => Self::ALL
                .into_iter()
                .find(|persona| persona.canonical_name() == value),
        }
    }

    /// Choose a persona from `argv[0]`, then let the last valid `--driver-mode=<mode>` in `args`
    /// override it. `args` excludes `argv[0]`.
    pub fn detect(argv0: &str, args: &[String]) -> Self {
        args.iter()
            .filter_map(|arg| arg.strip_prefix("--driver-mode="))
            .filter_map(Self::from_driver_mode)
            .next_back()
            .unwrap_or_else(|| Self::from_argv0(argv0))
    }

    pub const fn is_nvcc(self) -> bool {
        matches!(self, Self::Nvcc)
    }

    /// True for `g++` and `clang++`, which compile C sources as C++.
    pub const fn is_cxx_driver(self) -> bool {
        matches!(self, Self::Gxx | Self::Clangxx)
    }

    /// The `CMAKE_<LANG>_COMPILER_ID` CMake assigns to the real driver, if it has one.
    pub const fn cmake_compiler_id(self) -> Option<&'static str> {
        match self {
            Self::Gcc | Self::Gxx => Some("GNU"),
            Self::Clang | Self::Clangxx => Some("Clang"),
            Self::Nvcc => Some("NVIDIA"),
            Self::GpuccNg => None,
        }
    }

    /// The default dialect this driver uses for a source extension or `-x <language>` name.
    ///
    /// Same as [`LanguageStandard::default_for_extension`], except that a C++ driver compiles C
    /// sources and headers as C++ (`g++ foo.c` is a `gnu++17` compile).
    pub fn default_standard_for(self, ext_or_x_lang: &str) -> Option<LanguageStandard> {
        let default = LanguageStandard::default_for_extension(ext_or_x_lang)?;
        if self.is_cxx_driver() && default.family() == LanguageFamily::C {
            Some(LanguageStandard::GnuCxx17)
        } else {
            Some(default)
        }
    }
}

impl fmt::Display for DriverPersona {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.canonical_name())
    }
}

/// Remove a trailing `-<version>` such as `-15` or `-13.3.0`.
fn strip_version_suffix(name: &str) -> &str {
    let Some((head, tail)) = name.rsplit_once('-') else {
        return name;
    };
    let is_version = tail.starts_with(|c: char| c.is_ascii_digit())
        && tail.chars().all(|c| c.is_ascii_digit() || c == '.');
    if is_version && !head.is_empty() {
        head
    } else {
        name
    }
}

// ============================================================
// nvcc compilation phase and device targets
// ============================================================

/// What an `nvcc` invocation produces, beyond the usual compile or link.
///
/// `-dc` and `-dw` are not listed: nvcc documents them as exactly `-rdc=true -c` and
/// `-rdc=false -c`, and the parser records them that way.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub enum NvccPhase {
    /// Host object or executable with embedded device code.
    #[default]
    Default,
    /// `-dlink` / `--device-link`: link relocatable device code into a host object.
    DeviceLink,
    /// `-fatbin` / `--fatbin`: device-only `.fatbin`; host code is discarded.
    Fatbin,
    /// `-ptx` / `--ptx`: device-only `.ptx`.
    Ptx,
    /// `-cubin` / `--cubin`: device-only `.cubin`.
    Cubin,
}

impl NvccPhase {
    /// A stable one-byte identifier, folded into ABI digests.
    pub const fn abi_code(self) -> u8 {
        match self {
            Self::Default => 0,
            Self::DeviceLink => 1,
            Self::Fatbin => 2,
            Self::Ptx => 3,
            Self::Cubin => 4,
        }
    }
}

/// The `sm_NNa` targets, which enable architecture-specific features that are not forward
/// compatible: Hopper `sm_90a` and Blackwell `sm_100a`, `sm_103a`, `sm_120a`, `sm_121a`.
pub const ARCH_ACCELERATED_SM_TARGETS: [u32; 5] = [90, 100, 103, 120, 121];

/// GPU generation of a known arch-accelerated `sm_NNa` target.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub enum AcceleratedGeneration {
    Hopper,
    Blackwell,
}

/// The generation of `sm_<sm_number>a`, or `None` when that is not a known arch-accelerated
/// target.
pub const fn accelerated_generation(sm_number: u32) -> Option<AcceleratedGeneration> {
    match sm_number {
        90 => Some(AcceleratedGeneration::Hopper),
        100 | 103 | 120 | 121 => Some(AcceleratedGeneration::Blackwell),
        _ => None,
    }
}

// ============================================================
// `nvcc --version` / `-V`
// ============================================================

/// A CUDA compiler version such as `13.5.37`.
#[derive(Debug, Copy, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NvccVersion {
    pub major: u32,
    pub minor: u32,
    pub build: u32,
}

/// The version the `nvcc` persona reports.
pub const NVCC_PERSONA_VERSION: NvccVersion = NvccVersion {
    major: 13,
    minor: 5,
    build: 37,
};

/// Last year of the copyright line in the banner.
pub const NVCC_PERSONA_COPYRIGHT_YEAR: u32 = 2026;

/// Build timestamp in the banner. A fixed value keeps the output reproducible; it is the Unix
/// epoch plus one second, the timestamp Nix gives every store path.
pub const NVCC_PERSONA_BUILT_ON: &str = "Thu_Jan__1_00:00:01_UTC_1970";

/// Compiler changelist in the banner's `Build` line.
pub const NVCC_PERSONA_CHANGELIST: &str = "0_0";

/// GPU architecture used when no `-arch` or `-gencode` is given. CUDA 13 removed the targets
/// below Turing, which leaves `sm_75` as the lowest and the default.
pub const NVCC_PERSONA_DEFAULT_SM: u32 = 75;

impl NvccVersion {
    /// `13.5`.
    pub fn release(&self) -> String {
        format!("{}.{}", self.major, self.minor)
    }

    /// `13.5.37`.
    pub fn full(&self) -> String {
        format!("{}.{}.{}", self.major, self.minor, self.build)
    }

    /// The macros `nvcc` predefines for every translation unit. CMake's `CMakeCUDACompilerId.cu`
    /// tests `__NVCC__` to identify the compiler as `NVIDIA` and reads the version from the
    /// three `__CUDACC_VER_*__` macros.
    pub fn predefined_macros(&self) -> Vec<(&'static str, String)> {
        vec![
            ("__CUDACC__", "1".to_string()),
            ("__NVCC__", "1".to_string()),
            ("__CUDACC_VER_MAJOR__", self.major.to_string()),
            ("__CUDACC_VER_MINOR__", self.minor.to_string()),
            ("__CUDACC_VER_BUILD__", self.build.to_string()),
        ]
    }
}

impl fmt::Display for NvccVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}.{}", self.major, self.minor, self.build)
    }
}

/// The `nvcc --version` / `nvcc -V` banner for the persona's own version:
///
/// ```text
/// nvcc: NVIDIA (R) Cuda compiler driver
/// Copyright (c) 2005-2026 NVIDIA Corporation
/// Built on Thu_Jan__1_00:00:01_UTC_1970
/// Cuda compilation tools, release 13.5, V13.5.37
/// Build cuda_13.5.r13.5/compiler.0_0
/// ```
pub fn format_nvcc_version_banner() -> String {
    format_nvcc_version_banner_for(&NVCC_PERSONA_VERSION, NVCC_PERSONA_BUILT_ON)
}

/// The banner for a given version and `Built on` timestamp. The timestamp has the form
/// `Thu_Mar_28_02:18:24_PDT_2024`.
pub fn format_nvcc_version_banner_for(version: &NvccVersion, built_on: &str) -> String {
    let release = version.release();
    format!(
        "nvcc: NVIDIA (R) Cuda compiler driver\n\
         Copyright (c) 2005-{NVCC_PERSONA_COPYRIGHT_YEAR} NVIDIA Corporation\n\
         Built on {built_on}\n\
         Cuda compilation tools, release {release}, V{version}\n\
         Build cuda_{release}.r{release}/compiler.{NVCC_PERSONA_CHANGELIST}\n"
    )
}

// ============================================================
// `nvcc -v`
// ============================================================

/// Where the pieces of a CUDA toolkit live, as `nvcc -v` reports them.
///
/// A classic install keeps everything under one prefix ([`NvccToolkitLayout::monolithic`]).
/// Nixpkgs splits the toolkit across store paths, so every directory is listed here on its own
/// rather than derived from a root.
///
/// The paths are printed inside double quotes exactly as given. A path containing `"` or a
/// newline cannot be represented in this format; real `nvcc` has the same limit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvccToolkitLayout {
    /// Directory holding `nvcc` (`_HERE_` and `_THERE_`), and `crt/link.stub`.
    pub bin_dir: PathBuf,
    /// Toolkit root (`TOP`). CMake takes `CMAKE_CUDA_COMPILER_TOOLKIT_ROOT` from it.
    pub top: PathBuf,
    /// Target subdirectory (`_TARGET_DIR_`), such as `targets/x86_64-linux`.
    pub target_dir: String,
    /// Directory holding `cicc` (`CICC_PATH`).
    pub cicc_dir: PathBuf,
    /// Device library directory (`NVVMIR_LIBRARY_DIR`). CMake takes
    /// `CMAKE_CUDA_COMPILER_LIBRARY_ROOT` from it only when it ends in `nvvm/libdevice`.
    pub nvvmir_library_dir: PathBuf,
    /// `LD_LIBRARY_PATH` entries.
    pub ld_library_path: Vec<PathBuf>,
    /// `PATH` entries. CMake searches them for a host link launcher that is not an absolute path.
    pub path: Vec<PathBuf>,
    /// Toolkit header directories, printed as `"-I<dir>"` in `INCLUDES`.
    pub include_dirs: Vec<PathBuf>,
    /// Toolkit header directories printed as `-isystem "<dir>"` in `SYSTEM_INCLUDES`.
    pub system_include_dirs: Vec<PathBuf>,
    /// Toolkit library directories, printed as `"-L<dir>"` in `LIBRARIES`.
    pub library_dirs: Vec<PathBuf>,
    /// Host C compiler used for preprocessing and compiling (`gcc`, or an absolute path).
    pub host_compiler: String,
    /// Host C++ driver used for the final link (`g++`, or an absolute path). CMake takes
    /// `CMAKE_CUDA_HOST_LINK_LAUNCHER` from the first word of the link line.
    pub host_link_launcher: String,
}

impl NvccToolkitLayout {
    /// The layout of a single-prefix install such as `/usr/local/cuda`, using the same `bin/..`
    /// spelling real `nvcc` prints. `target_dir` is `targets/x86_64-linux`,
    /// `targets/sbsa-linux` and so on.
    pub fn monolithic(root: &Path, target_dir: &str) -> Self {
        let bin_dir = root.join("bin");
        let top = bin_dir.join("..");
        let target = top.join(target_dir);
        Self {
            cicc_dir: top.join("nvvm/bin"),
            nvvmir_library_dir: top.join("nvvm/libdevice"),
            ld_library_path: vec![top.join("lib")],
            path: vec![top.join("nvvm/bin"), bin_dir.clone()],
            include_dirs: vec![target.join("include")],
            system_include_dirs: Vec::new(),
            library_dirs: vec![target.join("lib/stubs"), target.join("lib")],
            host_compiler: "gcc".to_string(),
            host_link_launcher: "g++".to_string(),
            target_dir: target_dir.to_string(),
            bin_dir,
            top,
        }
    }

    /// The value of the `INCLUDES` variable: `"-I<dir>"` per directory.
    pub fn includes_value(&self) -> String {
        join_quoted("-I", &self.include_dirs)
    }

    /// The value of the `SYSTEM_INCLUDES` variable: `-isystem "<dir>"` per directory.
    pub fn system_includes_value(&self) -> String {
        self.system_include_dirs
            .iter()
            .map(|dir| format!("-isystem \"{}\"", dir.display()))
            .collect::<Vec<_>>()
            .join(" ")
    }

    /// The value of the `LIBRARIES` variable: `"-L<dir>"` per directory. CMake finds the host
    /// link line by searching for this exact text, so [`format_nvcc_verbose_trace`] repeats it
    /// there unchanged.
    pub fn libraries_value(&self) -> String {
        join_quoted("-L", &self.library_dirs)
    }

    /// `X86_64` or `AARCH64`, the `-cpu-arch` nvcc passes to `nvlink` for this target directory.
    fn nvlink_cpu_arch(&self) -> &'static str {
        if self.target_dir.contains("x86_64") {
            "X86_64"
        } else {
            "AARCH64"
        }
    }
}

fn join_quoted(prefix: &str, dirs: &[PathBuf]) -> String {
    dirs.iter()
        .map(|dir| format!("\"{prefix}{}\"", dir.display()))
        .collect::<Vec<_>>()
        .join(" ")
}

fn join_colon(dirs: &[PathBuf]) -> String {
    dirs.iter()
        .map(|dir| dir.display().to_string())
        .collect::<Vec<_>>()
        .join(":")
}

/// The variable lines `nvcc -v` prints before it runs anything:
///
/// ```text
/// #$ _NVVM_BRANCH_=nvvm
/// #$ _SPACE_=
/// #$ _CUDART_=cudart
/// #$ _HERE_=/usr/local/cuda/bin
/// #$ _THERE_=/usr/local/cuda/bin
/// #$ _TARGET_SIZE_=
/// #$ _TARGET_DIR_=
/// #$ _TARGET_DIR_=targets/x86_64-linux
/// #$ TOP=/usr/local/cuda/bin/..
/// #$ CICC_PATH=/usr/local/cuda/bin/../nvvm/bin
/// #$ NVVMIR_LIBRARY_DIR=/usr/local/cuda/bin/../nvvm/libdevice
/// #$ LD_LIBRARY_PATH=/usr/local/cuda/bin/../lib
/// #$ PATH=/usr/local/cuda/bin/../nvvm/bin:/usr/local/cuda/bin
/// #$ INCLUDES="-I/usr/local/cuda/bin/../targets/x86_64-linux/include"
/// #$ SYSTEM_INCLUDES=
/// #$ LIBRARIES=  "-L/usr/local/cuda/bin/../targets/x86_64-linux/lib/stubs" "-L/usr/local/cuda/bin/../targets/x86_64-linux/lib"
/// #$ CUDAFE_FLAGS=
/// #$ PTXAS_FLAGS=
/// ```
///
/// As in real `nvcc` output, the `_SPACE_` line ends with one space and the `INCLUDES` line with
/// two; they are not shown above.
///
/// This is all `nvcc -v __cmake_determine_cuda` needs to print for CMake to find the toolkit.
pub fn format_nvcc_verbose_preamble(layout: &NvccToolkitLayout) -> String {
    let bin = layout.bin_dir.display();
    let lines = [
        "_NVVM_BRANCH_=nvvm".to_string(),
        "_SPACE_= ".to_string(),
        "_CUDART_=cudart".to_string(),
        format!("_HERE_={bin}"),
        format!("_THERE_={bin}"),
        "_TARGET_SIZE_=".to_string(),
        "_TARGET_DIR_=".to_string(),
        format!("_TARGET_DIR_={}", layout.target_dir),
        format!("TOP={}", layout.top.display()),
        format!("CICC_PATH={}", layout.cicc_dir.display()),
        format!("NVVMIR_LIBRARY_DIR={}", layout.nvvmir_library_dir.display()),
        format!("LD_LIBRARY_PATH={}", join_colon(&layout.ld_library_path)),
        format!("PATH={}", join_colon(&layout.path)),
        format!("INCLUDES={}  ", layout.includes_value()),
        format!("SYSTEM_INCLUDES={}", layout.system_includes_value()),
        format!("LIBRARIES=  {}", layout.libraries_value()),
        "CUDAFE_FLAGS=".to_string(),
        "PTXAS_FLAGS=".to_string(),
    ];
    let mut out = String::new();
    for line in lines {
        out.push_str("#$ ");
        out.push_str(&line);
        out.push('\n');
    }
    out
}

/// One `nvcc -v` compile-and-link of a single CUDA source, as CMake's compiler identification
/// runs it: `nvcc --keep --keep-dir tmp -v CMakeCUDACompilerId.cu`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NvccVerboseJob {
    /// The CUDA source file, as written on the command line.
    pub source: String,
    /// Directory for intermediate files (`--keep-dir`), or `None` to use bare file names.
    pub keep_dir: Option<String>,
    /// The linked output (`-o`). nvcc's default is `a.out`.
    pub output: String,
    /// The `sm_NN` target, printed as `-arch compute_NN` on the `cicc` line. CMake takes
    /// `CMAKE_CUDA_ARCHITECTURES_DEFAULT` from it.
    pub sm_number: u32,
    /// Version placed in the `__CUDACC_VER_*__` definitions.
    pub version: NvccVersion,
}

impl NvccVerboseJob {
    /// The job CMake runs to identify the compiler.
    pub fn cmake_compiler_id() -> Self {
        Self {
            source: "CMakeCUDACompilerId.cu".to_string(),
            keep_dir: Some("tmp".to_string()),
            output: "a.out".to_string(),
            sm_number: NVCC_PERSONA_DEFAULT_SM,
            version: NVCC_PERSONA_VERSION,
        }
    }
}

/// The complete `nvcc -v` output for compiling and linking one CUDA source: the
/// [preamble](format_nvcc_verbose_preamble), then one `#$ <command>` line per tool.
///
/// The properties CMake depends on hold exactly:
///
/// - the `cicc` line carries `-arch compute_<sm>`;
/// - the device link is a line starting with `nvlink`, which CMake skips;
/// - the last line is the host link. It starts with
///   [`host_link_launcher`](NvccToolkitLayout::host_link_launcher), contains the `LIBRARIES`
///   value unchanged, and links `-lcudadevrt -lcudart_static`, from which CMake infers a static
///   default CUDA runtime.
///
/// The other tool lines keep the order and shape of real `nvcc` output but leave out arguments
/// that depend on the host compiler, such as `--gnu_version`.
pub fn format_nvcc_verbose_trace(layout: &NvccToolkitLayout, job: &NvccVerboseJob) -> String {
    let cc = &layout.host_compiler;
    let cxx = &layout.host_link_launcher;
    let includes = layout.includes_value();
    let system_includes = layout.system_includes_value();
    let libraries = layout.libraries_value();
    let sm = job.sm_number;
    let arch_list = format!("-D__CUDA_ARCH_LIST__={sm}0");
    let version_defines = format!(
        "-D__CUDACC_VER_MAJOR__={major} -D__CUDACC_VER_MINOR__={minor} \
         -D__CUDACC_VER_BUILD__={build} -D__CUDA_API_VER_MAJOR__={major} \
         -D__CUDA_API_VER_MINOR__={minor} -D__NVCC_DIAG_PRAGMA_SUPPORT__=1",
        major = job.version.major,
        minor = job.version.minor,
        build = job.version.build,
    );

    let source = &job.source;
    let file_name = source.rsplit('/').next().unwrap_or(source);
    let stem = file_name
        .rsplit_once('.')
        .map_or(file_name, |(stem, _ext)| stem);
    let tmp = |name: &str| match &job.keep_dir {
        Some(dir) => format!("{dir}/{name}"),
        None => name.to_string(),
    };
    let preprocessed = tmp(&format!("{stem}.cpp1.ii"));
    let host_source = tmp(&format!("{stem}.cudafe1.cpp"));
    let stub = format!("{stem}.cudafe1.stub.c");
    let module_id = tmp(&format!("{stem}.module_id"));
    let ptx = tmp(&format!("{stem}.ptx"));
    let cubin = tmp(&format!("{stem}.sm_{sm}.cubin"));
    let fatbin = tmp(&format!("{stem}.fatbin"));
    let fatbin_c = tmp(&format!("{stem}.fatbin.c"));
    let object = tmp(&format!("{stem}.o"));
    let dlink_reg = tmp("a_dlink.reg.c");
    let dlink_cubin = tmp(&format!("a_dlink.sm_{sm}.cubin"));
    let dlink_fatbin = tmp("a_dlink.fatbin");
    let dlink_fatbin_c = tmp("a_dlink.fatbin.c");
    let dlink_object = tmp("a_dlink.o");
    let link_stub = layout.bin_dir.join("crt/link.stub");

    let commands = [
        format!(
            "{cc} {arch_list} -D__NV_LEGACY_LAUNCH -E -x c++ -D__CUDACC__ -D__NVCC__ {includes} \
             {system_includes} {version_defines} -include \"cuda_runtime.h\" -m64 \"{source}\" \
             -o \"{preprocessed}\""
        ),
        format!(
            "cudafe++ --c++17 --display_error_number --orig_src_file_name \"{source}\" \
             --allow_managed --m64 --parse_templates --gen_c_file_name \"{host_source}\" \
             --stub_file_name \"{stub}\" --gen_module_id_file --module_id_file_name \
             \"{module_id}\" \"{preprocessed}\""
        ),
        format!(
            "cicc --c++17 --display_error_number --orig_src_file_name \"{source}\" \
             --allow_managed -arch compute_{sm} -m64 --no-version-ident -ftz=0 -prec_div=1 \
             -prec_sqrt=1 -fmad=1 --include_file_name \"{stem}.fatbin.c\" -tused \
             --module_id_file_name \"{module_id}\" --gen_c_file_name \"{host_source}\" \
             --stub_file_name \"{stub}\" \"{preprocessed}\" -o \"{ptx}\""
        ),
        format!("ptxas -arch=sm_{sm} -m64 \"{ptx}\" -o \"{cubin}\""),
        format!(
            "fatbinary --create=\"{fatbin}\" -64 \"--image3=kind=elf,sm={sm},file={cubin}\" \
             \"--image3=kind=ptx,sm={sm},file={ptx}\" --embedded-fatbin=\"{fatbin_c}\""
        ),
        format!(
            "{cc} {arch_list} -D__NV_LEGACY_LAUNCH -c -x c++ -DCUDA_DOUBLE_MATH_FUNCTIONS \
             -Wno-psabi {includes} {system_includes} -fpreprocessed -m64 \"{host_source}\" \
             -o \"{object}\""
        ),
        format!(
            "nvlink -m64 --arch=sm_{sm} --register-link-binaries=\"{dlink_reg}\" {libraries} \
             -cpu-arch={cpu_arch} \"{object}\" -lcudadevrt -o \"{dlink_cubin}\" \
             --host-ccbin \"{cc}\"",
            cpu_arch = layout.nvlink_cpu_arch(),
        ),
        format!(
            "fatbinary --create=\"{dlink_fatbin}\" -64 -link \
             \"--image3=kind=elf,sm={sm},file={dlink_cubin}\" \
             --embedded-fatbin=\"{dlink_fatbin_c}\""
        ),
        format!(
            "{cc} {arch_list} -D__NV_LEGACY_LAUNCH -c -x c++ \
             -DFATBINFILE=\"\\\"{dlink_fatbin_c}\\\"\" \
             -DREGISTERLINKBINARYFILE=\"\\\"{dlink_reg}\\\"\" -I. -D__NV_EXTRA_INITIALIZATION= \
             -D__NV_EXTRA_FINALIZATION= -D__CUDA_INCLUDE_COMPILER_INTERNAL_HEADERS__ -Wno-psabi \
             {includes} {system_includes} {version_defines} -m64 \"{link_stub}\" \
             -o \"{dlink_object}\"",
            link_stub = link_stub.display(),
        ),
        format!(
            "{cxx} {arch_list} -D__NV_LEGACY_LAUNCH -m64 -Wl,--start-group \"{dlink_object}\" \
             \"{object}\" {libraries} -lcudadevrt -lcudart_static -lrt -lpthread -ldl \
             -Wl,--end-group -o \"{output}\"",
            output = job.output,
        ),
    ];

    let mut out = format_nvcc_verbose_preamble(layout);
    for command in commands {
        out.push_str("#$ ");
        out.push_str(&command);
        out.push('\n');
    }
    out
}
