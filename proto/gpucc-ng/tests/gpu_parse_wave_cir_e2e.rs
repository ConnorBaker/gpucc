#![forbid(unsafe_code)]
//! Cross the real socket, normalize macro-expanded source, submit a single
//! parse wave, then check both ELF bytes and execution against the CPU path.
use gpucc_algebra::{ParseTuView, cpu_parse_tu};
use gpucc_driver::{
    CoalescerClient, CompileRequest, ContentDigest128, DaemonCliOptions, DriverEnv, TargetArch,
};
use gpucc_hal::{HybridBackend, SelectionEnv};
use gpucc_ng::daemon::{GPUCC_SOCKET_ENV, start_resident_daemon};
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
    sync::Barrier,
    thread,
};

struct Scratch(PathBuf);
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
fn local(root: &Path, args: &[&str]) {
    let out = Command::new(env!("CARGO_BIN_EXE_gpucc-ng"))
        .current_dir(root)
        .env_remove(GPUCC_SOCKET_ENV)
        .env("GPUCC_PURE_SANDBOX", "1")
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{args:?}: {}",
        String::from_utf8_lossy(&out.stderr)
    );
}
fn parity(backend: &HybridBackend) {
    let sources: &[&[u8]] = &[
        b"",
        b"int sp\\\nlice=0x1p+3; // comment\nint x=a >\\\n>b;",
        br#"template<class T> T f(T a) {return a[2]*4 + (a[1]-1);}
        A<B<int>> x; k<T><<<d, b>>>(v); auto y=R"str([a];)str";"#,
        b"int n = x=y=z+1+2*3; void f(void){ if (x < y && a > b) ++x; }",
        b"float u = .25F; int broken[] = { 1, 2 ];",
        b"\n\t",
    ];
    let wave = backend.gpu_parse_frontend_wave(sources).unwrap();
    assert_eq!(wave.report.queue_submits, u32::from(backend.is_vulkan()));
    for (i, &source) in sources.iter().enumerate() {
        let cols = wave.tu(i).unwrap();
        let live = ParseTuView {
            source,
            tokens: cols.tokens,
            depth: cols.depth,
            match_idx: cols.match_idx,
            parent_open: cols.parent_open,
            nodes: cols.nodes,
        };
        let oracle = cpu_parse_tu(source);
        assert_eq!(oracle.as_view(source), live, "TU {i}");
    }
}

#[test]
fn live_wave_to_cir_mir_elf_and_native_execution() {
    let dir =
        Scratch(std::env::temp_dir().join(format!("gpucc-parse-wave-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    fs::write(
        root.join("entry.c"),
        r#"
        #define CHECK(expr,n) if (!(expr)) return (n)
        extern int evaluate(int);
        extern int sum(int,...);
        extern int vector(void);
        extern int parts(void);
        extern int trace;
        int main(void){
            CHECK(evaluate(3)==42,1);
            CHECK(trace==21,2);
            CHECK(sum(9,1,2,3,4,5,6,7,8,6)==42,3);
            CHECK(vector()==42,4);
            CHECK(parts()==42,5);
            return 42;
        }
    "#,
    )
    .unwrap();
    fs::write(root.join("math.c"),r#"
        #include <stdarg.h>
        static int a[] = {[2]=12, 9};
        static int *p = a+2;
        int trace; static void clean(int *x){trace=10*trace+*x;}
        struct Item{unsigned kind:3; signed diff:5; union{int value; unsigned bits;};};
        int evaluate(int n){
            int x __attribute__((cleanup(clean)))=1, y __attribute__((cleanup(clean)))=2;
            struct Item item={.kind=3,.diff=-2,.value=2};
            item.kind++;
            int t=({ int s=p[0]+p[1]; s*2; });
            switch(n){case 2 ... 4: return t + item.diff + item.value + item.kind - 4; default: return 1;}
        }
        int sum(int n,...) {
            va_list ap,other;va_start(ap,n);va_copy(other,ap);
            int s=0;for (int i=0;i<n;i++) s+=va_arg(other,int);
            va_end(other);va_end(ap);return s;
        }
    "#).unwrap();
    fs::write(
        root.join("lanes.c"),
        r#"
        #include <complex.h>
        typedef int V __attribute__((vector_size(16)));
        int vector(void) {
            V x={10,20,22,40}; V y=__builtin_shufflevector(x,x,3,2,1,0);
            return (x+y)[1];
        }
        static int twice(int x){return 2*x;} static int (*fn)(int)=twice;
        int parts(void){
            static_assert(__builtin_types_compatible_p(typeof_unqual(2),int));
            double complex z=18.0+3.0*I;
            int v=(int)(creal(z) - cimag(conj(z)));
            int n=0; __atomic_store_n(&n,1,5); __sync_fetch_and_add(&n, v-1);
            int want=7;
            if (__atomic_compare_exchange_n(&n,&want,43,0,5,5) || want!=21) return 3;
            if (__sync_val_compare_and_swap(&n,21,22)!=21) return 4;
            unsigned char flag=0;
            if (__atomic_test_and_set(&flag,5) || !flag) __builtin_trap();
            __atomic_clear(&flag,5);
            if (flag) __builtin_unreachable();
            return _Generic(true, bool: fn(__atomic_load_n(&n,5)-1), default: 0);
        }
    "#,
    )
    .unwrap();
    let daemon = start_resident_daemon(&DaemonCliOptions {
        socket_path: Some(root.join("driver.sock")),
        window_ms: Some(150),
        max_batch: Some(3),
    })
    .unwrap();
    let backend = daemon.backend();
    let requested_cpu = SelectionEnv::from_process_env().forbids_vulkan().is_some();
    eprintln!("{}", backend.describe());
    if requested_cpu {
        assert!(!backend.is_vulkan());
    } else if let Ok(devices) =
        gpucc_vk::device::VulkanInstance::new().and_then(|v| v.probe_devices())
    {
        if devices
            .iter()
            .any(|d| d.device_kind.is_gpu() && d.supports_gpucc_bda_compute())
        {
            assert!(
                backend
                    .vulkan_device()
                    .is_some_and(|d| d.device_kind.is_gpu()),
                "{}",
                backend.describe()
            );
        }
    }
    let tus = [
        ("entry", "-std=c11"),
        ("math", "-std=gnu23"),
        ("lanes", "-std=gnu23"),
    ];
    let barrier = Barrier::new(tus.len());
    thread::scope(|scope| {
        let handles: Vec<_> = tus
            .iter()
            .map(|&(stem, mode)| {
                let gate = &barrier;
                let socket = daemon.socket_path();
                scope.spawn(move || {
                    let file = format!("{stem}.c");
                    let mut argv = vec!["gcc".to_string()];
                    argv.extend(
                        DriverEnv {
                            args_preexpanded: true,
                            nix_cc_wrapper_active: true,
                            ..Default::default()
                        }
                        .encode_to_synthetic_args(),
                    );
                    argv.extend([
                        "--freestanding".into(),
                        mode.into(),
                        "-c".into(),
                        file.clone(),
                    ]);
                    let req = CompileRequest {
                        cwd: root.to_string_lossy().into_owned(),
                        source_path: file,
                        output_path: format!("{stem}.o"),
                        target_arch: TargetArch::host_default().canonical_name().into(),
                        codegen_abi_flags_digest: ContentDigest128::ZERO,
                        tu_closure_digest: ContentDigest128::ZERO,
                        argv,
                    };
                    gate.wait();
                    let reply = CoalescerClient::compile(socket, &req).unwrap();
                    assert_eq!(reply.exit_code, 0, "{stem}: {}", reply.diagnostics);
                    assert_eq!(reply.wave_size, 3);
                    assert!(reply.output_bytes.starts_with(b"\x7fELF"));
                    fs::write(root.join(format!("{stem}.o")), reply.output_bytes).unwrap();
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
    });
    let m = daemon.metrics();
    eprintln!(
        "{} CIR TUs, {} parse waves, {} bytes, {} tokens, {} submits, {} dispatches",
        m.cir_tus,
        m.fused_prescan_waves,
        m.fused_prescan_bytes,
        m.parse_tokens,
        m.parse_queue_submits,
        m.hal.gpu_dispatches
    );
    assert_eq!(m.coalescer.total_requests, 3);
    assert_eq!(m.fused_prescan_waves, 1);
    assert_eq!(m.cir_tus, 3);
    assert!(m.fused_prescan_bytes > 1000 && m.parse_tokens > 100);
    if backend.is_vulkan() {
        assert!(backend.stats().gpu_dispatches > 0);
        assert_eq!(m.parse_queue_submits, 1);
    } else {
        assert_eq!(backend.stats().gpu_dispatches, 0);
        assert_eq!(m.parse_queue_submits, 0);
    }
    parity(backend);
    daemon.shutdown();
    for (stem, mode) in tus {
        local(
            root,
            &[
                "--freestanding",
                mode,
                "-c",
                &format!("{stem}.c"),
                "-o",
                &format!("cpu_{stem}.o"),
            ],
        );
        let obj = |prefix: &str| fs::read(root.join(format!("{prefix}{stem}.o"))).unwrap();
        assert!(
            obj("") == obj("cpu_"),
            "{stem}: resident object differs from pure sandbox"
        );
    }
    for (prefix, exe) in [("", "app"), ("cpu_", "reference")] {
        local(
            root,
            &[
                "--freestanding",
                &format!("{prefix}entry.o"),
                &format!("{prefix}math.o"),
                &format!("{prefix}lanes.o"),
                "-o",
                exe,
            ],
        );
        let result = Command::new(root.join(exe)).status().unwrap();
        assert_eq!(result.code(), Some(42), "{exe}: {result}");
    }
    assert!(fs::read(root.join("app")).unwrap() == fs::read(root.join("reference")).unwrap());
}

#[test]
fn wide_and_variadic_host_abis() {
    // Exercise the register and memory classifications together. In particular
    // a SysV mixed SSE / INTEGER argument must consume both va_list cursors.
    let dir = Scratch(std::env::temp_dir().join(format!("gpucc-cir-abi-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    let common = r#"
        #include <stdarg.h>
        typedef struct {int i;double d;} Mixed;
        typedef struct {double x,y;} Homogeneous;
        static int sum(int n,...) {
            va_list ap; va_start(ap,n);
            Mixed m=va_arg(ap,Mixed); Homogeneous h=va_arg(ap,Homogeneous);
            int i=va_arg(ap,int); double d=va_arg(ap,double); va_end(ap);
            return (int)(n+m.i+m.d+h.x+h.y+i+d);
        }
        typedef unsigned __int128 U;
        U product(U a,U b){return a*b;}
        U shift(int n,U v){return v<<n;}
        int main(void){
            U x=shift(64,10),y=~(U)0;
            if ((long)((x+y)>>64)!=9 || product(y,y)!=1) return 1;
            if (sum(1,(Mixed){2,3.0},(Homogeneous){4.0,5.0},6,21.0)!=42) return 2;
            return 42;
        }
    "#;
    fs::write(root.join("abi.c"), common).unwrap();
    local(root, &["--freestanding", "-c", "abi.c", "-o", "abi.o"]);
    local(root, &["--freestanding", "abi.o", "-o", "abi"]);
    assert_eq!(
        Command::new(root.join("abi")).status().unwrap().code(),
        Some(42)
    );
    let cpu_only = SelectionEnv::from_process_env().forbids_vulkan().is_some();
    if cpu_only {
        return;
    }
    if cfg!(target_arch = "aarch64") && Command::new("gcc").arg("--version").output().is_ok() {
        // Binary128 arithmetic uses the platform TFmode runtime. Exercise
        // cross-compiler calling conventions, not just a closed-world call.
        fs::write(
            root.join("scale.c"),
            "long double scale(long double x,int n){return x*n+0.25L;}",
        )
        .unwrap();
        fs::write(root.join("caller.c"),"extern long double scale(long double,int); int main(void){return (int)scale(21.0L,2);}").unwrap();
        local(root, &["-c", "scale.c", "-o", "scale.o"]);
        assert!(
            Command::new("gcc")
                .current_dir(root)
                .args(["caller.c", "scale.o", "-o", "scale"])
                .status()
                .unwrap()
                .success()
        );
        assert_eq!(
            Command::new(root.join("scale")).status().unwrap().code(),
            Some(42)
        );
    }
    if cfg!(target_arch = "x86_64")
        || Command::new("qemu-x86_64")
            .arg("--version")
            .output()
            .is_ok()
    {
        fs::write(
            root.join("x87.c"),
            r#"
            long double scale(long double x,int n){return x*n+0.25L;}
            int main(void){long double a=scale(21.0L,2);return a==42.25L?(int)a:1;}
        "#,
        )
        .unwrap();
        for stem in ["abi", "x87"] {
            let obj = format!("{stem}.x.o");
            let bin = format!("{stem}.x");
            local(
                root,
                &[
                    "--freestanding",
                    "--target=x86_64",
                    "-c",
                    &format!("{stem}.c"),
                    "-o",
                    &obj,
                ],
            );
            local(
                root,
                &["--freestanding", "--target=x86_64", &obj, "-o", &bin],
            );
            let path = root.join(bin);
            let result = if cfg!(target_arch = "x86_64") {
                Command::new(path).status()
            } else {
                Command::new("qemu-x86_64").arg(path).status()
            };
            assert_eq!(result.unwrap().code(), Some(42), "{stem}");
        }
    }
}
