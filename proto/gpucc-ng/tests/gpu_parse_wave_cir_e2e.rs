#![forbid(unsafe_code)]
//! Cross the real socket, normalize macro-expanded source, submit a single
//! parse wave, then check both ELF bytes and execution against the CPU path.
#[path = "../../gpucc-codegen/tests/common/mod.rs"]
mod common;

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
        b"i\\\nnt i\\\r\nd; id >\\\n>= 2; id +\\\n= (id >\\\r\n> 1);",
        br#"int a<:4:> = <% '1', '\'', '\"', '\\' %>;
            const char *s = "/* not comment */\" //"; /*'"*/"#,
        b"double e=1e-5, h=0x1.fp+3; unsigned shift=(a<b && c>>2); shift>>=1;",
        // Trigraph processing precedes the wire format. The physical input
        // must still produce identical columns in modes that leave it alone.
        b"int t??(2??) = ??< 1,2 ??>; int k=a ??! b;",
        b"int a[2] = { [1] = 0 }; int k = a[0]++ + a[1];",
        b"\n\t",
    ];
    let wave = backend.gpu_parse_frontend_wave(sources).unwrap();
    assert_eq!(wave.report.queue_submits, u32::from(backend.is_vulkan()));
    assert_eq!(wave.report.gpu_dispatches > 0, backend.is_vulkan());
    check_columns(sources, &wave);
    // Exercise an independent software ICD when installed, not just the
    // HAL fallback (which is the Rust CPU implementation, not lavapipe).
    if SelectionEnv::from_process_env().forbids_vulkan().is_none()
        && let Ok(instance) = gpucc_vk::device::VulkanInstance::new()
        && let Some(device) = instance.probe_devices().unwrap().iter().find(|p| {
            p.device_kind == gpucc_vk::device::DeviceKind::Cpu && p.supports_gpucc_bda_compute()
        })
    {
        let engine = gpucc_vk::VulkanComputeEngine::new(&instance, device).unwrap();
        let sw = engine.gpu_parse_frontend_wave(sources).unwrap();
        eprintln!(
            "{}: {} dispatches",
            device.device_name, sw.report.gpu_dispatches
        );
        assert_eq!(sw.report.queue_submits, 1);
        assert!(sw.report.gpu_dispatches > 0);
        check_columns(sources, &sw);
    }
}

fn check_columns(sources: &[&[u8]], wave: &gpucc_hal::ParseWave) {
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
            extern int stacked(int); CHECK(stacked(52)==42,6);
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
        extern int stacked(int) __asm__("stacked");
        int stacked(int n){
            int x=n, b[2][x++]; int (*p)[n]=b;
            p[1][n-1]=42;
            if(sizeof b!=8*n || sizeof *p!=4*n || x!=n+1) goto fail;
            asm volatile("" : "+r"(b[1][n-1]) :: "memory");
            return (*(p+1))[n-1];
            fail: return -1;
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
        U down(U x,int n){return x>>n;}
        int narrow(unsigned x,U n){return x>>n;}
        __int128 sar(__int128 x,int n){return x>>n;}
        int pick(U x){switch(x){case 1:return 1;case ((U)1<<100)+1:return 42;default:return 2;}}
        typedef struct {float a,b,c;} Three;
        typedef struct {long :64;long n;} Padded;
        typedef struct {} Empty;
        int padded(int n,...){
            va_list a;va_start(a,n);
            Empty ignored=va_arg(a,Empty);Padded p=va_arg(a,Padded);
            int k=va_arg(a,int);va_end(a);return p.n+k;
        }
        typedef struct __attribute__((aligned(16))) {long x,y;} Aligned;
        int cursors(int n,...){
            va_list a,b; va_start(a,n);va_copy(b,a);
            Aligned s=va_arg(b,Aligned); Three f=va_arg(b,Three);
            U u=va_arg(b,U); int k=va_arg(b,int);va_end(b);va_end(a);
            return s.x+s.y+f.a+f.b+f.c+(int)(u>>64)+k;
        }
        int main(void){
            U x=shift(64,10),y=~(U)0;
            if ((long)((x+y)>>64)!=9 || product(y,y)!=1) return 1;
            if (sum(1,(Mixed){2,3.0},(Homogeneous){4.0,5.0},6,21.0)!=42) return 2;
            if (down(y,64)!=((U)1<<64)-1||down(y,127)!=1||down(y,0)!=y) return 3;
            if (narrow(84,1)!=42||sar(-3,1)!=-2||sar(-3,127)!=-1) return 4;
            if (pick(((U)1<<100)+1)!=42) return 5;
            U a[2]={y,1}; struct W { U n; } w={a[0]};
            if(w.n+a[1]!=0 || ((x-1)>>64)!=9) return 6;
            if (cursors(1,(Aligned){1,2},(Three){3,4,5},x,17)!=42) return 7;
            if (padded(1,(Empty){},(Padded){39},3,1)!=42) return 8;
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
            #include <stdarg.h>
            long double scale(long double x,int n){return x*n+0.25L;}
            typedef struct {long a,b,c;} Big;
            Big big(long double x,int y){return (Big){(long)x,y,(long)x+y};}
            int sums(int n,...){va_list ap;va_start(ap,n);
                long double a=va_arg(ap,long double);int b=va_arg(ap,int);
                long double c=va_arg(ap,long double);double d=va_arg(ap,double);va_end(ap);
                return (int)a+b+(int)c+(int)d;}
            unsigned long cvt(long double x){return x;}
            int main(void){long double (*fp)(long double,int)=scale;
                long double a=fp(21.0L,2);if(a!=42.25L)return 1;
                if(cvt(18446744073709551601.L)!=0xfffffffffffffff1UL)return 2;
                if(big(40.L,2).c!=42)return 3;
                return sums(2,3.2L,4,5.0L,30.0); }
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

#[test]
fn systems_c_objects_keep_c_semantics_on_both_hosts() {
    let dir =
        Scratch(std::env::temp_dir().join(format!("gpucc-cir-systems-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    fs::write(
        root.join("systems.c"),
        r#"
        typedef char *Stream;
        int deflate(Stream,int,double,int);
        int deflate(s,n,x,k) Stream s; register int n; float x; short k; {
            return s[0]+n+(int)x+k+(sizeof x!=4)+(sizeof k!=2);
        }
        struct Pair { int x, y; };
        struct R { double d; struct { int n; struct Pair arr[3]; } sub; };
        static const int tbl[]; static const int tbl[]={1,2,3};
        int fn(int x){return x+39;}
        int a; int *p=&a, a=3, arr[2]={1,2}, (*fp)(int)=fn;
        int duff(int n){
            int x=0;
            switch(n){ case 1:do{++x;case 2:x++;}while(x<41);break;default:return 1; }
            return x;
        }
        int nested(int n){
            int x=0;
            switch(n){int dummy;case 1: if(!n){case 2:dummy=42;x=dummy;}break;default:x=4;}
            return x;
        }
        int main(void){
            if(deflate("!",2,3.5,4)!=42) return 1;
            if(duff(1)!=42||duff(2)!=41||nested(2)!=42) return 2;
            struct Pair pairs[2] = { [1].x=10,20,[0].y=12 };
            if(pairs[1].x+pairs[1].y+pairs[0].y!=42||pairs[0].x) return 3;
            char exact[4]="ab" "cd";
            if(exact[3]!='d'||fp(*p)!=42||sizeof tbl!=12||tbl[2]!=3) return 4;
            int i=2; int offset=__builtin_offsetof(struct R,sub.arr[i++].y);
            if(i!=3||offset!=32) return 5;
            int b=2,c=8;
            if(!(a<c && c>\
>2) || !(1e-5>0) || 0x1.fp+3!=15.5) return 6;
            c>>=2;
            if(c!=b) return 7;
            _Atomic int atom=1;
            int old=atom++; atom+=40;
            if(old!=1||atom!=42) return 8;
            signed char byte=-3,expected=0;
            if(__atomic_fetch_add(&byte,1,5)!=-3) return 9;
            int w=0,m=4,f=1;
            if(__atomic_compare_exchange_n(&byte,&expected,42,w++,++m,++f))return 10;
            if(expected!=-2||w!=1||m!=5||f!=2) return 11;
            if(!__atomic_compare_exchange_n(&byte,&expected,42,0,5,5)||byte!=42)return 12;
            struct Word { int value; } word={1}, want={2}, set={42}, result;
            if(__atomic_compare_exchange(&word,&want,&set,0,5,5)||want.value!=1)return 13;
            __atomic_exchange(&word,&set,&result,5);
            if(result.value!=1||word.value!=42)return 14;
            int count=0;
            __builtin_prefetch(arr+count++);
            if(count!=1) return 15;
            unsigned short sum;unsigned product;unsigned __int128 wide;
            if(!__builtin_add_overflow(65535U,1U,&sum)||sum) return 16;
            if(!__builtin_mul_overflow(0xffffffffU,2,&product)||product!=0xfffffffeU) return 17;
            if(!__builtin_mul_overflow(-16,4,&wide)||wide!=-64) return 18;
            if(!__atomic_always_lock_free(8,0)||__atomic_always_lock_free(8,&byte))return 19;
            if(count>1)__builtin_trap();
            if(count<1)__builtin_trap();
            return 42;
        }
    "#,
    )
    .unwrap();
    fs::write(
        root.join("phase.c"),
        r#"??=define K 42
        int ma??/
in(void)??<int a<:2:>=<%1,K%>;return a??(1??);??>"#,
    )
    .unwrap();
    for target in ["aarch64", "x86_64"] {
        let emulated = std::env::consts::ARCH != target;
        if emulated
            && (target != "x86_64"
                || SelectionEnv::from_process_env().forbids_vulkan().is_some()
                || Command::new("qemu-x86_64")
                    .arg("--version")
                    .output()
                    .is_err())
        {
            continue;
        }
        let flag = format!("--target={target}");
        for (src, mode) in [("systems.c", "-std=gnu11"), ("phase.c", "-std=c11")] {
            local(
                root,
                &["--freestanding", &flag, mode, "-c", src, "-o", "test.o"],
            );
            local(root, &["--freestanding", &flag, "test.o", "-o", "test"]);
            let status = if emulated {
                Command::new("qemu-x86_64").arg(root.join("test")).status()
            } else {
                Command::new(root.join("test")).status()
            }
            .unwrap();
            assert_eq!(status.code(), Some(42), "{src} on {target}: {status}");
        }
    }
}

#[test]
fn gcc_caller_checks_full_width_results_and_host_argument_banks() {
    if SelectionEnv::from_process_env().forbids_vulkan().is_some()
        || Command::new("gcc").arg("--version").output().is_err()
    {
        return;
    }
    let dir = Scratch(std::env::temp_dir().join(format!("gpucc-cir-diff-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    let types = r#"
        typedef unsigned __int128 U;
        typedef __int128 S;
        typedef struct {long double x;} L;
        typedef struct {float a,b,c;} H;
        typedef struct {int i;double d;} M;
        typedef int D __attribute__((vector_size(8)));
        typedef int Q __attribute__((vector_size(16)));
        typedef struct {D a,b;} PairD;
        typedef struct {Q a,b;} PairQ;
    "#;
    fs::write(
        root.join("ops.c"),
        [
            types,
            r#"
        #include <stdarg.h>
        U add(U a,U b){return a+b;}
        U sub(U a,U b){return a-b;}
        U mul(U a,U b){return a*b;}
        U divi(U a,U b){return a/b;}
        S mods(S a,S b){return a%b;}
        int lt(S x,S y){return x<y;}
        int gt(U x,U y){return x>y;}
        U shl(U x,int i){return x<<i;}
        U shr(U x,int i){return x>>i;}
        S sar(S x,int i){return x>>i;}
        U jump(int n,U x,long m){return n+x+m;}
        U spill(int n,...){
            va_list a,b;va_start(a,n);va_copy(b,a);
            for(int i=0;i<n;i++)va_arg(b,int);
            U x=va_arg(b,U);int y=va_arg(b,int);va_end(b);va_end(a);return x+y;
        }
        int mixed(int n,...){
            va_list a;va_start(a,n);H h=va_arg(a,H);M m=va_arg(a,M);
            long double d=va_arg(a,long double);int i=va_arg(a,int);va_end(a);
            return h.a+h.b+h.c+m.i+m.d+(int)d+i;
        }
        L wrap(L x,int n){x.x+=n;return x;}
        long double extend(S x){return x;}
        S truncate_ld(long double x){return x;}
        int kr(a,b,c) float a; short b; char c; {return a+b+c;}
        D addD(D a,D b){return a+b;} Q addQ(Q a,Q b){return a+b;}
        PairD passD(PairD x){return x;} PairQ passQ(PairQ x){return x;}
        int check(int m,int n,int a[m][n]){int (*p)[n]=a; return (*(p+2))[n-1];}
        int fc(long double x){return __builtin_fpclassify(1,2,3,4,5,x);}
    "#,
        ]
        .concat(),
    )
    .unwrap();
    fs::write(root.join("caller.c"), [types, r#"
        extern U add(U,U),sub(U,U),mul(U,U),divi(U,U),shl(U,int),shr(U,int);
        extern S mods(S,S),sar(S,int),truncate_ld(long double);
        extern U jump(int,U,long),spill(int,...);
        extern int lt(S,S),gt(U,U),mixed(int,...),kr(double,int,int);
        extern L wrap(L,int);
        extern long double extend(S);
        extern D addD(D,D); extern Q addQ(Q,Q);
        extern PairD passD(PairD); extern PairQ passQ(PairQ);
        extern int check(int,int,int [3][5]),fc(long double);
        int main(void){
            U x=0xC8EFABE99DECA47EUL, y=~x;
            for(int i=0;i<4096;i++){
                x=x*0xfafb89456abcdee1UL+17; y=y*0xfabcdda56437bb23UL+3;
                int n=i%128;
                if(add(x,y)!=x+y||sub(x,y)!=x-y||mul(x,y)!=x*y)return 1;
                if(divi(x,y)!=x/y||mods((S)x,(S)y)!=(S)x%(S)y)return 2;
                if(lt((S)x,(S)y)!=((S)x<(S)y)||gt(x,y)!=(x>y))return 3;
                if(shl(x,n)!=(x<<n)||shr(x,n)!=(x>>n)||sar((S)x,n)!=((S)x>>n))return 4;
                if(jump(i,x,3)!=i+x+3||spill(0,x,3)!=x+3)return 5;
                if(spill(4,1,2,3,4,x,3)!=x+3||spill(6,1,2,3,4,5,6,x,3)!=x+3)return 6;
                if(spill(9,1,2,3,4,5,6,7,8,9,x,3)!=x+3)return 7;
                if(extend((S)x)!=(long double)(S)x||truncate_ld((long double)(S)x)!=(S)(long double)(S)x)return 8;
            }
            if(mixed(1,(H){1,2,3},(M){4,5},6.L,21)!=42)return 9;
            if(wrap((L){40.L},2).x!=42.L)return 10;
            D a={1,2}, b={3,4}; Q p={1,2,3,4}, q={42,5,6,7};
            if(addD(a,b)[1]!=6 || addQ(p,q)[2]!=9)return 11;
            if(passD((PairD){a,b}).b[0]!=3 || passQ((PairQ){p,q}).b[0]!=42)return 12;
            int t[3][5]={};t[2][4]=42;if(check(3,5,t)!=42)return 13;
            if(fc(0.L)!=5 || fc(__builtin_nanl(""))!=1 || fc(2.L)!=3 || fc(-__builtin_infl())!=2)return 14;
            return kr(20.,17,5);
        }
    "#].concat()).unwrap();
    let mut targets = vec![(std::env::consts::ARCH, "gcc".to_string())];
    if cfg!(target_arch = "aarch64")
        && let Ok(cc) = std::env::var("GPUCC_CC")
        && Command::new("qemu-x86_64")
            .arg("--version")
            .output()
            .is_ok()
        && Command::new(&cc)
            .arg("-dumpmachine")
            .output()
            .is_ok_and(|o| o.stdout.starts_with(b"x86_64"))
    {
        targets.push(("x86_64", cc));
    }
    for (target, cc) in targets {
        local(
            root,
            &[
                &format!("--target={target}"),
                "-std=gnu11",
                "-c",
                "ops.c",
                "-o",
                "ops.o",
            ],
        );
        let output = Command::new(cc)
            .current_dir(root)
            .args(["-std=gnu11", "-O1", "caller.c", "ops.o", "-o", "caller"])
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{target}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let status = if target == std::env::consts::ARCH {
            Command::new(root.join("caller")).status()
        } else {
            Command::new("qemu-x86_64")
                .arg(root.join("caller"))
                .status()
        }
        .unwrap();
        assert_eq!(status.code(), Some(42), "{target}: {status}");
    }
}

/// A moved SP must not change the compiler's frame record, alias the
/// argument area, invalidate va_list or let a register return overwrite a VLA.
#[test]
fn dynamic_stack_and_extended_asm_on_both_hosts() {
    let dir = Scratch(std::env::temp_dir().join(format!("gpucc-dyn-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    fs::write(
        root.join("stack.c"),
        r#"
#include <stdarg.h>
struct S { int x,y; };
static struct S pair(int a,int b) {return (struct S){a,b};}
static int deep(int n) {
    int **p=__builtin_alloca(n*sizeof(void *));
    for(int i=0;i<n;++i) {
        p[i]=__builtin_alloca_with_align(80,512);
        if ((unsigned long)p[i]&63) return 1;
        p[i][0]=i;
    }
    for(int i=0;i<n;++i) if(p[i][0]!=i) return 2;
    return 0;
}
static int args(int n,...) {
    char a[n]; for(int i=0;i<n;i++)a[i]=i;
    va_list ap; va_start(ap,n); int v=va_arg(ap,int); va_end(ap);
    struct S b=pair(2,6);
    for(int i=0;i<n;i++)if(a[i]!=i)return -1;
    return v+b.x+b.y;
}
static int row(int n, int m, int v[][m]) {
    return sizeof v[0]==4*m ? v[0][0]+v[n-1][m-1] : 1;
}
static int dims(int n,int m){
    int i=0,a[n++][m++];
    if(n!=8 || m!=5 || sizeof a!=112 || sizeof a[i++]!=16 || i!=1)return 1;
    a[6][3]=11;a[0][0]=31;
    if(sizeof(int[n++][m++])!=160 || n!=9 || m!=6)return 2;
    return row(7,4,a);
}
static int seen;
static int bound(int n){ ++seen; return n; }
static int walk(int, int [*][*]);
static int walk(int n, int (*p)[n]) {
    int (*q)[n] = 1+p;
    if (q-p!=1 || p-q!=-1 || (char *)q-(char *)p!=4*n) return 1;
    ++p; if (p!=q) return 2;
    p++; p-=2;
    if(q-1!=p || (p+1)[0][2]!=12 || 2[p][1]!=21) return 3;
    if(sizeof *p++!=n*4 || p!=q) return 4;
    return 42;
}
static int shape(int m,int n){
    int a[bound(m)][bound(n)]={}; int (*p)[bound(n)]=a;
    if(seen!=3 || sizeof a!=4*m*n || sizeof a[0]!=n*4 || sizeof(*p)!=n*4 || sizeof(int (*)[n])!=8)return 1;
    int k=n; n+=17;
    for(int i=0;i<m;++i)for(int j=0;j<k;++j){
        if (p[i][j])return 2;
        p[i][j]=i*10+j;
    }
    if(seen!=3 || sizeof p[0]!=4*k || sizeof(*(a+2))!=4*k)return 3;
    if((char *)(&a+1)-(char *)&a!=sizeof a || ((int (*)[k])a)[2][1]!=21)return 4;
    typedef int Row[bound(k)]; Row b[3]; Row *r=b;
    if(sizeof(Row)!=20 || sizeof b!=60 || sizeof(*r)!=20 || seen!=4)return 5;
    r[1][3]=42; if(b[1][3]!=42)return 6;
    int fixed[3][5]={};fixed[1][2]=12;fixed[2][1]=21;
    if(walk(5,fixed)!=42)return 7;
    __auto_type next=a; typeof(*next++) saved;
    if(next!=a+1 || sizeof(saved)!=4*k || sizeof *next!=4*k || sizeof(Row)+1!=21)return 8;
    typeof(int[bound(k)]) first, second;
    if(sizeof first!=20 || sizeof second!=20 || seen!=5)return 9;
    return walk(k,a);
}
static int visits, errors;
static inline void inspect(int **p) {
    // Clobber reclaimed storage if the compiler restores SP too soon.
    volatile int frame[600]; for(int i=0;i<600;++i)frame[i]=i+1;
    ++visits; if((*p)[0]!=42 || (*p)[127]!=15) ++errors;
}
static int lifetime(int n) {
    for(int i=0;i<10000;i++){
        int *p __attribute__((cleanup(inspect)));
        int a[n]; a[0]=42; a[127]=15; p=a;
        if(i&1)continue;
        if(i==9998)break;
    }
    { int *p __attribute__((cleanup(inspect))); int a[n]; a[0]=42;a[127]=15;p=a;goto out; }
    out:; int i=0;
    again: int *p __attribute__((cleanup(inspect))); int a[n]; a[0]=42;a[127]=15;p=a;
    if(++i<10000)goto again;
    return p[0];
}
static int calls;
static void clean(int *v){calls+=*v;}
static int scopes(int n) {
    void *before=__builtin_frame_address(0);
    if(!before || !__builtin_return_address(0))return 1;
    for (int i=0;i<50000;i++) {
        int k=n, a[k++]; int y __attribute__((cleanup(clean)))=1;
        if(sizeof a!=n*4 || sizeof a!=n*4 || k!=n+1)return 2;
        a[0]=4; a[n-1]=9;
        if(i%3==0)continue;
        if(i%3==1)goto tail;
        if(a[0]!=4 || a[n-1]!=9)return 3;
        if(i==49997)break;
        tail:
    }
    if(before!=__builtin_frame_address(0) || calls!=49998)return 4;
    int i=0;
    again: int k=n; int buf[k++];
    buf[0]=i++; if(i<5000)goto again;
    return k==n+1 && sizeof(int[k++])==(n+1)*4 && k==n+2 && buf[0]==4999 ? 42:5;
}
int main(void){
    int n=256; int *p;
    { int buf[n]; buf[0]=5; p=__builtin_alloca(n*4); p[0]=11; p[n-1]=31; }
    { int buf[n*8]; for(int i=0;i<8*n;i++)buf[i]=i; }
    if(p[0]+p[n-1]!=42)return 8;
    if(dims(7,4)!=42)return 9;
    if(shape(4,5)!=42)return 10;
    if(lifetime(512)!=42 || visits!=20000 || errors)return 11;
    if(deep(200))return 6;
    if(args(100,34)!=42)return 7;
    return scopes(512);
}
"#,
    )
    .unwrap();
    fs::write(root.join("asm.c"),r#"
extern int foo(void) __asm__("bar");
int foo(void){return 10;}
extern int z asm("z_real");
int z __attribute__((section(".my_data"),aligned(32))) = 42;
static int *alias __attribute__((section(".my_data")))=&z;
__asm__(".text\n.globl as_func\n.type as_func,@function\nas_func:\n"
#ifdef __aarch64__
        "b bar\n"
#else
        "jmp bar\n"
#endif
);
extern int as_func(void);
int __attribute__((section(".my_code"))) main(void){
    int x=as_func(),y=0,m=7;
#ifdef __aarch64__
    __asm__ __volatile__("add %w[dst], %w[v], %c[k]" : [dst] "=&r"(y) : [v] "[dst]"(x), [k] "i"(29) : "cc", "memory");
    asm("str %w1, %0" : "=m"(m) : "r"(y));
    asm("ldr %w0, %1\n add %w0,%w0,#3" : "=r"(y) : "m"(m));
#else
    asm("addl %2, %0" : "=a"(y) : "0"(x), "i"(29) : "cc");
    asm("movl %1,%0" : "=m"(m) : "r"(y));
    asm("addl $3, %0" : "+m"(m) :: "cc");
    asm("movl %1,%0" : "=r"(y) : "m"(m));
    unsigned a,b,c,d;
    asm volatile("cpuid":"=a"(a),"=b"(b),"=c"(c),"=d"(d):"0"(0));
    if (!a || !b || !c || !d) return 3;
#endif
    int values[4]={1,2,3,4}, *p=values;
#ifdef __aarch64__
    asm volatile("add %w0,%w0,#10" : "+r"(*p++));
    asm volatile("ldr w0,%0\nadd w0,w0,#10\nstr w0,%0" : "+m"(*p++) :: "w0","x1","ip0","ip1");
    asm volatile("add %w0,%w0,%w1" : "+r"(*p++) : "r"(10) :
        "x0","x1","x2","x3","x4","x5","x6","x7","x8","x9","x10","x11","x12","x13","x14","x15","x16","x17");
#else
    asm volatile("addl $10,%0" : "+r"(*p++));
    asm volatile("addl $10,%0" : "+m"(*p++) :: "rdi","r12","r11");
    asm volatile("addl %1,%0" : "+r"(*p++) : "r"(10) : "rax","rdi","r12");
#endif
    if(p!=values+3 || values[0]!=11 || values[1]!=12 || values[2]!=13 || values[3]!=4)return 4;
    return y==*alias?42:1;
}
"#).unwrap();
    fs::write(root.join("fp.c"),r#"
#define C(x) __builtin_fpclassify(1,2,3,4,5,x)
_Static_assert(C(__builtin_nan(""))==1,"nan");
_Static_assert(C(0.0)==5 && C(1.0f)==3 && C(1.0L)==3,"class order");
_Static_assert(__builtin_signbit(-0.0L) && __builtin_isinf_sign(-__builtin_infl())==-1,"sign");
_Static_assert(__builtin_signbit(-0.0),"negzero");
_Static_assert(__builtin_isinf(__builtin_inff128()),"inf");
_Static_assert(__builtin_strlen("abc")==3,"strlen");
_Static_assert(__builtin_strcmp("abcd","abce")<0,"cmp");
_Static_assert(__builtin_memcmp("a\0b","a\0a",3)>0,"memcmp");
_Static_assert(__builtin_strncmp("x\0x","x\0y",3)==0,"ncmp");
static int ce(float _Complex x){return 11;}
static int cs(double _Complex x){return 12;}
static int cl(long double _Complex x){return 13;}
static int fe(float x){return 21;}
static int fs(double x){return 22;}
static int fl(long double x){return 23;}
#define M(x) __builtin_tgmath(fe,fs,fl,ce,cs,cl,(x))
int main(void){
    volatile float a=__builtin_inff(); volatile double b=-0.0;
    volatile double c=__builtin_nans(""); volatile double d=0x1p-1074;
    if (__builtin_signbitf(a)||__builtin_finitef(a)||__builtin_isinf_sign(-a)!=-1||!__builtin_isinff(a))return 1;
    if (!__builtin_signbit(b)||!__builtin_isfinite(b)||__builtin_isnormal(b)||!__builtin_isnan(c)||__builtin_isfinite(c))return 2;
    if(C(a)!=2||C(b)!=5||C(c)!=1||C(d)!=4||C(1.0)!=3)return 3;
    double data[2]={b,a};int i=0;if(C(data[i++])!=5||i!=1)return 4;
    volatile long double e=-0.0L; volatile long double f=__builtin_infl();
    if(!__builtin_signbitl(e)||C(e)!=5||__builtin_finitel(f)||C(f)!=2)return 5;
    union {float f;unsigned i;} quiet={__builtin_nanf("0x3d")}, signaling={__builtin_nansf("63")};
    if(quiet.i!=0x7fc0003d || signaling.i!=0x7f80003f)return 10;
    volatile long double s=__builtin_nansl(""), q=__builtin_nanl("");
    if(C(s)!=1||C(q)!=1||!__builtin_isnanl(s)||__builtin_isfinite(q)||__builtin_isinf_sign(-f)!=-1)return 11;
#ifdef __x86_64__
    union { long double x; unsigned long w[2]; } u;
    u.w[0]=1ul<<63;u.w[1]=0;
    if(C(u.x)!=3 || !__builtin_isnormal(u.x) || !__builtin_isfinite(u.x))return 12;
    u.w[0]=10;u.w[1]=1;
    if(C(u.x)!=1 || !__builtin_isnan(u.x) || __builtin_isnormal(u.x) || __builtin_isfinite(u.x))return 13;
    s=0x1p-16445L;
#else
    s=0x1p-16494L;
#endif
    if(C(s)!=4 || !__builtin_isfinite(s) || __builtin_isnormal(s))return 14;
    if(M(1)!=22||M(1.0f)!=21||M(1.0L)!=23||M(1.0fi)!=11||M(1.0i)!=12||M(i++)!=22||i!=2)return 6;
    char buf[13];int x=0;
    if(__builtin_object_size(buf+2,0)!=11||__builtin_object_size(buf+x++,0)!=(unsigned long)-1||x!=0)return 7;
    if(__builtin_object_size(&buf[6]-2,0)!=9)return 15;
    if(*__builtin_strchr("abc",'b')!='b'||*__builtin_strrchr("xayab",'a')!='a'||__builtin_strchr("abc",'z'))return 8;
    __builtin_prefetch(buf+x++); return x==1?42:9;
}
"#).unwrap();
    fs::write(
        root.join("simd.c"),
        r#"
#include <arm_neon.h>
#include <immintrin.h>
typedef int V __attribute__((vector_size(32)));
typedef int I __attribute__((ext_vector_type(4)));
int main(void) {
    V a={1,2,3,4,5,6,7,8},b=a+3;
    V x=__builtin_shufflevector(a,b,7,8,9,5,11,12,13,14);
    if(x[0]!=8||x[3]!=6||x[7]!=10)return 1;
    x[4]++; if(x[4]!=8||(-x)[5]!=-8||(x<b)[3]!=-1)return 2;
    I v={1,2,3,4}; I mask={3,0,6,1}; I r=__builtin_shuffle(v,v+10,mask);
    if(r[2]!=13)return 3;
    uint8x8_t lo=vdup_n_u8(31),hi=vdup_n_u8(251);
    if(vget_lane_u8(vqadd_u8(lo,hi),4)!=255)return 4;
    if(vgetq_lane_u8(vcombine_u8(lo,hi),10)!=251)return 5;
    unsigned char data[64]; for(int j=0;j<64;j++)data[j]=j;
    uint8x16x4_t tuple=vld4q_u8(data);
    if(tuple.val[3][4]!=19)return 6;
    uint8x8_t d=vld1_u8(data), e=vld1_u8(data+8);
    uint8x16_t q=vcombine_u8(d,e);
    if(sizeof d!=8 || sizeof q!=16 || vget_high_u8(q)[0]!=8 || vget_low_u8(q)[7]!=7)return 8;
    unsigned char mem[9]={0};mem[8]=77;vst1_u8(mem,e);
    if(mem[8]!=77 || mem[7]!=15 || vext_u8(d,e,3)[7]!=10)return 9;
    int32x2_t h={1,-2}, k={30,-20}, m={-1,0};
    if(__builtin_shuffle(h,k,m)[0]!=-20 || __builtin_convertvector(k,float32x2_t)[1]!=-20)return 10;
    __m128 z=_mm_shuffle_ps(_mm_set_ps(4,3,2,1),_mm_set_ps(8,7,6,5),0x1b);
    if(z[0]!=4||z[1]!=3||z[2]!=6||z[3]!=5)return 11;
    __m128i bits=_mm_set1_epi8(-1);
    return _mm_movemask_epi8(bits)==65535 ? 42 : 7;
}
"#,
    )
    .unwrap();
    for target in ["aarch64", "x86_64"] {
        let emulated = std::env::consts::ARCH != target;
        if emulated
            && (target != "x86_64"
                || SelectionEnv::from_process_env().forbids_vulkan().is_some()
                || Command::new("qemu-x86_64")
                    .arg("--version")
                    .output()
                    .is_err())
        {
            continue;
        }
        for src in ["stack.c", "asm.c", "fp.c", "simd.c"] {
            let flag = format!("--target={target}");
            local(
                root,
                &[
                    "--freestanding",
                    &flag,
                    "-std=gnu23",
                    "-c",
                    src,
                    "-o",
                    "test.o",
                ],
            );
            if src == "asm.c" {
                let obj = fs::read(root.join("test.o")).unwrap();
                for name in [".my_data\0", ".my_code\0", "z_real\0", "bar\0"] {
                    assert!(
                        obj.windows(name.len()).any(|s| s == name.as_bytes()),
                        "missing {name:?} in {target} object"
                    );
                }
            }
            local(root, &["--freestanding", &flag, "test.o", "-o", "test"]);
            let mut run = if emulated {
                let mut c = Command::new("qemu-x86_64");
                c.arg(root.join("test"));
                c
            } else {
                Command::new(root.join("test"))
            };
            assert_eq!(run.status().unwrap().code(), Some(42), "{src} on {target}");
        }
    }
}

#[test]
fn hosted_tgmath_libc_and_signaling_nan() {
    if SelectionEnv::from_process_env().forbids_vulkan().is_some()
        || !Path::new("/usr/include/tgmath.h").is_file()
        || Command::new("gcc").arg("--version").output().is_err()
    {
        return;
    }
    let dir = Scratch(std::env::temp_dir().join(format!("gpucc-cir-math-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    fs::write(root.join("math.c"),r#"
#include <tgmath.h>
#include <stdlib.h>
#include <fenv.h>
int main(void) {
    float _Complex z=3+4*I; double f=4; int n=0;
    if(sizeof(sqrt(z))!=8 || sizeof(sqrt(f))!=8 || sizeof(creal(z))!=4 || sizeof(sqrt(4))!=8)return 1;
    if(fabs(z)!=5 || creal(z)!=3 || cimag(conj(z))!=-4 || sqrt((n++,f))!=2 || n!=1)return 2;
    if(creal(sqrt(z))!=2 || cimag(sqrt(z))!=1 || pow(2,3.0)!=8)return 3;
#ifdef __aarch64__
    long double _Complex wide=3+4*I;
    if(fabs(wide)!=5.0L || creal(conj(wide))!=3 || cimag(conj(wide))!=-4)return 4;
#endif
    char *x=__builtin_malloc(17), *y=__builtin_calloc(2,12);
    if(!x||!y)return 5;
    __builtin_strcpy(x,"hello"); __builtin_strncpy(y,x,6);
    if(__builtin_memcmp(x,y,6)||__builtin_strcmp(x,y)||__builtin_strncmp(x,y,3)
       ||__builtin_strlen(x)!=5||__builtin_strchr(y,'l')!=y+2||__builtin_strrchr(y,'l')!=y+3)return 6;
    x=__builtin_realloc(x,99); __builtin_free(y);__builtin_free(x);
    volatile double snan=__builtin_nans(""); volatile long double lsnan=__builtin_nansl("");
    volatile float fsnan=__builtin_nansf(""); feclearexcept(FE_ALL_EXCEPT);
    if(fpclassify(f)!=FP_NORMAL || fpclassify(-0.0)!=FP_ZERO || fpclassify(fsnan)!=FP_NAN
       || !isnan(lsnan) || !signbit(-lsnan) || fetestexcept(FE_INVALID)) return 8;
    if(!__builtin_isnan(snan)||__builtin_isfinite(snan)||__builtin_isinf(snan)
       ||__builtin_isnormal(snan)||fetestexcept(FE_INVALID))return 7;
    return 42;
}
"#).unwrap();
    local(root, &["-std=gnu11", "-c", "math.c", "-o", "math.o"]);
    let result = Command::new("gcc")
        .current_dir(root)
        .args(["math.o", "-lm", "-o", "math"])
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    assert_eq!(
        Command::new(root.join("math")).status().unwrap().code(),
        Some(42)
    );
}

#[test]
fn inline_roots_and_custom_elf_families() {
    use gpucc_ld::elf::{
        SHF_ALLOC, SHF_TLS, SHF_WRITE, SHT_FINI_ARRAY, SHT_INIT_ARRAY, SHT_NOBITS,
    };
    let dir = Scratch(std::env::temp_dir().join(format!("gpucc-roots-{}", std::process::id())));
    let root = &dir.0;
    fs::create_dir_all(root).unwrap();
    fs::write(
        root.join("roots.h"),
        r#"
        static inline void __attribute__((constructor(101))) early(void){}
        static inline void __attribute__((destructor(203))) late(void){}
        static inline int g(void){return 10;}
        static inline int h(void){return 12;}
        static inline int target(void){return 20;}
        static inline void release(int *p){*p=1;}
        static inline int dead(void){return 88;}
    "#,
    )
    .unwrap();
    fs::write(
        root.join("roots.c"),
        r#"
        #include <roots.h>
        int (*global)(void) = &g;
        extern int callable(void) __attribute__((alias("tar" "get")));
        __thread int tls __attribute__((section(".tbss.s")));
        int z __attribute__((section(".bss.s")));
        const int c __attribute__((section(".const")));
        void setup(void){ z=tls+c; }
        void (*init)(void) __attribute__((section(".init_array.00130")))=setup;
        int __attribute__((section(".my.code"))) main(void){
            static int (*p)(void) = h;
            int i __attribute__((cleanup(release)))=0;
            return callable()+global()+p();
        }
    "#,
    )
    .unwrap();
    for target in ["aarch64", "x86_64"] {
        local(
            root,
            &[
                &format!("--target={target}"),
                "-std=gnu23",
                "-isystem",
                ".",
                "-c",
                "roots.c",
                "-o",
                "roots.o",
            ],
        );
        let elf = common::parse_elf64(&fs::read(root.join("roots.o")).unwrap());
        assert!(!elf.has_symbol("dead"));
        for name in ["early", "late", "target", "callable", "release", "g", "h"] {
            assert!(
                elf.defined_symbol(name).is_some(),
                "missing {name} on {target}"
            );
        }
        assert!(elf.has_section(".my.code") && elf.has_section(".rela.my.code"));
        assert_eq!(elf.section(".const").unwrap().flags, SHF_ALLOC);
        for (name, kind, flags) in [
            (".bss.s", SHT_NOBITS, SHF_ALLOC | SHF_WRITE),
            (".tbss.s", SHT_NOBITS, SHF_ALLOC | SHF_WRITE | SHF_TLS),
            (".init_array.00130", SHT_INIT_ARRAY, SHF_ALLOC | SHF_WRITE),
            (".init_array.00101", SHT_INIT_ARRAY, SHF_ALLOC | SHF_WRITE),
            (".fini_array.00203", SHT_FINI_ARRAY, SHF_ALLOC | SHF_WRITE),
        ] {
            let sec = elf.section(name).unwrap();
            assert_eq!((sec.sh_type, sec.flags), (kind, flags), "{target} {name}");
        }
    }
}
