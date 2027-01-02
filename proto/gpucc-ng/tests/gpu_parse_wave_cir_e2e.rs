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
