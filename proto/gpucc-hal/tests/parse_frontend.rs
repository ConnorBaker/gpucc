use gpucc_algebra::{
    AffineAlign, BicyclicDyck as Dyck, EulerMonoid, ParallelCpuBackend, ProductBicyclic,
    cpu_exclusive_scan, cpu_inclusive_scan,
};
use gpucc_hal::{
    GpuToken, HybridBackend, ParseWave, SelectionEnv, WaveBackend, select_backend, token_kind as k,
};
use gpucc_vk::{GpuMonoid, cpu_parse_frontend_wave};
use std::time::Instant;

const C11: &[u8] = br#"_Static_assert(sizeof(int) >= 4, "bad () [] {}!");
struct S { int a[3]; const char *text; }; /* } [ ( */
int f(struct S *s, int x, int y){ int a = 0x1.a2p-3 + .5f; s->a[x++] >>= 1;
  if(x < y && y > 0) return s->a[1] + x * -y; // ]}}
  return (x + y) * (a - 'x'); }"#;
const CPP: &[u8] = br#"template<typename T> struct Vec { T x; };
using T = A<B<C<(1 > 0)>>>; Foo<A, (B > C)> x;
auto a = static_cast<T>(x); auto b = reinterpret_cast<const X*>(y);
std::vector<std::pair<int, double>> v;
auto msg = u8R"tag([{ " //foo /* })tag"_literal;
int n = foo<bar<int>>(X{}) >> 3;"#;
const CUDA: &[u8] = b"kernel<T><<<grid, block>>>(a, b + c * d);";

fn same(actual: &ParseWave, want: &ParseWave) {
    assert_eq!(actual.tu_count(), want.tu_count());
    for tu in 0..actual.tu_count() {
        let x = actual.tu(tu).unwrap();
        let y = want.tu(tu).unwrap();
        for i in 0..x.tokens.len().max(y.tokens.len()) {
            assert_eq!(x.tokens.get(i), y.tokens.get(i), "TU {tu} token {i}");
            assert_eq!(x.depth[i], y.depth[i], "TU {tu} depth {i}");
            assert_eq!(x.match_idx[i], y.match_idx[i], "TU {tu} match {i}");
            assert_eq!(x.parent_open[i], y.parent_open[i], "TU {tu} parent {i}");
            assert_eq!(x.nodes[i], y.nodes[i], "TU {tu} node {i}");
        }
    }
    assert_eq!(actual.report.token_count, want.report.token_count);
    assert_eq!(actual.tokens.len(), actual.report.token_count);
    assert_eq!(actual.nodes.len(), actual.report.token_count);
    for i in 0..actual.tu_count() {
        assert_eq!(actual.tu_range(i), want.tu_range(i));
    }
}

fn require_gpu(hal: &HybridBackend) -> bool {
    if SelectionEnv::from_process_env().forbids_vulkan().is_some() {
        assert!(!hal.is_vulkan());
        false
    } else if std::path::Path::new("/dev/nvidia0").exists()
        && std::env::var_os("VK_ICD_FILENAMES").is_none()
        && std::env::var_os("VK_DRIVER_FILES").is_none()
        && std::env::var_os("VULKAN_LIB").is_none()
    {
        let device = hal.vulkan_device().expect("live NVIDIA Vulkan 1.4");
        println!(
            "{} Vulkan {}",
            device.device_name,
            device.api_version_string()
        );
        assert!(device.device_name.contains("NVIDIA"));
        true
    } else {
        hal.is_vulkan()
    }
}

#[test]
fn wave_matches_cpu_all_columns_and_routes() {
    let hal = select_backend();
    let gpu = require_gpu(&hal);
    let long = format!(
        "{}a{};{}x;",
        "(".repeat(1031),
        ")".repeat(1031),
        "x + y * ".repeat(9183)
    );
    let deep = format!("{}(3 > 4){};", "A<".repeat(513), ">".repeat(513));
    let aligned = format!(
        "{}->*ptr...;{}foo::bar<T><<<g, b>>>(x);",
        " ".repeat(255),
        "x;".repeat(255)
    );
    let tus: &[&[u8]] = &[
        C11,
        b"",
        CPP,
        CUDA,
        b"/*[",
        b"\n//comment",
        b"a",
        b" a\\\nb = 0xA'B; /\\\n/ skipped\nx += ++++y;",
        b"x = 1 + 2; // skip",
        b"",
        deep.as_bytes(),
        aligned.as_bytes(),
        long.as_bytes(),
        b"()[]{}",
        b"/**/",
    ];
    let actual = hal.gpu_parse_frontend_wave(tus).unwrap();
    if gpu {
        let stats = hal.stats();
        assert!(stats.gpu_dispatches > 0);
        assert_eq!(actual.report.backend, WaveBackend::Vulkan);
        assert_eq!(actual.report.queue_submits, 1);
        assert!(stats.gpu_dispatches >= actual.report.gpu_dispatches);
        if hal.vulkan_device().unwrap().device_name.contains("GB10") {
            assert!(actual.is_zero_copy_coherent_cached());
        }
    } else {
        assert_eq!(actual.report.backend, WaveBackend::Cpu);
        assert_eq!(hal.stats().gpu_dispatches, 0);
    }
    let want = cpu_parse_frontend_wave(tus).unwrap();
    same(&actual, &want);
    let tu = actual.tu(3).unwrap();
    assert_eq!(tu.tokens[4].kind, k::LAUNCH);
    assert_eq!(tu.tokens[8].kind, k::END_LAUNCH);
    for (a, b) in [(1, 3), (4, 8), (9, 17)] {
        assert_eq!(tu.match_idx[a], b as u32);
        assert_eq!(tu.match_idx[b], a as u32);
    }
    assert_eq!(tu.nodes[13].right_child, 15);
    assert_eq!(tu.nodes[15].parent, 13);
    assert_eq!(tu.nodes[15].left_child, 14);
    let tu = actual.tu(10).unwrap();
    assert_eq!(tu.match_idx[1], 1543);
    assert_eq!(tu.parent_open[3], 1);
    println!("bit-identical: {:?}", actual.report);
}

#[test]
fn golden_spellings_associativity_and_segments() {
    let hal = select_backend();
    let src = b"A<B<C<(1 > 0)>>>; x >> 2; x < a && y > b; a=b=c; a-b-c;";
    let w = hal.gpu_parse_frontend(src).unwrap();
    let t = w.tu(0).unwrap();
    let angle: Vec<_> = t
        .tokens
        .iter()
        .enumerate()
        .filter_map(|(i, t)| (t.flags & GpuToken::ANGLE != 0).then_some(i))
        .collect();
    assert_eq!(angle, [1, 3, 5, 11, 12, 13]);
    for (a, b) in [(1, 13), (3, 12), (5, 11), (6, 10)] {
        assert_eq!(t.match_idx[a], b as u32);
        assert_eq!(t.match_idx[b], a as u32);
    }
    assert_eq!(t.match_idx[8], u32::MAX);
    assert_eq!(t.tokens[16].kind, k::SHR);
    let n = t.nodes.len();
    assert_eq!(t.nodes[n - 11].right_child, (n - 9) as u32);
    assert_eq!(t.nodes[n - 3].left_child, (n - 5) as u32);
    assert_eq!(t.nodes[n - 11].parent, u32::MAX);
    assert_eq!(t.nodes[n - 3].parent, u32::MAX);
    let w = hal
        .gpu_parse_frontend(
            b".5e-2 L'c' /* { */ u8\"x\\\"\" \"}\"_s >>= >> <= <=> ->* .* ... :: --",
        )
        .unwrap();
    assert_eq!(
        w.tokens.iter().map(|t| t.kind).collect::<Vec<_>>(),
        [
            k::NUMBER,
            k::CHARACTER,
            k::STRING,
            k::STRING,
            k::SHR_EQ,
            k::SHR,
            k::LE,
            k::SPACESHIP,
            k::ARROW_STAR,
            k::DOT_STAR,
            k::ELLIPSIS,
            k::SCOPE,
            k::DEC
        ]
    );
    assert_eq!(hal.gpu_parse_frontend_wave(&[]).unwrap().tu_count(), 0);
    let w = hal
        .gpu_parse_frontend(b"x<y && y>z; vector < int > v; Foo<A, (B > C)> obj;")
        .unwrap();
    assert_eq!(w.match_idx[1], u32::MAX);
    assert_eq!(w.match_idx[9], 11);
    assert_eq!(w.match_idx[15], 23);
    assert_eq!(w.match_idx[20], u32::MAX);
}

fn scan<M: GpuMonoid>(hal: &HybridBackend, f: impl Fn(usize) -> M) {
    let Some(e) = hal.vulkan_engine() else { return };
    let mut input = e.alloc_unified_buffer::<M>(65539).unwrap();
    let data: Vec<_> = (0..input.len()).map(f).collect();
    input.copy_from_slice(&data);
    let mut result = e.alloc_unified_buffer::<M>(input.len() + 1).unwrap();
    let last = result[input.len()];
    for exclusive in [false, true] {
        let want = if exclusive {
            cpu_exclusive_scan(&data).0
        } else {
            cpu_inclusive_scan(&data)
        };
        assert_eq!(
            hal.scan_unified(&input, &mut result, exclusive).unwrap(),
            WaveBackend::Vulkan
        );
        assert_eq!(input.as_slice(), data);
        assert_eq!(&result[..input.len()], want);
        assert_eq!(result[input.len()], last);
        assert!(hal.scan_unified(&result, &mut input, exclusive).is_err());
        let cpu = HybridBackend::cpu_only(ParallelCpuBackend::default());
        assert_eq!(
            cpu.scan_unified(&input, &mut result, exclusive).unwrap(),
            WaveBackend::Cpu
        );
        assert_eq!(&result[..input.len()], want);
    }
    for n in [0, 1, 255, 256, 257, 65537] {
        for exclusive in [false, true] {
            input.copy_from_slice(&data);
            let want = if exclusive {
                cpu_exclusive_scan(&data[..n]).0
            } else {
                cpu_inclusive_scan(&data[..n])
            };
            assert_eq!(
                hal.scan_unified_in_place(&mut input, n, exclusive).unwrap(),
                WaveBackend::Vulkan
            );
            assert_eq!(&input[..n], want);
            assert_eq!(&input[n..], &data[n..]);
            let cpu = HybridBackend::cpu_only(ParallelCpuBackend::default());
            input.copy_from_slice(&data);
            assert_eq!(
                cpu.scan_unified_in_place(&mut input, n, exclusive).unwrap(),
                WaveBackend::Cpu
            );
            assert_eq!(&input[..n], want);
        }
    }
}
fn d(i: usize) -> Dyck {
    match i % 5 {
        0 | 2 => Dyck::OPEN,
        1 | 3 => Dyck::CLOSE,
        _ => Dyck::IDENTITY,
    }
}
fn product(i: usize) -> ProductBicyclic {
    ProductBicyclic([d(i), d(i + 1), d(i + 2)])
}
fn affine(i: usize) -> AffineAlign {
    AffineAlign::field(1 << (i % 6), i as u32 % 67)
}
fn euler(i: usize) -> EulerMonoid {
    EulerMonoid::new((i as i32).wrapping_mul(318352367), !(i as u32))
}
#[test]
fn native_pod_prefix_scans_keep_tail_and_match_cpu() {
    let hal = select_backend();
    if !require_gpu(&hal) {
        return;
    }
    scan(&hal, d);
    scan(&hal, product);
    scan(&hal, affine);
    scan(&hal, euler);
}
fn measure<M: GpuMonoid>(hal: &HybridBackend, f: impl Fn(usize) -> M, label: &str) {
    let e = hal.vulkan_engine().unwrap();
    let mut input = e.alloc_unified_buffer::<M>(1 << 20).unwrap();
    let cpu = HybridBackend::cpu_only(ParallelCpuBackend::default());
    for bits in 12..=20 {
        let n = 1 << bits;
        let mut times = [[0u128; 7]; 2];
        let data: Vec<_> = (0..n).map(&f).collect();
        for (idx, b) in [hal, &cpu].iter().enumerate() {
            for j in 0..8 {
                input[..n].copy_from_slice(&data);
                let start = Instant::now();
                b.scan_unified_in_place(&mut input, n, false).unwrap();
                let ns = start.elapsed().as_nanos();
                if j > 0 {
                    times[idx][j - 1] = ns;
                }
            }
            times[idx].sort_unstable();
        }
        println!(
            "{label:<8} n={n:>8} GPU={}ns CPU={}ns",
            times[0][3], times[1][3]
        );
    }
}
#[test]
#[ignore = "Manual release calibration on GB10: median of seven warm runs"]
fn calibrate() {
    let hal = select_backend();
    assert!(require_gpu(&hal));
    measure(&hal, affine, "affine");
    measure(&hal, d, "dyck");
    measure(&hal, product, "product");
    measure(&hal, euler, "euler");
    let text=b"int f(int a, int b) { return (a + b * 2) >> 1; } kernel<T><<<grid, block>>>(a, b + c * d);\n".repeat(12000);
    let mut src = hal
        .vulkan_engine()
        .unwrap()
        .alloc_unified_buffer::<u8>(text.len())
        .unwrap();
    src.copy_from_slice(&text);
    let mut times = Vec::new();
    for _ in 0..8 {
        let out = hal.gpu_parse_frontend_zero_copy(&src).unwrap();
        assert_eq!(out.report.backend, WaveBackend::Vulkan);
        times.push(out.report);
    }
    let want = cpu_parse_frontend_wave(&[&text]).unwrap();
    same(&hal.gpu_parse_frontend_zero_copy(&src).unwrap(), &want);
    times.remove(0);
    times.sort_by_key(|r| r.compute_time);
    let report = times[3];
    times.sort_by_key(|r| r.wall_time);
    println!(
        "{} bytes, {} tokens, {} dispatches",
        report.source_bytes, report.token_count, report.gpu_dispatches
    );
    for (what, t) in [
        ("submit-fence", report.compute_time),
        ("wave", times[3].wall_time),
        ("CPU", want.report.wall_time),
    ] {
        println!(
            "{what} {t:?}: {:.2} MB/s {:.2} M tokens/s",
            report.source_bytes as f64 / t.as_secs_f64() / 1e6,
            report.token_count as f64 / t.as_secs_f64() / 1e6
        );
    }
}

#[test]
fn boundaries_and_long_mixed_punctuation() {
    let hal = select_backend();
    let mut all = String::new();
    for &(op, _) in gpucc_algebra::frontend::PUNCTUATORS {
        all.push_str(std::str::from_utf8(op).unwrap());
        all.push(' ');
    }
    all.push_str(gpucc_algebra::frontend::KEYWORDS);
    let mut input = Vec::new();
    for pad in [0, 1, 2, 127, 253, 254, 255, 256, 257, 510, 511, 512, 1023] {
        input.push(format!("{}{} a+++++b + ++y; x->*p; a<=>b; ++*p; x.*m; <::std::X> ; 3.14e+10; u8'a'; // ignored\n/*hidden*/ y;", " ".repeat(pad),all));
        input.push(format!(
            "{}{}",
            " ".repeat(pad),
            r#"R"X(\
(){} " // )X"_u; a\
b; std::vector<std::vector<int>> x; reinterpret_cast<T*>(p);"#
        ));
    }
    let tus: Vec<_> = input.iter().map(String::as_bytes).collect();
    let actual = hal.gpu_parse_frontend_wave(&tus).unwrap();
    let want = cpu_parse_frontend_wave(&tus).unwrap();
    same(&actual, &want);
    for (i, &(_, kind)) in gpucc_algebra::frontend::PUNCTUATORS.iter().enumerate() {
        assert_eq!(actual.tu(0).unwrap().tokens[i].kind, kind, "punct {i}");
    }
}

#[test]
fn deterministic_mixed_segments_and_invalid_input() {
    let hal = select_backend();
    let mut x = 0x2acf0846_u32;
    let atoms: &[&[u8]] = &[
        b"/",
        b"*",
        b"<",
        b"::",
        b"...",
        b"./",
        b">",
        b">>",
        b">>>",
        b"-",
        b"+",
        b"0",
        b"123'4",
        b" ",
        b"foo",
        b"x",
        b"A",
        b"true",
        b"!",
        b"#",
        b";",
        b"{",
        b"}",
        b"=>",
        b"=",
        b"%",
        b".3",
        b"/\\\n/",
        b"'x'",
        b"(B > C)",
        b"[1]",
        b"((",
        b"))",
        b"U\"y\"",
        b"\n",
        b"\"x\"_abc",
        b"R\"(x /*\\)\"",
        b"R\"foo(x)foo\"",
        b"//x\n",
        b"/*\"*/",
        b"+\r\n",
        b"\\\r\n",
        b"abc",
        b"a->*p",
        b"a<=b",
        b"+abc",
        b"kernel<<<g,b>>>(x)",
        b"A<B<C<(x>y)>>>",
        b" ? b : c;",
        b"*p=&a",
        b"static_cast<T>(z)",
    ];
    let mut input = Vec::new();
    for _ in 0..200 {
        let mut src = Vec::new();
        for _ in 0..90 {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            src.extend_from_slice(atoms[x as usize % atoms.len()]);
        }
        input.push(src);
    }
    let tus: Vec<_> = input.iter().map(Vec::as_slice).collect();
    let actual = hal.gpu_parse_frontend_wave(&tus).unwrap();
    let want = cpu_parse_frontend_wave(&tus).unwrap();
    for (i, src) in tus.iter().enumerate() {
        if actual.tu(i) != want.tu(i) {
            eprintln!("first mismatch TU {i} {:?}", String::from_utf8_lossy(src));
            break;
        }
    }
    same(&actual, &want);
}
