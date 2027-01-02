use gpucc_algebra::{
    AffineAlign, BicyclicDyck as Dyck, EulerMonoid, ParallelCpuBackend, ProductBicyclic,
    cpu_exclusive_scan, cpu_inclusive_scan,
};
use gpucc_hal::{
    GpuToken, HybridBackend, MemoryTransport, MemoryTransportPolicy, ParseWave, SelectionEnv,
    WaveBackend, select_backend, token_kind as k,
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
        if MemoryTransportPolicy::from_env().unwrap()
            == MemoryTransportPolicy::ForceStagedDeviceLocal
        {
            assert_eq!(
                hal.memory_transport(),
                Some(MemoryTransport::StagedDeviceLocal)
            );
        }
        if hal.memory_transport() == Some(MemoryTransport::ZeroCopyUma) {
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

// Cross-check every dense column and the per-TU ranges, then check independent
// goldens below: two implementations can agree and still get C++ spelling wrong.
fn checked_wave(hal: &HybridBackend, tus: &[&[u8]]) -> ParseWave {
    let gpu = require_gpu(hal);
    let w = hal.gpu_parse_frontend_wave(tus).unwrap();
    let bytes: usize = tus.iter().map(|t| t.len()).sum();
    assert_eq!(w.report.source_bytes, bytes);
    assert_eq!(w.report.backend, if gpu { WaveBackend::Vulkan } else { WaveBackend::Cpu });
    if gpu && bytes != 0 {
        assert_eq!(w.report.queue_submits, 1);
        assert!(w.report.gpu_dispatches > 0);
        assert!(hal.stats().gpu_dispatches >= w.report.gpu_dispatches);
    } else {
        assert_eq!(w.report.queue_submits, 0);
        assert_eq!(w.report.gpu_dispatches, 0);
    }
    same(&w, &cpu_parse_frontend_wave(tus).unwrap());
    println!("{} TUs: {:?}", tus.len(), w.report);
    w
}

#[test]
fn parse_limits_empty_dense_and_scratch_reuse() {
    let hal = select_backend();
    let empty = checked_wave(&hal, &[b"", b"", b""]);
    assert!(empty.tokens.is_empty());
    let trivia = checked_wave(&hal, &[b"/* only comment */"]);
    assert_eq!(trivia.report.token_count, 0);
    for n in [1, 256, 512, 65536, 65537] {
        let dense = vec![b';'; n];
        let spaces = vec![b' '; n];
        let tus: &[&[u8]] = &[
            b"", b"x", b"/* only comment */", &dense, b"", b"\\\n\\\r\n", &spaces,
            b"a+b", b"//", &dense, b"/", b"*", b"", b"\0",
        ];
        let w = checked_wave(&hal, tus);
        for (i, count) in [0, 1, 0, n, 0, 0, 0, 3, 0, n, 1, 1, 0, 1].into_iter().enumerate() {
            assert_eq!(w.tu(i).unwrap().tokens.len(), count, "n={n} TU {i}");
        }
        assert_eq!(w.tu(3), w.tu(9));
        assert_eq!(w.tu(13).unwrap().tokens[0].kind, k::UNKNOWN);
        assert!(w.tu(3).unwrap().tokens.iter().enumerate().all(|(i,t)|
            t.kind == b';' as u16 && t.offset == i as u32 && t.len == 1));
    }
}

#[test]
fn parse_tile_punct_splice_literal_and_tu_boundaries() {
    let hal = select_backend();
    let cases: &[(&[u8], u16, &[u8])] = &[
        (b"<<<", k::LAUNCH, b"<<<"), (b">>>", k::END_LAUNCH, b">>>"),
        (b"<<=", k::SHL_EQ, b"<<="), (b">>=", k::SHR_EQ, b">>="),
        (b"->*", k::ARROW_STAR, b"->*"), (b"...", k::ELLIPSIS, b"..."),
        (b"::", k::SCOPE, b"::"), (b"&&", k::AND, b"&&"), (b"||", k::OR, b"||"),
        (b"1'000'000", k::NUMBER, b"1'000'000"),
        (b"na\\\nme", k::IDENT, b"name"), (b"r\\\r\neturn", k::RETURN, b"return"),
        (b"-\\\r\n>*", k::ARROW_STAR, b"->*"),
        (b"R\"delim(\"}\\\n/*())delim\"", k::STRING, b"R\"delim(\"}\\\n/*())delim\""),
        (b">\\\n>", k::SHR, b">>"), (b">\\\r\n>\\\n>", k::END_LAUNCH, b">>>"),
    ];
    for boundary in [256, 512, 1024, 2048] {
        let mut inputs = vec![];
        let mut expected = vec![];
        for &(text, kind, logical) in cases {
            for split in 1..text.len() {
                let mut src = vec![b' '; boundary - split];
                src.extend_from_slice(text);
                expected.push((src.len() - text.len(), text, kind, logical));
                inputs.push(src);
            }
        }
        let tus: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let w = checked_wave(&hal, &tus);
        for (i, (start, text, kind, logical)) in expected.into_iter().enumerate() {
            let t = w.tu(i).unwrap().tokens;
            let hash = logical.iter().fold(0u32, |acc, &b| {
                acc.wrapping_mul(gpucc_algebra::PolyHashEndo64::DEFAULT_BASE as u32)
                    .wrapping_add(b as u32 + 1)
            });
            assert_eq!(t.len(), 1, "{boundary} split at {} in {text:?}: {t:?}", boundary - start);
            let flags = if kind == k::RETURN { GpuToken::KEYWORD } else { 0 };
            assert_eq!(t[0], GpuToken { offset: start as u32, len: text.len() as u32, kind, flags, sym_hash_lo: hash });
        }
    }
    // The same byte sequences split *between* TUs must not join. Compare
    // against parsing each part separately, including an intervening empty TU.
    let mut tus: Vec<&[u8]> = vec![b"/*", b"x", b"//", b"y", b"\\", b"\nz"];
    for &(text, _, _) in cases {
        for split in 1..text.len() {
            let (a,b) = text.split_at(split);
            tus.extend([a, b"", b]);
        }
    }
    let w = checked_wave(&hal, &tus);
    for (i, &src) in tus.iter().enumerate() {
        assert_eq!(w.tu(i), cpu_parse_frontend_wave(&[src]).unwrap().tu(0));
    }
}

#[test]
fn parse_spliced_template_adjacency_and_gt_runs() {
    let hal = select_backend();
    let w = checked_wave(&hal, &[
        b"f\\\n<x>()", b"f \\\n<x>()", b"f/**/\\\n<x>()", b"f\\\r\n<x>()",
        b"A<B>\\\n>\\\r\n>", b">\\\n >", b">/**/\\\n>", b">\\\n>\\\r\n>\\\n>\\\n>",
    ]);
    for (i, m) in [(0,3), (1,u32::MAX), (2,u32::MAX), (3,3)] {
        assert_eq!(w.tu(i).unwrap().match_idx[1], m, "TU {i}");
    }
    let t = w.tu(4).unwrap();
    assert_eq!(t.match_idx[1], 3);
    assert_eq!(t.tokens[4].kind, k::SHR);
    assert_eq!(t.tokens[4].len, 5);
    for i in [5,6] {
        assert_eq!(w.tu(i).unwrap().tokens.iter().map(|t| t.kind).collect::<Vec<_>>(), [k::GT, k::GT]);
    }
    assert_eq!(w.tu(7).unwrap().tokens.iter().map(|t| t.kind).collect::<Vec<_>>(), [k::END_LAUNCH, k::SHR]);
}

#[test]
fn parse_invalid_raw_delimiter_is_not_a_string_jump() {
    let hal = select_backend();
    let w = checked_wave(&hal, &[b"R\"d\0(\" x )d\0\""]);
    assert_eq!(w.tokens[0].len, 6);
}

#[test]
fn parse_nested_groups_relations_shifts_and_malformed_input() {
    let hal = select_backend();
    let nested = b"Foo<Bar<Baz<(1 > 0)>>, (1 << 3)>";
    let cast = b"static_cast<int*>(p) < q";
    let launch = b"kernel<T, (N >> 1)><<<grid, block>>>(a < b, c > d)";
    let long = format!("Foo<Bar<Baz<({}1 > 0)>>, (1 << 3)>", "a+".repeat(521));
    let bad = format!("{}([)]{}", "]".repeat(513), "(".repeat(513));
    let tus: &[&[u8]] = &[
        nested, cast, launch, long.as_bytes(), b"( [ ) ]", b"}", b"Foo<", b">>>", b"<<<",
        b"[]{}()", bad.as_bytes(), b"}", launch,
    ];
    let w = checked_wave(&hal, tus);
    let none = u32::MAX;
    for (i, pairs) in [
        (0, &[(1,19),(3,12),(5,11),(6,10),(14,18)][..]),
        (1, &[(1,4),(5,7)][..]),
        (2, &[(1,9),(4,8),(10,14),(15,23)][..]),
        (9, &[(0,1),(2,3),(4,5)][..]),
    ] {
        let t = w.tu(i).unwrap();
        for &(a,b) in pairs {
            assert_eq!(t.match_idx[a], b as u32, "TU {i} opener {a}");
            assert_eq!(t.match_idx[b], a as u32);
            assert_eq!(t.parent_open[a], t.parent_open[b]);
            assert_eq!(t.depth[a] + 1, t.depth[b]);
        }
        assert_eq!(t.match_idx.iter().filter(|&&m| m != none).count(), 2 * pairs.len());
    }
    let nested = w.tu(0).unwrap();
    assert_eq!(nested.tokens[8].kind, k::GT);
    assert_eq!(nested.tokens[16].kind, k::SHL);
    assert_eq!(w.tu(1).unwrap().match_idx[8], none);
    let cuda = w.tu(2).unwrap();
    assert_eq!(cuda.tokens[6].kind, k::SHR);
    assert_eq!(cuda.tokens[10].kind, k::LAUNCH);
    assert_eq!(cuda.tokens[14].kind, k::END_LAUNCH);
    assert_eq!((cuda.match_idx[17], cuda.match_idx[21]), (none, none));
    assert_eq!(w.tu(2), w.tu(12));
    let extended = w.tu(3).unwrap();
    assert!(extended.tokens.len() > 1024);
    for i in [1,3,5,6] {
        let j = nested.match_idx[i] + 1042;
        assert_eq!(extended.match_idx[i], j);
        assert_eq!(extended.match_idx[j as usize], i as u32);
    }
    for i in [4,5,6,7,8,10,11] {
        let t = w.tu(i).unwrap();
        assert!(t.match_idx.iter().all(|&m| m == none), "TU {i}");
        if i != 6 { // bare '<' can still be a comparison, not a forced template
            assert!(t.nodes.iter().all(|n| *n == gpucc_hal::GpuExprNode::EMPTY));
        }
    }
    same(&hal.gpu_parse_frontend_wave(tus).unwrap(), &w);
}

#[test]
fn parse_multi_tile_cartesian_associativity() {
    let hal = select_backend();
    let count = 769u32;
    let diff = format!("{}c", "a-".repeat(count as usize));
    let assign = format!("{}c", "a=".repeat(count as usize));
    let conditional = format!("{}z", "c?x:".repeat(count as usize));
    let w = checked_wave(&hal, &[
        b"a - b - c", b"a = b = c", b"c ? x : d ? y : z",
        diff.as_bytes(), assign.as_bytes(), conditional.as_bytes(),
    ]);
    let none = u32::MAX;
    for (i, n) in [(0,2),(3,count)] {
        let diff = w.tu(i).unwrap().nodes;
        let assign = w.tu(i+1).unwrap().nodes;
        let conditional = w.tu(i+2).unwrap().nodes;
        assert_eq!(diff.len(), (2*n+1) as usize);
        assert_eq!(assign.len(), diff.len());
        assert_eq!(conditional.len(), (4*n+1) as usize);
        for j in 0..n {
            let op = 2*j + 1;
            let d = diff[op as usize];
            let a = assign[op as usize];
            assert_eq!((d.left_child, d.right_child), (op.saturating_sub(2),op+1));
            assert_eq!(d.parent, if j+1 == n {none} else {op+2});
            assert_eq!((a.left_child, a.right_child), (op-1,if j+1 == n {op+1} else {op+2}));
            assert_eq!(a.parent, if j == 0 {none} else {op-2});
            let q = 4*j + 1;
            let cond = conditional[q as usize];
            let arms = conditional[(q+2) as usize];
            assert_eq!(cond.parent, if j == 0 {none} else {q-2});
            assert_eq!((cond.left_child, cond.right_child), (q-1,q+2));
            assert_eq!((arms.left_child, arms.right_child), (q+1, if j+1 == n {q+3} else {q+4}));
        }
    }
}

#[test]
fn parse_wave_is_clean_under_khronos_sync_validation() {
    if !require_gpu(&select_backend()) {
        return;
    }
    let tests = [
        "parse_limits_empty_dense_and_scratch_reuse",
        "parse_tile_punct_splice_literal_and_tu_boundaries",
        "parse_nested_groups_relations_shifts_and_malformed_input",
        "parse_multi_tile_cartesian_associativity",
    ];
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(tests)
        .args(["--exact", "--nocapture", "--test-threads=1"])
        .env("VK_INSTANCE_LAYERS", "VK_LAYER_KHRONOS_validation")
        .env("VK_LAYER_VALIDATE_SYNC", "1")
        .env("VK_LAYER_REPORT_FLAGS", "info,warn,perf,error")
        .output()
        .expect("spawn parse validation child");
    let text = format!("{}\n{}", String::from_utf8_lossy(&output.stdout), String::from_utf8_lossy(&output.stderr));
    assert!(output.status.success() && text.contains(&format!("test result: ok. {} passed", tests.len())), "{text}");
    assert!(text.contains("backend: Vulkan"), "no Vulkan dispatches: {text}");
    if !text.contains("Current Validation Enabled") && std::env::var_os("VK_LAYER_PATH").is_none() {
        eprintln!("SKIP: no VK_LAYER_KHRONOS_validation installed");
        return;
    }
    assert!(text.contains("- Synchronization"), "sync validation did not run: {text}");
    for finding in ["Validation Error", "Validation Warning", "Validation Performance Warning", "VUID-", "SYNC-HAZARD"] {
        assert!(!text.contains(finding), "{text}");
    }
    println!("Parse: Khronos core + synchronization validation active, 0 errors, 0 warnings");
}

#[test]
fn parse_mixed_bytes_at_edges() {
    let hal = select_backend();
    let mut seed = 182728238u32;
    let atoms: &[&[u8]] = &[
        b"...", b".", b".3", b"1'000'000", b"....", b"->*", b"*=", b".", b"R\"tag(\\\n\")tag\"", b"u8R", b"U", b"'", b"\"", b"'1'", b"'x'", b"x", b"\xc2\xb5", b"\xff", b"\0", b"\\", b"\t", b"\n", b"\\\r\n", b"\\\n", b"123", b"<", b">", b"<<<", b">>>", b"&&", b"<<<g,b>>>", b"[]", b"/", b"*", b"*/", b"/*", b"/**/", b" ", b"#", b"%:%:", b"::", b"=", b":::", b"==", b"+=", b"/", b"//", b" : ", b"<:", b"<%", b"%>", b"a", b"$", b"0", b";", b"(T > U)", b"foo\\\n<a>", b";", b"(" ,b")", b"[", b"]", b"{", b"}", b"<<", b"..", b"?!", b"1'2", b"+", b"-", b"R", b"LL", b"L", b" .", b"R\"", b"x", b"/**", b"*/", b"\\\r\n", b"1e-", b"3.", b"//\n", b":>", b"b", b"\\\n", b"%:", b"->", b".**", b".*", b"..", b"1", b"00",
    ];
    for batch in 0..8 {
        let mut inputs = Vec::new();
        for _ in 0..64 {
            let mut tu = vec![b' '; 234];
            for _ in 0..40 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                tu.extend_from_slice(atoms[seed as usize % atoms.len()]);
            }
            inputs.push(tu);
        }
        let tus: Vec<_> = inputs.iter().map(Vec::as_slice).collect();
        let actual = hal.gpu_parse_frontend_wave(&tus).unwrap();
        let expected = cpu_parse_frontend_wave(&tus).unwrap();
        for (i,src) in tus.iter().enumerate() {
            if actual.tu(i) != expected.tu(i) {
                eprintln!("first mismatch batch {batch} TU {i} {:?}", &src[234..]);
                eprintln!("actual {:?} expected {:?}", actual.tu(i).unwrap().tokens, expected.tu(i).unwrap().tokens);
                break;
            }
        }
        same(&actual, &expected);
    }
}
