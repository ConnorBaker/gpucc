// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-room compiler builtin resource-header verification (`builtin_headers.rs`).

use std::path::Path;

use gpucc_preproc::{
    BUILTIN_HEADER_NAMES, BUILTIN_RESOURCE_DIR, LangMode, PreprocConfig, PreprocTarget,
    Preprocessor, SearchDirKind, lookup_builtin_header,
};

fn isolated_preproc(target: PreprocTarget, lang: LangMode) -> Preprocessor {
    Preprocessor::with_new_cache(PreprocConfig::new(target, lang).with_nostdlibinc())
}

#[test]
fn all_11_clean_room_builtin_headers_exist_and_carry_spdx_license() {
    assert_eq!(BUILTIN_HEADER_NAMES.len(), 11);
    for &name in BUILTIN_HEADER_NAMES {
        let bytes = lookup_builtin_header(name)
            .unwrap_or_else(|| panic!("missing builtin header `{name}`"));
        let text = std::str::from_utf8(bytes).expect("valid UTF-8 header");
        assert!(
            text.contains("SPDX-License-Identifier: MIT OR Apache-2.0"),
            "missing clean-room SPDX header in `{name}`"
        );
    }
}

#[test]
fn freestanding_c_core_headers_resolve_without_host_usr_include() {
    for (target, expected_char_min) in [
        (PreprocTarget::AArch64Linux, "int cmin = 0;"),
        (PreprocTarget::X86_64Linux, "int cmin = (-0x7f - 1);"),
    ] {
        let pp = isolated_preproc(target, LangMode::C11);
        let src = r#"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdarg.h>
#include <limits.h>
#include <float.h>

#if !__has_include(<stddef.h>) || !__has_include(<arm_neon.h>) || !__has_include(<immintrin.h>)
#error "builtin resource headers must be visible to __has_include"
#endif

#if !__has_attribute(vector_size) || !__has_builtin(__builtin_shufflevector)
#error "SIMD vector_size attribute and shufflevector builtin must be advertised"
#endif

size_t sz = sizeof(max_align_t);
ptrdiff_t pd = 0;
uint64_t u64_max = UINT64_MAX;
int32_t i32_c = INT32_C(42);
bool flag = true;
int cbits = CHAR_BIT;
int cmin = CHAR_MIN;
int flt_mant = FLT_MANT_DIG;
int dbl_mant = DBL_MANT_DIG;
va_list ap_global;
"#;
        let out = pp.preprocess_str(src, Path::new("freestanding_core.c")).unwrap();
        assert!(out.text.contains("typedef long unsigned int size_t;"), "{}", out.text);
        assert!(out.text.contains("typedef long int ptrdiff_t;"), "{}", out.text);
        assert!(out.text.contains("uint64_t u64_max = 0xffffffffffffffffUL;"), "{}", out.text);
        assert!(out.text.contains("_Bool flag = 1;"), "{}", out.text);
        assert!(out.text.contains("int cbits = 8;"), "{}", out.text);
        assert!(out.text.contains(expected_char_min), "got:\n{}", out.text);
        assert!(out.text.contains("int flt_mant = 24;"), "{}", out.text);
        assert!(out.text.contains("int dbl_mant = 53;"), "{}", out.text);
        assert!(
            out.includes
                .iter()
                .all(|inc| inc.is_system && inc.path.starts_with(BUILTIN_RESOURCE_DIR)),
            "all includes must resolve purely from virtual builtin tier: {:?}",
            out.includes
        );
    }
}

#[test]
fn glibc_partial_need_size_t_then_full_stddef_and_stdarg_work() {
    let pp = isolated_preproc(PreprocTarget::AArch64Linux, LangMode::C11);
    let src = r#"
#define __need_size_t
#define __need_NULL
#include <stddef.h>

#ifdef offsetof
#error "partial __need_size_t inclusion must not prematurely define offsetof"
#endif

#define __need___va_list
#include <stdarg.h>
#ifdef va_start
#error "partial __need___va_list inclusion must not prematurely define va_start"
#endif

#include <stddef.h>
#include <stdarg.h>

#ifndef offsetof
#error "subsequent full <stddef.h> inclusion must define offsetof"
#endif
#ifndef va_start
#error "subsequent full <stdarg.h> inclusion must define va_start"
#endif

size_t n = 0;
ptrdiff_t d = 0;
void *p = NULL;
va_list ap;
"#;
    let out = pp.preprocess_str(src, Path::new("partial_stddef.c")).unwrap();
    assert!(out.text.contains("size_t n = 0;"), "{}", out.text);
    assert!(out.text.contains("ptrdiff_t d = 0;"), "{}", out.text);
    assert!(out.text.contains("void *p = ((void *)0);"), "{}", out.text);
    assert!(out.text.contains("va_list ap;"), "{}", out.text);
}

#[test]
fn arm_neon_and_x86_sse_immintrin_headers_preprocess_cleanly_without_gcc_headers() {
    // 1. AArch64 NEON
    let pp_arm = isolated_preproc(PreprocTarget::AArch64Linux, LangMode::C11);
    let neon_src = r#"
#ifndef __ARM_NEON
#error "__ARM_NEON must be predefined on AArch64Linux"
#endif
#include <arm_neon.h>

float test_neon(const float *p) {
    float32x4_t v = vld1q_f32(p);
    float32x4_t two = vdupq_n_f32(2.0f);
    float32x4_t r = vfmaq_f32(two, v, two);
    r = vsetq_lane_f32(9.0f, r, 3);
    return vgetq_lane_f32(r, 0) + vaddvq_f32(r);
}
"#;
    let out_arm = pp_arm.preprocess_str(neon_src, Path::new("neon.c")).unwrap();
    assert!(out_arm.text.contains("float32x4_t"), "{}", out_arm.text);
    assert!(out_arm.text.contains("__gpucc_v128_fma"), "{}", out_arm.text);
    assert!(out_arm.text.contains("__gpucc_v128_set_lane"), "{}", out_arm.text);

    // 2. x86-64 SSE / SSE2 / SSE4.1 / FMA (`<immintrin.h>`)
    let pp_x86 = isolated_preproc(PreprocTarget::X86_64Linux, LangMode::C11);
    let sse_src = r#"
#if !defined(__SSE__) || !defined(__SSE2__) || !defined(__SSE4_1__)
#error "__SSE__, __SSE2__, and __SSE4_1__ must be predefined on X86_64Linux"
#endif
#include <immintrin.h>

float test_sse(const float *p) {
    __m128 a = _mm_loadu_ps(p);
    __m128 b = _mm_set1_ps(3.0f);
    __m128 m = _mm_cmpgt_ps(a, b);
    __m128 r = _mm_blendv_ps(b, a, m);
    r = _mm_shuffle_ps(r, b, _MM_SHUFFLE(3, 2, 1, 0));
    return _mm_cvtss_f32(r);
}
"#;
    let out_x86 = pp_x86.preprocess_str(sse_src, Path::new("sse.c")).unwrap();
    assert!(out_x86.text.contains("__m128"), "{}", out_x86.text);
    assert!(out_x86.text.contains("__gpucc_v128_blendv_ps"), "{}", out_x86.text);
    assert!(out_x86.text.contains("__gpucc_v128_shuffle_ps"), "{}", out_x86.text);

    // 3. `-nobuiltininc` omits `BuiltinResource`.
    let cfg_no_bi = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11)
        .with_nostdlibinc()
        .with_nobuiltininc(true);
    assert!(
        cfg_no_bi
            .build_search_table()
            .iter()
            .all(|e| e.kind != SearchDirKind::BuiltinResource)
    );
    let pp_no_bi = Preprocessor::with_new_cache(cfg_no_bi);
    assert!(pp_no_bi.preprocess_str("#include <arm_neon.h>\n", Path::new("x.c")).is_err());
}

#[test]
fn redteam_limits_h_three_hop_gcc_to_glibc_include_next_and_freestanding_driver_bridge() {
    use std::sync::Arc;
    use gpucc_driver::parse_cli;
    use gpucc_preproc::HeaderCache;

    // 1. Simulate the exact Linux 3-tier `<limits.h>` chain (`BuiltinResource/limits.h` ->
    //    `/mock_gcc/include/limits.h` -> `/mock_usr/include/limits.h`) in virtual VFS so this
    //    runs deterministically even inside `GPUCC_PURE_SANDBOX=1`!
    let cache = Arc::new(HeaderCache::new());
    cache.insert_virtual_file(
        "/mock_gcc/include/limits.h",
        b"#ifndef _GCC_LIMITS_H_\n\
          #define _GCC_LIMITS_H_\n\
          #define _GCC_NEXT_LIMITS_H\n\
          #include_next <limits.h>\n\
          #undef _GCC_NEXT_LIMITS_H\n\
          #else\n\
          #ifdef _GCC_NEXT_LIMITS_H\n\
          #include_next <limits.h>\n\
          #endif\n\
          #endif\n",
    );
    cache.insert_virtual_file(
        "/mock_usr/include/limits.h",
        b"#ifndef _LIBC_LIMITS_H_\n\
          #define _LIBC_LIMITS_H_ 1\n\
          #define MOCK_POSIX_PATH_MAX 4096\n\
          #endif\n\
          #if defined __GNUC__ && !defined _GCC_LIMITS_H_\n\
          #include_next <limits.h>\n\
          #endif\n",
    );

    let mut cfg = PreprocConfig::new(PreprocTarget::AArch64Linux, LangMode::C11);
    cfg.builtin_system_dirs = vec![
        "/mock_gcc/include".into(),
        "/mock_usr/include".into(),
    ];
    let pp = Preprocessor::new(cfg, Arc::clone(&cache));
    let out = pp
        .preprocess_str(
            "#include <limits.h>\nint pmax = MOCK_POSIX_PATH_MAX;\nint imax = INT_MAX;\nint cbit = CHAR_BIT;\n",
            Path::new("hosted_limits.c"),
        )
        .expect("3-tier limits.h chain must reach glibc limits.h");
    assert!(out.text.contains("int pmax = 4096;"), "{}", out.text);
    assert!(out.text.contains("int imax = 0x7fffffff;"), "{}", out.text);
    assert!(out.text.contains("int cbit = 8;"), "{}", out.text);

    // 2. Also verify reverse order (`-isystem /mock_usr/include` before `BuiltinResource`)
    //    never infinitely recurses and still resolves both `MOCK_POSIX_PATH_MAX` and `INT_MAX`!
    let cfg_rev = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
        .with_nostdlibinc()
        .add_isystem("/mock_usr/include");
    let pp_rev = Preprocessor::new(cfg_rev, Arc::clone(&cache));
    let out_rev = pp_rev
        .preprocess_str(
            "#include <limits.h>\nint pmax = MOCK_POSIX_PATH_MAX;\nint imax = INT_MAX;\n",
            Path::new("rev_limits.c"),
        )
        .expect("reverse -isystem glibc -> builtin limits.h chain must succeed");
    assert!(out_rev.text.contains("int pmax = 4096;"), "{}", out_rev.text);
    assert!(out_rev.text.contains("int imax = 0x7fffffff;"), "{}", out_rev.text);

    // 3. `--freestanding` via `PreprocConfig::from_driver_command` keeps `BuiltinResource`
    //    while dropping host `BuiltinSystem` (`/usr/include`)!
    let parsed = parse_cli(&[
        "--freestanding".to_string(),
        "-c".to_string(),
        "kern.c".to_string(),
    ])
    .unwrap();
    let fs_cfg = PreprocConfig::from_driver_command(
        &parsed,
        PreprocTarget::AArch64Linux,
        LangMode::C11,
    );
    let fs_table = fs_cfg.build_search_table();
    assert!(fs_table.iter().any(|e| e.kind == SearchDirKind::BuiltinResource));
    assert!(fs_table.iter().all(|e| e.kind != SearchDirKind::BuiltinSystem));

    // 4. `with_nostdinc(true).add_isystem(BUILTIN_RESOURCE_DIR)` enables ONLY builtin headers!
    let hermetic_nostdinc = PreprocConfig::new(PreprocTarget::X86_64Linux, LangMode::C11)
        .with_nostdinc(true)
        .add_isystem(BUILTIN_RESOURCE_DIR);
    let pp_hermetic = Preprocessor::with_new_cache(hermetic_nostdinc);
    let out_herm = pp_hermetic
        .preprocess_str(
            "#include <stdint.h>\n#include <limits.h>\n#include <stddef.h>\n\
             #include <stdbool.h>\n#include <float.h>\n#include <stdarg.h>\n\
             #include <immintrin.h>\n\
             uint64_t x = UINT64_MAX;\n",
            Path::new("hermetic_all.c"),
        )
        .expect("hermetic nostdinc + BUILTIN_RESOURCE_DIR must preprocess all builtin headers");
    assert!(out_herm.text.contains("uint64_t x = 0xffffffffffffffffUL;"), "{}", out_herm.text);
    // Ensure `<xmmintrin.h>` bitwise float ops cast through integer vector `__gpucc_xmm_v4si` (valid GNU C).
    assert!(out_herm.text.contains("(__gpucc_xmm_v4si)"), "{}", out_herm.text);
}

#[test]
fn neon_table_lookup_and_permutations_in_gnu_c11_and_cxx17() {
    let src = r#"
#include <arm_neon.h>
#include <arm_neon.h>
void ucx_store(void *raddr, uint64x2_t data, uint8x16_t table) {
    *(uint8x16_t *)raddr = vqtbl1q_u8((uint8x16_t)data, table);
}
int64x2_t extract_s(int64x2_t a, int64x2_t b) { return vextq_s64(a, b, 1); }
uint64x2_t extract_u(uint64x2_t a, uint64x2_t b) { return vextq_u64(a, b, 1); }
"#;
    for (lang, file) in [(LangMode::C11, "neon.c"), (LangMode::Cxx17, "neon.cpp")] {
        let pp = isolated_preproc(PreprocTarget::AArch64Linux, lang);
        let out = pp.preprocess_str(src, Path::new(file)).unwrap();
        assert!(out.warnings.is_empty(), "{:?}", out.warnings);
        assert!(!out.macros.keys().any(|k| k.starts_with("__GPUCC_NEON_")));
        assert!(out.text.contains("vqtbl1q_u8((uint8x16_t)data, table)"));
        for ty in ["int64x2_t", "uint64x2_t"] {
            let ext = format!("__gpucc_v128_ext_bytes(({ty})(a), ({ty})(b), (1) * 8)");
            assert!(out.text.contains(&ext), "missing {ext}");
        }

        // Use the expanded definitions, not the macro invocations in the raw header.
        let mut defs = std::collections::HashMap::new();
        for line in out.text.lines() {
            if let Some(sig) = line.strip_prefix("static __inline__ ") {
                let name = sig
                    .split_once('(')
                    .unwrap()
                    .0
                    .split_whitespace()
                    .last()
                    .unwrap();
                assert!(defs.insert(name, sig).is_none(), "duplicate {name}");
            }
        }
        // ACLE: Q-table indices are unsigned even for signed tables. Only
        // legacy D-table intrinsics take the same index type as the table.
        for (suffix, d, q) in [
            ("u8", "uint8x8_t", "uint8x16_t"),
            ("s8", "int8x8_t", "int8x16_t"),
        ] {
            for (tbl, tbx, dst, table, idx) in [
                ("vqtbl1q", "vqtbx1q", q, q, "uint8x16_t"),
                ("vqtbl1", "vqtbx1", d, q, "uint8x8_t"),
                ("vtbl1", "vtbx1", d, d, d),
            ] {
                for (prefix, args) in [(tbl, vec![table, idx]), (tbx, vec![dst, table, idx])] {
                    let name = format!("{prefix}_{suffix}");
                    let (ret, rest) = defs[name.as_str()].split_once('(').unwrap();
                    assert_eq!(ret, format!("{dst} {name}"));
                    let params: Vec<_> = rest
                        .split_once(')')
                        .unwrap()
                        .0
                        .split(',')
                        .map(|arg| arg.split_whitespace().next().unwrap())
                        .collect();
                    assert_eq!(params, args, "{name}");
                }
            }
            assert!(defs.contains_key(format!("vcntq_{suffix}").as_str()));
        }
        for suffix in ["u8", "s8", "u16", "s16", "u32", "s32", "f32"] {
            assert!(defs.contains_key(format!("vpaddq_{suffix}").as_str()));
            if suffix != "f32" {
                assert!(defs.contains_key(format!("vpaddlq_{suffix}").as_str()));
            }
        }

        // ACLE lane maps, with the second input numbered starting at `lanes`.
        let check = |name: String, expected: Vec<usize>| {
            let def = defs[name.as_str()];
            let (_, args) = def.split_once("__builtin_shufflevector(").unwrap();
            let mask: Vec<usize> = args
                .split_once(')')
                .unwrap()
                .0
                .split(',')
                .skip(2)
                .map(|s| s.trim().parse().unwrap())
                .collect();
            assert_eq!(mask, expected, "{name}");
        };
        for suffix in ["u8", "s8", "u16", "s16", "u32", "s32", "u64", "f32"] {
            let bits = suffix[1..].parse::<usize>().unwrap();
            let lanes = 128 / bits;
            for block in [16, 32, 64] {
                if bits < block {
                    check(
                        format!("vrev{block}q_{suffix}"),
                        (0..lanes).map(|i| i ^ (block / bits - 1)).collect(),
                    );
                }
            }
            if suffix.starts_with('s') {
                continue;
            }
            for half in 0..2 {
                let part = half + 1;
                check(
                    format!("vzip{part}q_{suffix}"),
                    (0..lanes)
                        .map(|i| lanes * (i % 2) + half * lanes / 2 + i / 2)
                        .collect(),
                );
                check(
                    format!("vuzp{part}q_{suffix}"),
                    (0..lanes).map(|i| 2 * i + half).collect(),
                );
                if bits < 64 {
                    check(
                        format!("vtrn{part}q_{suffix}"),
                        (0..lanes)
                            .map(|i| lanes * (i % 2) + (i & !1) + half)
                            .collect(),
                    );
                }
            }
        }
    }
}

#[test]
fn neon_extract_scales_and_checks_lane_immediates() {
    for (lang, file) in [(LangMode::C11, "ext.c"), (LangMode::Cxx17, "ext.cpp")] {
        let pp = isolated_preproc(PreprocTarget::AArch64Linux, lang);
        let mut src = String::from("#include <arm_neon.h>\n");
        let mut cases = Vec::new();
        for suffix in [
            "u8", "s8", "u16", "s16", "u32", "s32", "f32", "u64", "s64", "f64",
        ] {
            let bytes = suffix[1..].parse::<usize>().unwrap() / 8;
            // Include the first invalid immediate: the byte-extract builtin
            // accepts 16, so the header itself must reject that offset.
            for k in 0..=16 / bytes {
                src.push_str(&format!("vextq_{suffix}(first(), second(), {k});\n"));
                cases.push((suffix, bytes, k));
            }
        }
        let out = pp.preprocess_str(&src, Path::new(file)).unwrap();
        let calls = out.text.lines().filter(|line| line.contains("first()"));
        assert_eq!(calls.clone().count(), cases.len());
        for ((suffix, bytes, k), call) in cases.into_iter().zip(calls) {
            let check = format!("(unsigned long)({k}) < 16 / ({bytes}) ? 1 : -1");
            assert!(call.contains(&check), "vextq_{suffix}: {call}");
            let extract = call.split_once("__gpucc_v128_ext_bytes(").unwrap().1;
            assert!(extract.contains(&format!("({k}) * {bytes})")), "{call}");
            assert_eq!(call.matches("first()").count(), 1);
            assert_eq!(call.matches("second()").count(), 1);
            assert!(extract.find("first()").unwrap() < extract.find("second()").unwrap());
        }
    }
}

#[test]
fn neon_portable_byte_operations_and_widening_at_lane_extremes() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    if std::env::var_os("GPUCC_PURE_SANDBOX").is_some() {
        return;
    }
    for (lang, compiler, std, file) in [
        (LangMode::C11, "gcc", "-std=c11", "lanes.c"),
        (LangMode::Cxx17, "g++", "-std=c++17", "lanes.cpp"),
    ] {
        if Command::new(compiler).arg("--version").output().is_err() {
            continue;
        }
        let pp = isolated_preproc(PreprocTarget::AArch64Linux, lang);
        let out = pp
            .preprocess_str("#include <arm_neon.h>\n", Path::new(file))
            .unwrap();
        // Compile the actual portable definitions, not a Rust reimplementation.
        // Only the two gpucc-specific splats need host substitutes.
        let mut parts = out.text.split("static __inline__ ");
        let mut src = parts.next().unwrap().to_string();
        src.push_str(
            r#"
#define vdupq_n_u8(x) ((uint8x16_t){0} + (uint8_t)(x))
#define vdupq_n_u32(x) ((uint32x4_t){0} + (uint32_t)(x))
"#,
        );
        for def in parts {
            let name = def.split_whitespace().nth(1).unwrap();
            if [
                "__gpucc_neon_tbx",
                "vqtbl",
                "vqtbx",
                "vtbl",
                "vtbx",
                "vcntq_",
                "vpaddlq_",
            ]
            .iter()
            .any(|prefix| name.starts_with(prefix))
            {
                src.push_str("static __inline__ ");
                src.push_str(def);
            }
        }
        src.push_str(r#"
int main(void) {
    int8x16_t t = {-1, -128, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14};
    uint8x16_t idx = {0, 15, 16, 128, 255};
    int8x16_t tbl = vqtbl1q_s8(t, idx), tbx = vqtbx1q_s8(t, t, idx);
    if (tbl[0] != -1 || tbl[1] != 14 || tbl[2] || tbl[3] || tbl[4]) return 1;
    if (tbx[1] != 14 || tbx[2] != 1 || tbx[3] != 2 || tbx[4] != 3) return 2;
    int8x8_t d, indices;
    uint8x8_t unsigned_indices;
    int8_t i[8] = {0, 7, 8, 15, 16, -128, -2, -1};
    __builtin_memcpy(&d, &t, 8);
    __builtin_memcpy(&indices, i, 8);
    __builtin_memcpy(&unsigned_indices, i, 8);
    int8x8_t a = vtbl1_s8(d, indices), b = vtbx1_s8(d, d, indices);
    int8x8_t c = vqtbl1_s8(t, unsigned_indices), e = vqtbx1_s8(d, t, unsigned_indices);
    for (int j = 0; j < 8; ++j) {
        unsigned k = (uint8_t)i[j];
        if (((uint8_t*)&a)[j] != (uint8_t)(k < 8 ? t[k] : 0) ||
            ((uint8_t*)&b)[j] != (uint8_t)(k < 8 ? t[k] : t[j])) return 3;
        if (((uint8_t*)&c)[j] != (uint8_t)(k < 16 ? t[k] : 0) ||
            ((uint8_t*)&e)[j] != (uint8_t)(k < 16 ? t[k] : t[j])) return 4;
    }
    if (vcntq_s8(t)[0] != 8 || vcntq_s8(t)[1] != 1 || vcntq_u8(idx)[4] != 8) return 5;
    if (vpaddlq_s8(t)[0] != -129 || vpaddlq_u8((uint8x16_t)t)[0] != 383) return 6;
    int16x8_t h = {-32768, -32768, -1, -1};
    if (vpaddlq_s16(h)[0] != -65536 || vpaddlq_u16((uint16x8_t)h)[1] != 131070) return 7;
    int32x4_t w = {-2147483647-1, -2147483647-1, -1, -1};
    if (vpaddlq_s32(w)[0] != -4294967296LL || vpaddlq_u32((uint32x4_t)w)[1] != 8589934590ULL) return 8;
    return 0;
}
"#);
        let dir =
            Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("neon-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let exe = dir.join("lanes");
        let mut child = Command::new(compiler)
            .args([
                std,
                "-O2",
                "-Werror",
                "-x",
                if lang.is_cxx() { "c++" } else { "c" },
                "-",
                "-o",
            ])
            .arg(&exe)
            .stdin(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(src.as_bytes())
            .unwrap();
        assert!(child.wait().unwrap().success(), "{compiler}");
        let status = Command::new(exe).status().unwrap();
        std::fs::remove_dir_all(dir).unwrap();
        assert!(status.success(), "{compiler}: {status}");
    }
}
