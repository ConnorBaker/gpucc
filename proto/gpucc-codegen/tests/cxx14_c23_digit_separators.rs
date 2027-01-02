//! C23 and C++ digit separators survive preprocessing and lower identically to plain digits.

mod common;
use crate::common::compile_to_target;
use gpucc_algebra::{ParallelCpuBackend, SequentialBackend};
use gpucc_fe::lexer::{TokKind, lex_source};
use gpucc_ir::TargetArch;

#[test]
fn macro_expansion_preserves_pp_numbers_and_adjacent_characters() {
    use gpucc_preproc::{LangMode, PreprocConfig, PreprocTarget, Preprocessor};
    use std::path::Path;
    let src = r#"
        #define COUNT 1'000
        #define ADD(x, y) ((x) + (y))
        #define MASK 0xDEAD'BEEFu
        #if COUNT != 1000
        #error wrong separated integer value
        #endif
        unsigned f() { return ADD(COUNT, u8'0') & MASK; } // 1'000 don't }
        double g() { return ADD(1.5e+1'0, /* 1'000 don't } */ 0x1.f'fp-1'0f); }
    "#;
    let cfg = PreprocConfig::new(PreprocTarget::host_linux(), LangMode::Cxx17).with_nostdinc(true);
    let pp = Preprocessor::with_new_cache(cfg);
    let file = "expanded.cpp";
    let text = pp.preprocess_str(src, Path::new(file)).unwrap().text;
    let t = lex_source(&text, &SequentialBackend);
    let literals: Vec<_> = (0..t.len())
        .filter(|&i| {
            matches!(
                t.kinds[i],
                TokKind::IntLit | TokKind::FloatLit | TokKind::CharLit
            )
        })
        .map(|i| t.text(&text, i))
        .collect();
    assert_eq!(
        literals,
        [
            "1'000",
            "u8'0'",
            "0xDEAD'BEEFu",
            "1.5e+1'0",
            "0x1.f'fp-1'0f"
        ]
    );
    let plain = "unsigned f() { return ((1000) + (u8'0')) & 0xDEADBEEFu; }
                 double g() { return ((1.5e+10) + (0x1.ffp-10f)); }";
    let compile =
        |s: &str| compile_to_target(&[(file, s)], TargetArch::X86_64, &SequentialBackend).unwrap();
    assert_eq!(compile(&text), compile(plain));
}

#[test]
fn c23_and_cuda_cxx17_emit_identical_artifacts_to_plain_digits() {
    let c = r#"
        unsigned mask(unsigned x) { return x & (0x0000'FFFFu + 0b1010'0101 + 0'755); }
        double ns(double ms) { return ms * 1'000'000.0 + .1'25 + 0x1.8'0p+1'0; }
    "#;
    // CUDA 13.5 cuda/__cmath/ilog.h and cuda/__event/timed_event.h;
    // CUTLASS 4.8.1 cutlass/detail/sm100_tmem_helper.hpp.
    let cxx = r#"
        using uint32_t = unsigned int;
        constexpr uint32_t TmemColMask = 0x0000'FFFF;
        static_assert(TmemColMask == 65535, "mask");
        unsigned ilog(unsigned x) {
            unsigned powers[] = {1'000, 10'000, 100'000};
            return powers[x] & TmemColMask;
        }
        double ns(double ms) { return ms * 1'000'000.0; }
    "#;
    let cuda = r#"
        using uint32_t = unsigned int;
        constexpr uint32_t TmemColMask = 0x0000'FFFF;
        extern "C" __global__ void convert(uint32_t *out, double *ns, double ms) {
            out[0] = (1'000 + 10'000 + 100'000) & TmemColMask;
            ns[0] = ms * 1'000'000.0;
        }
    "#;
    for (file, src, target) in [
        ("literals.c", c, TargetArch::AArch64),
        ("ilog.cpp", cxx, TargetArch::X86_64),
        ("timed_event.cu", cuda, TargetArch::Ptx),
    ] {
        let plain = src.replace('\'', "");
        let expected = compile_to_target(&[(file, &plain)], target, &SequentialBackend).unwrap();
        let actual =
            compile_to_target(&[(file, src)], target, &ParallelCpuBackend::with_threads(4))
                .unwrap_or_else(|e| panic!("{file}: {e}"));
        if target == TargetArch::Ptx {
            assert!(
                std::str::from_utf8(&actual)
                    .unwrap()
                    .contains(".entry convert")
            );
        } else {
            assert!(actual.starts_with(b"\x7fELF"));
        }
        assert_eq!(actual, expected, "{file}");
    }
}
