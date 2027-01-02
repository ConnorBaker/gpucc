// SPDX-License-Identifier: MIT OR Apache-2.0
//! Clean-Room Compiler Builtin Resource Headers (`builtin_headers.rs`).
//!
//! Authored 100% clean-room from ISO C11/C17, LP64 Linux ABI, ARM ACLE (`<arm_neon.h>`),
//! and Intel SSE/SSE2/SSE4.1/FMA ISA specifications with zero copied GCC/Clang header text.
//!
//! Provides self-contained compiler resource headers resolved from the virtual builtin tier
//! (`/__gpucc_builtin__/include`) without requiring `/usr/lib/gcc/.../include`:
//! - C freestanding core: `<stddef.h>`, `<stdint.h>`, `<stdbool.h>`, `<stdarg.h>`, `<limits.h>`, `<float.h>`, `<complex.h>`
//! - ARM64 NEON SIMD: `<arm_neon.h>`
//! - x86-64 SSE / SSE2 / SSE4.1 / FMA SIMD: `<xmmintrin.h>`, `<emmintrin.h>`, `<smmintrin.h>`, `<immintrin.h>`

use std::path::Path;

/// Virtual directory path representing `gpucc`'s compiler builtin resource-header tier.
pub const BUILTIN_RESOURCE_DIR: &str = "/__gpucc_builtin__/include";

/// Canonical names of all clean-room compiler resource headers bundled with `gpucc-preproc`.
pub const BUILTIN_HEADER_NAMES: &[&str] = &[
    "stddef.h",
    "stdint.h",
    "stdbool.h",
    "stdarg.h",
    "limits.h",
    "float.h",
    "complex.h",
    "arm_neon.h",
    "xmmintrin.h",
    "emmintrin.h",
    "smmintrin.h",
    "immintrin.h",
];

/// Look up a clean-room compiler resource header by its relative include name (e.g. `"arm_neon.h"`).
pub fn lookup_builtin_header(name: &str) -> Option<&'static [u8]> {
    let trimmed = name.trim_start_matches("./");
    match trimmed {
        "stddef.h" => Some(STDDEF_H.as_bytes()),
        "stdint.h" => Some(STDINT_H.as_bytes()),
        "stdbool.h" => Some(STDBOOL_H.as_bytes()),
        "stdarg.h" => Some(STDARG_H.as_bytes()),
        "limits.h" => Some(LIMITS_H.as_bytes()),
        "complex.h" => Some(COMPLEX_H.as_bytes()),
        "float.h" => Some(FLOAT_H.as_bytes()),
        "arm_neon.h" => Some(ARM_NEON_H.as_bytes()),
        "xmmintrin.h" => Some(XMMINTRIN_H.as_bytes()),
        "emmintrin.h" => Some(EMMINTRIN_H.as_bytes()),
        "smmintrin.h" => Some(SMMINTRIN_H.as_bytes()),
        "immintrin.h" => Some(IMMINTRIN_H.as_bytes()),
        _ => None,
    }
}

/// Resolve a virtual filesystem path under [`BUILTIN_RESOURCE_DIR`] to its static header bytes.
pub fn lookup_builtin_virtual_path(path: &Path) -> Option<&'static [u8]> {
    let rel = path.strip_prefix(BUILTIN_RESOURCE_DIR).ok()?;
    let rel_str = rel.to_str()?;
    lookup_builtin_header(rel_str)
}

const COMPLEX_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Freestanding compiler resource: C99 complex types and projection builtins. */
#ifndef GPUCC_COMPLEX_H
#define GPUCC_COMPLEX_H
#if __STDC_HOSTED__ && __has_include_next(<complex.h>)
#include_next <complex.h>
#else
#define complex _Complex
#define _Complex_I (__extension__ 1.0fi)
#define I _Complex_I
#define CMPLX(x,y) __builtin_complex((double)(x),(double)(y))
#define CMPLXF(x,y) __builtin_complex((float)(x),(float)(y))
#define CMPLXL(x,y) __builtin_complex((long double)(x),(long double)(y))
#define creal(x) __builtin_creal(x)
#define crealf(x) __builtin_crealf(x)
#define creall(x) __builtin_creall(x)
#define cimag(x) __builtin_cimag(x)
#define cimagf(x) __builtin_cimagf(x)
#define cimagl(x) __builtin_cimagl(x)
#define conj(x) __builtin_conj(x)
#define conjf(x) __builtin_conjf(x)
#define conjl(x) __builtin_conjl(x)
#endif
#endif
"#;

const STDDEF_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <stddef.h> */
#if !defined(__need_ptrdiff_t) && !defined(__need_size_t) && !defined(__need_wchar_t) && !defined(__need_NULL) && !defined(__need_wint_t)
#define __GPUCC_STDDEF_ALL 1
#endif

#if defined(__GPUCC_STDDEF_ALL) || defined(__need_ptrdiff_t)
#ifndef _PTRDIFF_T
#define _PTRDIFF_T
#ifndef __PTRDIFF_TYPE__
#define __PTRDIFF_TYPE__ long int
#endif
typedef __PTRDIFF_TYPE__ ptrdiff_t;
#endif
#undef __need_ptrdiff_t
#endif

#if defined(__GPUCC_STDDEF_ALL) || defined(__need_size_t)
#ifndef _SIZE_T
#define _SIZE_T
#ifndef __SIZE_TYPE__
#define __SIZE_TYPE__ long unsigned int
#endif
typedef __SIZE_TYPE__ size_t;
#endif
#undef __need_size_t
#endif

#if defined(__GPUCC_STDDEF_ALL) || defined(__need_wchar_t)
#ifndef __cplusplus
#ifndef _WCHAR_T
#define _WCHAR_T
#ifndef __WCHAR_TYPE__
#define __WCHAR_TYPE__ int
#endif
typedef __WCHAR_TYPE__ wchar_t;
#endif
#endif
#undef __need_wchar_t
#endif

#if defined(__need_wint_t)
#ifndef _WINT_T
#define _WINT_T
#ifndef __WINT_TYPE__
#define __WINT_TYPE__ unsigned int
#endif
typedef __WINT_TYPE__ wint_t;
#endif
#undef __need_wint_t
#endif

#if defined(__GPUCC_STDDEF_ALL) || defined(__need_NULL)
#undef NULL
#ifdef __cplusplus
#if __cplusplus >= 201103L
#define NULL nullptr
#else
#define NULL 0L
#endif
#else
#define NULL ((void *)0)
#endif
#undef __need_NULL
#endif

#ifdef __GPUCC_STDDEF_ALL
#ifndef _GPUCC_MAX_ALIGN_T_DEFINED
#define _GPUCC_MAX_ALIGN_T_DEFINED
typedef struct {
    long long __gpucc_max_align_ll;
    double __gpucc_max_align_d;
} max_align_t;
#endif

#ifndef offsetof
#define offsetof(type, member) __builtin_offsetof(type, member)
#endif

#if defined(__cplusplus) && __cplusplus >= 201103L
#ifndef _GPUCC_NULLPTR_T_DEFINED
#define _GPUCC_NULLPTR_T_DEFINED
namespace std {
typedef decltype(nullptr) nullptr_t;
}
#endif
#endif
#undef __GPUCC_STDDEF_ALL
#endif
"#;

const STDBOOL_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <stdbool.h> */
#ifndef _GPUCC_STDBOOL_H
#define _GPUCC_STDBOOL_H

#if !defined(__cplusplus) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 202311L)
#define bool _Bool
#define true 1
#define false 0
#endif

#define __bool_true_false_are_defined 1

#endif /* _GPUCC_STDBOOL_H */
"#;

const STDARG_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <stdarg.h> */
#ifndef __GNUC_VA_LIST
#define __GNUC_VA_LIST
typedef __builtin_va_list __gnuc_va_list;
#endif

#ifdef __need___va_list
#undef __need___va_list
#else
#ifndef _GPUCC_STDARG_H
#define _GPUCC_STDARG_H
#ifndef _STDARG_H
#define _STDARG_H
#endif
#ifndef _ANSI_STDARG_H_
#define _ANSI_STDARG_H_
#endif

#ifndef _VA_LIST_DEFINED
#define _VA_LIST_DEFINED
typedef __gnuc_va_list va_list;
#endif

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 202311L
#define va_start(ap, ...)   __builtin_c23_va_start(ap, ##__VA_ARGS__)
#else
#define va_start(ap, param) __builtin_va_start(ap, param)
#endif
#define va_end(ap)          __builtin_va_end(ap)
#define va_arg(ap, type)    __builtin_va_arg(ap, type)
#define va_copy(dst, src)   __builtin_va_copy(dst, src)
#define __va_copy(dst, src) __builtin_va_copy(dst, src)

#endif /* _GPUCC_STDARG_H */
#endif
"#;

const STDINT_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <stdint.h> */
#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ && __has_include_next(<stdint.h>) && !defined(__GPUCC_FREESTANDING_STDINT__)
#include_next <stdint.h>
#else
#ifndef _GPUCC_STDINT_H
#define _GPUCC_STDINT_H

typedef __INT8_TYPE__   int8_t;
typedef __INT16_TYPE__  int16_t;
typedef __INT32_TYPE__  int32_t;
typedef __INT64_TYPE__  int64_t;

typedef __UINT8_TYPE__  uint8_t;
typedef __UINT16_TYPE__ uint16_t;
typedef __UINT32_TYPE__ uint32_t;
typedef __UINT64_TYPE__ uint64_t;

typedef __INT_LEAST8_TYPE__   int_least8_t;
typedef __INT_LEAST16_TYPE__  int_least16_t;
typedef __INT_LEAST32_TYPE__  int_least32_t;
typedef __INT_LEAST64_TYPE__  int_least64_t;

typedef __UINT_LEAST8_TYPE__  uint_least8_t;
typedef __UINT_LEAST16_TYPE__ uint_least16_t;
typedef __UINT_LEAST32_TYPE__ uint_least32_t;
typedef __UINT_LEAST64_TYPE__ uint_least64_t;

typedef __INT_FAST8_TYPE__    int_fast8_t;
typedef __INT_FAST16_TYPE__   int_fast16_t;
typedef __INT_FAST32_TYPE__   int_fast32_t;
typedef __INT_FAST64_TYPE__   int_fast64_t;

typedef __UINT_FAST8_TYPE__   uint_fast8_t;
typedef __UINT_FAST16_TYPE__  uint_fast16_t;
typedef __UINT_FAST32_TYPE__  uint_fast32_t;
typedef __UINT_FAST64_TYPE__  uint_fast64_t;

typedef __INTPTR_TYPE__  intptr_t;
typedef __UINTPTR_TYPE__ uintptr_t;

typedef __INTMAX_TYPE__  intmax_t;
typedef __UINTMAX_TYPE__ uintmax_t;

#define INT8_MAX   0x7f
#define INT8_MIN   (-INT8_MAX - 1)
#define UINT8_MAX  0xff

#define INT16_MAX  0x7fff
#define INT16_MIN  (-INT16_MAX - 1)
#define UINT16_MAX 0xffff

#define INT32_MAX  0x7fffffff
#define INT32_MIN  (-INT32_MAX - 1)
#define UINT32_MAX 0xffffffffU

#define INT64_MAX  0x7fffffffffffffffL
#define INT64_MIN  (-INT64_MAX - 1L)
#define UINT64_MAX 0xffffffffffffffffUL

#define INT_LEAST8_MIN   INT8_MIN
#define INT_LEAST8_MAX   INT8_MAX
#define UINT_LEAST8_MAX  UINT8_MAX
#define INT_LEAST16_MIN  INT16_MIN
#define INT_LEAST16_MAX  INT16_MAX
#define UINT_LEAST16_MAX UINT16_MAX
#define INT_LEAST32_MIN  INT32_MIN
#define INT_LEAST32_MAX  INT32_MAX
#define UINT_LEAST32_MAX UINT32_MAX
#define INT_LEAST64_MIN  INT64_MIN
#define INT_LEAST64_MAX  INT64_MAX
#define UINT_LEAST64_MAX UINT64_MAX

#define INT_FAST8_MIN    INT8_MIN
#define INT_FAST8_MAX    INT8_MAX
#define UINT_FAST8_MAX   UINT8_MAX
#define INT_FAST16_MIN   INT64_MIN
#define INT_FAST16_MAX   INT64_MAX
#define UINT_FAST16_MAX  UINT64_MAX
#define INT_FAST32_MIN   INT64_MIN
#define INT_FAST32_MAX   INT64_MAX
#define UINT_FAST32_MAX  UINT64_MAX
#define INT_FAST64_MIN   INT64_MIN
#define INT_FAST64_MAX   INT64_MAX
#define UINT_FAST64_MAX  UINT64_MAX

#define INTPTR_MIN  INT64_MIN
#define INTPTR_MAX  INT64_MAX
#define UINTPTR_MAX UINT64_MAX

#define INTMAX_MIN  INT64_MIN
#define INTMAX_MAX  INT64_MAX
#define UINTMAX_MAX UINT64_MAX

#define PTRDIFF_MIN INT64_MIN
#define PTRDIFF_MAX INT64_MAX
#define SIZE_MAX    UINT64_MAX

#define SIG_ATOMIC_MIN (-0x7fffffff - 1)
#define SIG_ATOMIC_MAX 0x7fffffff

#define WCHAR_MIN __WCHAR_MIN__
#define WCHAR_MAX __WCHAR_MAX__
#define WINT_MIN  __WINT_MIN__
#define WINT_MAX  __WINT_MAX__

#define INT8_C(c)    c
#define INT16_C(c)   c
#define INT32_C(c)   c
#define INT64_C(c)   c ## L
#define UINT8_C(c)   c
#define UINT16_C(c)  c
#define UINT32_C(c)  c ## U
#define UINT64_C(c)  c ## UL
#define INTMAX_C(c)  c ## L
#define UINTMAX_C(c) c ## UL

#endif /* _GPUCC_STDINT_H */
#endif
"#;

const LIMITS_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <limits.h> */
#ifndef _GPUCC_LIMITS_H
#define _GPUCC_LIMITS_H

#if defined(__STDC_HOSTED__) && __STDC_HOSTED__ && __has_include_next(<limits.h>) && !defined(_GCC_LIMITS_H_)
#define _GCC_LIMITS_H_
#ifndef _LIBC_LIMITS_H_
#define _GCC_NEXT_LIMITS_H
#include_next <limits.h>
#undef _GCC_NEXT_LIMITS_H
#endif
#else
#ifndef _GCC_LIMITS_H_
#define _GCC_LIMITS_H_
#endif
#endif

#undef  CHAR_BIT
#define CHAR_BIT __CHAR_BIT__

#ifndef MB_LEN_MAX
#define MB_LEN_MAX 16
#endif

#undef  SCHAR_MIN
#define SCHAR_MIN (-__SCHAR_MAX__ - 1)
#undef  SCHAR_MAX
#define SCHAR_MAX __SCHAR_MAX__
#undef  UCHAR_MAX
#define UCHAR_MAX (__SCHAR_MAX__ * 2 + 1)

#undef  CHAR_MIN
#undef  CHAR_MAX
#ifdef __CHAR_UNSIGNED__
#define CHAR_MIN 0
#define CHAR_MAX UCHAR_MAX
#else
#define CHAR_MIN SCHAR_MIN
#define CHAR_MAX SCHAR_MAX
#endif

#undef  SHRT_MIN
#define SHRT_MIN (-__SHRT_MAX__ - 1)
#undef  SHRT_MAX
#define SHRT_MAX __SHRT_MAX__
#undef  USHRT_MAX
#define USHRT_MAX (__SHRT_MAX__ * 2 + 1)

#undef  INT_MIN
#define INT_MIN (-__INT_MAX__ - 1)
#undef  INT_MAX
#define INT_MAX __INT_MAX__
#undef  UINT_MAX
#define UINT_MAX (__INT_MAX__ * 2U + 1U)

#undef  LONG_MIN
#define LONG_MIN (-__LONG_MAX__ - 1L)
#undef  LONG_MAX
#define LONG_MAX __LONG_MAX__
#undef  ULONG_MAX
#define ULONG_MAX (__LONG_MAX__ * 2UL + 1UL)

#undef  LLONG_MIN
#define LLONG_MIN (-__LONG_LONG_MAX__ - 1LL)
#undef  LLONG_MAX
#define LLONG_MAX __LONG_LONG_MAX__
#undef  ULLONG_MAX
#define ULLONG_MAX (__LONG_LONG_MAX__ * 2ULL + 1ULL)

#endif /* _GPUCC_LIMITS_H */
"#;

const FLOAT_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <float.h> */
#ifndef _GPUCC_FLOAT_H
#define _GPUCC_FLOAT_H

#define FLT_RADIX       2
#define FLT_ROUNDS      1
#define FLT_EVAL_METHOD 0

#define FLT_MANT_DIG    24
#define DBL_MANT_DIG    53

#define FLT_DECIMAL_DIG  9
#define DBL_DECIMAL_DIG  17

#define FLT_DIG         6
#define DBL_DIG         15

#define FLT_MIN_EXP     (-125)
#define DBL_MIN_EXP     (-1021)

#define FLT_MIN_10_EXP  (-37)
#define DBL_MIN_10_EXP  (-307)

#define FLT_MAX_EXP     128
#define DBL_MAX_EXP     1024

#define FLT_MAX_10_EXP  38
#define DBL_MAX_10_EXP  308

#define FLT_MAX         3.40282346638528859812e+38F
#define DBL_MAX         1.79769313486231570815e+308

#define FLT_EPSILON     1.19209289550781250000e-7F
#define DBL_EPSILON     2.22044604925031308085e-16

#define FLT_MIN         1.17549435082228750797e-38F
#define DBL_MIN         2.22507385850720138309e-308

#define FLT_TRUE_MIN    1.40129846432481707092e-45F
#define DBL_TRUE_MIN    4.94065645841246544177e-324

#define FLT_HAS_SUBNORM  1
#define DBL_HAS_SUBNORM  1

/* `long double`: IEEE 754 binary128 on AArch64 (AAPCS64), x87 80-bit extended on x86-64. */
#if defined(__aarch64__)
#define DECIMAL_DIG      36
#define LDBL_MANT_DIG    113
#define LDBL_DECIMAL_DIG 36
#define LDBL_DIG         33
#define LDBL_MIN_EXP     (-16381)
#define LDBL_MIN_10_EXP  (-4931)
#define LDBL_MAX_EXP     16384
#define LDBL_MAX_10_EXP  4932
#define LDBL_MAX         1.18973149535723176508575932662800702e+4932L
#define LDBL_EPSILON     1.92592994438723585305597794258492732e-34L
#define LDBL_MIN         3.36210314311209350626267781732175260e-4932L
#define LDBL_TRUE_MIN    6.47517511943802511092443895822764655e-4966L
#else
#define DECIMAL_DIG      21
#define LDBL_MANT_DIG    64
#define LDBL_DECIMAL_DIG 21
#define LDBL_DIG         18
#define LDBL_MIN_EXP     (-16381)
#define LDBL_MIN_10_EXP  (-4931)
#define LDBL_MAX_EXP     16384
#define LDBL_MAX_10_EXP  4932
#define LDBL_MAX         1.18973149535723176502126385303097021e+4932L
#define LDBL_EPSILON     1.08420217248550443400745280086994171e-19L
#define LDBL_MIN         3.36210314311209350626267781732175260e-4932L
#define LDBL_TRUE_MIN    3.64519953188247460252840593361941982e-4951L
#endif
#define LDBL_HAS_SUBNORM 1

#endif /* _GPUCC_FLOAT_H */
"#;

const ARM_NEON_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <arm_neon.h> */
#ifndef _GPUCC_ARM_NEON_H
#define _GPUCC_ARM_NEON_H

#include <stdint.h>

typedef float    float32_t;
typedef double   float64_t;

typedef float    float32x4_t __attribute__((__vector_size__(16)));
typedef double   float64x2_t __attribute__((__vector_size__(16)));
typedef int8_t   int8x16_t   __attribute__((__vector_size__(16)));
typedef uint8_t  uint8x16_t  __attribute__((__vector_size__(16)));
typedef int16_t  int16x8_t   __attribute__((__vector_size__(16)));
typedef uint16_t uint16x8_t  __attribute__((__vector_size__(16)));
typedef int32_t  int32x4_t   __attribute__((__vector_size__(16)));
typedef uint32_t uint32x4_t  __attribute__((__vector_size__(16)));
typedef int64_t  int64x2_t   __attribute__((__vector_size__(16)));
typedef uint64_t uint64x2_t  __attribute__((__vector_size__(16)));

/* Q-vector families: ACLE suffix, vector stem, element type, lane count.
 * The two-result ZIP/UZP/TRN forms only exist for 8-, 16- and 32-bit lanes. */
#define __GPUCC_NEON_Q_8_32(__apply) \
    __apply(s8,  int8x16,   int8_t,    16) \
    __apply(u8,  uint8x16,  uint8_t,   16) \
    __apply(s16, int16x8,   int16_t,    8) \
    __apply(u16, uint16x8,  uint16_t,   8) \
    __apply(s32, int32x4,   int32_t,    4) \
    __apply(u32, uint32x4,  uint32_t,   4) \
    __apply(f32, float32x4, float32_t,  4)
#define __GPUCC_NEON_Q_TYPES(__apply) \
    __GPUCC_NEON_Q_8_32(__apply) \
    __apply(s64, int64x2,   int64_t,    2) \
    __apply(u64, uint64x2,  uint64_t,   2) \
    __apply(f64, float64x2, float64_t,  2)

typedef uint8_t poly8_t;
typedef uint16_t poly16_t;
typedef poly8_t poly8x16_t __attribute__((__vector_size__(16)));
typedef poly16_t poly16x8_t __attribute__((__vector_size__(16)));

/* D suffix, vector stem, element, lane count, Q type, unsigned mask type. */
#define __GPUCC_NEON_D_SMALL_INT(__apply) \
    __apply(s8,  int8x8,    int8_t,    8, int8x16_t,   uint8x8_t) \
    __apply(u8,  uint8x8,   uint8_t,   8, uint8x16_t,  uint8x8_t) \
    __apply(s16, int16x4,   int16_t,   4, int16x8_t,   uint16x4_t) \
    __apply(u16, uint16x4,  uint16_t,  4, uint16x8_t,  uint16x4_t) \
    __apply(s32, int32x2,   int32_t,   2, int32x4_t,   uint32x2_t) \
    __apply(u32, uint32x2,  uint32_t,  2, uint32x4_t,  uint32x2_t)
#define __GPUCC_NEON_D_INT(__apply) \
    __GPUCC_NEON_D_SMALL_INT(__apply) \
    __apply(s64, int64x1,   int64_t,   1, int64x2_t,   uint64x1_t) \
    __apply(u64, uint64x1,  uint64_t,  1, uint64x2_t,  uint64x1_t)
#define __GPUCC_NEON_D_NUM(__apply) \
    __GPUCC_NEON_D_INT(__apply) \
    __apply(f32, float32x2, float32_t, 2, float32x4_t, uint32x2_t) \
    __apply(f64, float64x1, float64_t, 1, float64x2_t, uint64x1_t)
#define __GPUCC_NEON_D_TYPES(__apply) \
    __GPUCC_NEON_D_NUM(__apply) \
    __apply(p8,  poly8x8,   poly8_t,   8, poly8x16_t,  uint8x8_t) \
    __apply(p16, poly16x4,  poly16_t,  4, poly16x8_t,  uint16x4_t)

#define __GPUCC_NEON_TUPLES(__s, __v, __t, __n) \
    typedef struct __v##x2_t { __v##_t val[2]; } __v##x2_t; \
    typedef struct __v##x3_t { __v##_t val[3]; } __v##x3_t; \
    typedef struct __v##x4_t { __v##_t val[4]; } __v##x4_t;
/* The x86 C++ parser cannot yet instantiate vector_size(8) members.
 * Keep the D aliases lazy so Q-only C++ code can still include this header;
 * do not silently change a D argument's ABI to an unsigned long. */
#if defined(__cplusplus) && defined(__x86_64__)
template<typename __V, int __K> struct __gpucc_d_tuple { __V val[__K]; };
#define __GPUCC_NEON_D_DECLARE(__s, __v, __t, __n, __q, __m) \
    typedef __t __v##_t __attribute__((__vector_size__(8))); \
    typedef __gpucc_d_tuple<__v##_t, 2> __v##x2_t; \
    typedef __gpucc_d_tuple<__v##_t, 3> __v##x3_t; \
    typedef __gpucc_d_tuple<__v##_t, 4> __v##x4_t;
#else
#define __GPUCC_NEON_D_DECLARE(__s, __v, __t, __n, __q, __m) \
    typedef __t __v##_t __attribute__((__vector_size__(8))); \
    __GPUCC_NEON_TUPLES(__s, __v, __t, __n)
#endif
__GPUCC_NEON_Q_TYPES(__GPUCC_NEON_TUPLES)
__GPUCC_NEON_D_TYPES(__GPUCC_NEON_D_DECLARE)
#undef __GPUCC_NEON_D_DECLARE
#undef __GPUCC_NEON_TUPLES

/* Table lookup has a zero result for every index outside both vectors. */
#ifndef __cplusplus
static __inline__ uint8x16_t vqtbl2q_u8(uint8x16x2_t __table, uint8x16_t __idx) {
    uint8x16_t __r = {0};
    for (unsigned __i = 0; __i < 16; ++__i) {
        unsigned __j = __idx[__i];
        if (__j < 32) __r[__i] = __table.val[__j >> 4][__j & 15];
    }
    return __r;
}
#endif

/* --- Broadcast / Duplicate (`vdupq_n_*`, `vmovq_n_*`) --- */
static __inline__ float32x4_t vdupq_n_f32(float32_t __v) { return __gpucc_v128_splat_f32(__v); }
static __inline__ float64x2_t vdupq_n_f64(float64_t __v) { return __gpucc_v128_splat_f64(__v); }
static __inline__ int8x16_t   vdupq_n_s8(int8_t __v)     { return __gpucc_v128_splat_i8(__v); }
static __inline__ uint8x16_t  vdupq_n_u8(uint8_t __v)    { return __gpucc_v128_splat_u8(__v); }
static __inline__ int16x8_t   vdupq_n_s16(int16_t __v)   { return __gpucc_v128_splat_i16(__v); }
static __inline__ uint16x8_t  vdupq_n_u16(uint16_t __v)  { return __gpucc_v128_splat_u16(__v); }
static __inline__ int32x4_t   vdupq_n_s32(int32_t __v)   { return __gpucc_v128_splat_i32(__v); }
static __inline__ uint32x4_t  vdupq_n_u32(uint32_t __v)  { return __gpucc_v128_splat_u32(__v); }
static __inline__ int64x2_t   vdupq_n_s64(int64_t __v)   { return __gpucc_v128_splat_i64(__v); }
static __inline__ uint64x2_t  vdupq_n_u64(uint64_t __v)  { return __gpucc_v128_splat_u64(__v); }

#define vmovq_n_f32 vdupq_n_f32
#define vmovq_n_f64 vdupq_n_f64
#define vmovq_n_s8  vdupq_n_s8
#define vmovq_n_u8  vdupq_n_u8
#define vmovq_n_s16 vdupq_n_s16
#define vmovq_n_u16 vdupq_n_u16
#define vmovq_n_s32 vdupq_n_s32
#define vmovq_n_u32 vdupq_n_u32
#define vmovq_n_s64 vdupq_n_s64
#define vmovq_n_u64 vdupq_n_u64

/* --- Unaligned 128-bit Loads & Stores (`vld1q_*`, `vst1q_*`) --- */
static __inline__ float32x4_t vld1q_f32(const float32_t *__p) { return __gpucc_v128_loadu_f32(__p); }
static __inline__ float64x2_t vld1q_f64(const float64_t *__p) { return __gpucc_v128_loadu_f64(__p); }
static __inline__ int8x16_t   vld1q_s8(const int8_t *__p)     { return __gpucc_v128_loadu_i8(__p); }
static __inline__ uint8x16_t  vld1q_u8(const uint8_t *__p)    { return __gpucc_v128_loadu_u8(__p); }
static __inline__ int16x8_t   vld1q_s16(const int16_t *__p)   { return __gpucc_v128_loadu_i16(__p); }
static __inline__ uint16x8_t  vld1q_u16(const uint16_t *__p)  { return __gpucc_v128_loadu_u16(__p); }
static __inline__ int32x4_t   vld1q_s32(const int32_t *__p)   { return __gpucc_v128_loadu_i32(__p); }
static __inline__ uint32x4_t  vld1q_u32(const uint32_t *__p)  { return __gpucc_v128_loadu_u32(__p); }
static __inline__ int64x2_t   vld1q_s64(const int64_t *__p)   { return __gpucc_v128_loadu_i64(__p); }
static __inline__ uint64x2_t  vld1q_u64(const uint64_t *__p)  { return __gpucc_v128_loadu_u64(__p); }

static __inline__ void vst1q_f32(float32_t *__p, float32x4_t __v) { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_f64(float64_t *__p, float64x2_t __v) { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_s8(int8_t *__p, int8x16_t __v)       { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_u8(uint8_t *__p, uint8x16_t __v)     { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_s16(int16_t *__p, int16x8_t __v)     { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_u16(uint16_t *__p, uint16x8_t __v)   { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_s32(int32_t *__p, int32x4_t __v)     { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_u32(uint32_t *__p, uint32x4_t __v)   { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_s64(int64_t *__p, int64x2_t __v)     { __gpucc_v128_storeu(__p, __v); }
static __inline__ void vst1q_u64(uint64_t *__p, uint64x2_t __v)   { __gpucc_v128_storeu(__p, __v); }

/* --- Lane Arithmetic (`vaddq_*`, `vsubq_*`, `vmulq_*`, `vdivq_*`, `vfmaq_*`, `vqaddq_*`, `vqsubq_*`) --- */
static __inline__ float32x4_t vaddq_f32(float32x4_t __a, float32x4_t __b) { return __a + __b; }
static __inline__ float64x2_t vaddq_f64(float64x2_t __a, float64x2_t __b) { return __a + __b; }
static __inline__ int8x16_t   vaddq_s8(int8x16_t __a, int8x16_t __b)      { return __a + __b; }
static __inline__ uint8x16_t  vaddq_u8(uint8x16_t __a, uint8x16_t __b)    { return __a + __b; }
static __inline__ int16x8_t   vaddq_s16(int16x8_t __a, int16x8_t __b)     { return __a + __b; }
static __inline__ uint16x8_t  vaddq_u16(uint16x8_t __a, uint16x8_t __b)   { return __a + __b; }
static __inline__ int32x4_t   vaddq_s32(int32x4_t __a, int32x4_t __b)     { return __a + __b; }
static __inline__ uint32x4_t  vaddq_u32(uint32x4_t __a, uint32x4_t __b)   { return __a + __b; }
static __inline__ int64x2_t   vaddq_s64(int64x2_t __a, int64x2_t __b)     { return __a + __b; }
static __inline__ uint64x2_t  vaddq_u64(uint64x2_t __a, uint64x2_t __b)   { return __a + __b; }

static __inline__ float32x4_t vsubq_f32(float32x4_t __a, float32x4_t __b) { return __a - __b; }
static __inline__ float64x2_t vsubq_f64(float64x2_t __a, float64x2_t __b) { return __a - __b; }
static __inline__ int8x16_t   vsubq_s8(int8x16_t __a, int8x16_t __b)      { return __a - __b; }
static __inline__ uint8x16_t  vsubq_u8(uint8x16_t __a, uint8x16_t __b)    { return __a - __b; }
static __inline__ int16x8_t   vsubq_s16(int16x8_t __a, int16x8_t __b)     { return __a - __b; }
static __inline__ uint16x8_t  vsubq_u16(uint16x8_t __a, uint16x8_t __b)   { return __a - __b; }
static __inline__ int32x4_t   vsubq_s32(int32x4_t __a, int32x4_t __b)     { return __a - __b; }
static __inline__ uint32x4_t  vsubq_u32(uint32x4_t __a, uint32x4_t __b)   { return __a - __b; }
static __inline__ int64x2_t   vsubq_s64(int64x2_t __a, int64x2_t __b)     { return __a - __b; }
static __inline__ uint64x2_t  vsubq_u64(uint64x2_t __a, uint64x2_t __b)   { return __a - __b; }

static __inline__ float32x4_t vmulq_f32(float32x4_t __a, float32x4_t __b) { return __a * __b; }
static __inline__ float64x2_t vmulq_f64(float64x2_t __a, float64x2_t __b) { return __a * __b; }
static __inline__ int8x16_t   vmulq_s8(int8x16_t __a, int8x16_t __b)      { return __a * __b; }
static __inline__ uint8x16_t  vmulq_u8(uint8x16_t __a, uint8x16_t __b)    { return __a * __b; }
static __inline__ int16x8_t   vmulq_s16(int16x8_t __a, int16x8_t __b)     { return __a * __b; }
static __inline__ uint16x8_t  vmulq_u16(uint16x8_t __a, uint16x8_t __b)   { return __a * __b; }
static __inline__ int32x4_t   vmulq_s32(int32x4_t __a, int32x4_t __b)     { return __a * __b; }
static __inline__ uint32x4_t  vmulq_u32(uint32x4_t __a, uint32x4_t __b)   { return __a * __b; }

static __inline__ float32x4_t vmulq_n_f32(float32x4_t __a, float32_t __s) { return __a * __gpucc_v128_splat_f32(__s); }
static __inline__ int16x8_t   vmulq_n_s16(int16x8_t __a, int16_t __s)     { return __a * __gpucc_v128_splat_i16(__s); }
static __inline__ uint16x8_t  vmulq_n_u16(uint16x8_t __a, uint16_t __s)   { return __a * __gpucc_v128_splat_u16(__s); }
static __inline__ int32x4_t   vmulq_n_s32(int32x4_t __a, int32_t __s)     { return __a * __gpucc_v128_splat_i32(__s); }
static __inline__ uint32x4_t  vmulq_n_u32(uint32x4_t __a, uint32_t __s)   { return __a * __gpucc_v128_splat_u32(__s); }

static __inline__ float32x4_t vdivq_f32(float32x4_t __a, float32x4_t __b) { return __a / __b; }
static __inline__ float64x2_t vdivq_f64(float64x2_t __a, float64x2_t __b) { return __a / __b; }

static __inline__ float32x4_t vfmaq_f32(float32x4_t __acc, float32x4_t __a, float32x4_t __b) {
    return __gpucc_v128_fma(__acc, __a, __b);
}
static __inline__ float64x2_t vfmaq_f64(float64x2_t __acc, float64x2_t __a, float64x2_t __b) {
    return __gpucc_v128_fma(__acc, __a, __b);
}
static __inline__ float32x4_t vfmsq_f32(float32x4_t __acc, float32x4_t __a, float32x4_t __b) {
    return __gpucc_v128_fms(__acc, __a, __b);
}
static __inline__ float64x2_t vfmsq_f64(float64x2_t __acc, float64x2_t __a, float64x2_t __b) {
    return __gpucc_v128_fms(__acc, __a, __b);
}
static __inline__ float32x4_t vmlaq_f32(float32x4_t __acc, float32x4_t __a, float32x4_t __b) {
    return __gpucc_v128_fma(__acc, __a, __b);
}
static __inline__ int32x4_t vmlaq_s32(int32x4_t __acc, int32x4_t __a, int32x4_t __b) {
    return __acc + (__a * __b);
}
static __inline__ uint32x4_t vmlaq_u32(uint32x4_t __acc, uint32x4_t __a, uint32x4_t __b) {
    return __acc + (__a * __b);
}

static __inline__ int8x16_t  vqaddq_s8(int8x16_t __a, int8x16_t __b)    { return __gpucc_v128_qadd(__a, __b); }
static __inline__ uint8x16_t vqaddq_u8(uint8x16_t __a, uint8x16_t __b)  { return __gpucc_v128_qadd(__a, __b); }
static __inline__ int16x8_t  vqaddq_s16(int16x8_t __a, int16x8_t __b)   { return __gpucc_v128_qadd(__a, __b); }
static __inline__ uint16x8_t vqaddq_u16(uint16x8_t __a, uint16x8_t __b) { return __gpucc_v128_qadd(__a, __b); }
static __inline__ int8x16_t  vqsubq_s8(int8x16_t __a, int8x16_t __b)    { return __gpucc_v128_qsub(__a, __b); }
static __inline__ uint8x16_t vqsubq_u8(uint8x16_t __a, uint8x16_t __b)  { return __gpucc_v128_qsub(__a, __b); }
static __inline__ int16x8_t  vqsubq_s16(int16x8_t __a, int16x8_t __b)   { return __gpucc_v128_qsub(__a, __b); }
static __inline__ uint16x8_t vqsubq_u16(uint16x8_t __a, uint16x8_t __b) { return __gpucc_v128_qsub(__a, __b); }

/* --- Unary (`vnegq_*`, `vabsq_*`, `vsqrtq_*`, `vmvnq_*`) --- */
static __inline__ float32x4_t vnegq_f32(float32x4_t __a) { return -__a; }
static __inline__ float64x2_t vnegq_f64(float64x2_t __a) { return -__a; }
static __inline__ int8x16_t   vnegq_s8(int8x16_t __a)    { return -__a; }
static __inline__ int16x8_t   vnegq_s16(int16x8_t __a)   { return -__a; }
static __inline__ int32x4_t   vnegq_s32(int32x4_t __a)   { return -__a; }
static __inline__ int64x2_t   vnegq_s64(int64x2_t __a)   { return -__a; }
static __inline__ float32x4_t vabsq_f32(float32x4_t __a) { return __gpucc_v128_abs(__a); }
static __inline__ float64x2_t vabsq_f64(float64x2_t __a) { return __gpucc_v128_abs(__a); }
static __inline__ int8x16_t   vabsq_s8(int8x16_t __a)    { return __gpucc_v128_abs(__a); }
static __inline__ int16x8_t   vabsq_s16(int16x8_t __a)   { return __gpucc_v128_abs(__a); }
static __inline__ int32x4_t   vabsq_s32(int32x4_t __a)   { return __gpucc_v128_abs(__a); }
static __inline__ int64x2_t   vabsq_s64(int64x2_t __a)   { return __gpucc_v128_abs(__a); }
static __inline__ float32x4_t vsqrtq_f32(float32x4_t __a) { return __gpucc_v128_sqrt(__a); }
static __inline__ float64x2_t vsqrtq_f64(float64x2_t __a) { return __gpucc_v128_sqrt(__a); }

static __inline__ int8x16_t  vmvnq_s8(int8x16_t __a)   { return ~__a; }
static __inline__ uint8x16_t vmvnq_u8(uint8x16_t __a)   { return ~__a; }
static __inline__ int16x8_t  vmvnq_s16(int16x8_t __a)  { return ~__a; }
static __inline__ uint16x8_t vmvnq_u16(uint16x8_t __a) { return ~__a; }
static __inline__ int32x4_t  vmvnq_s32(int32x4_t __a)  { return ~__a; }
static __inline__ uint32x4_t vmvnq_u32(uint32x4_t __a) { return ~__a; }

/* --- Bitwise & Bitwise Select (`vandq_*`, `vorrq_*`, `veorq_*`, `vbicq_*`, `vbslq_*`) --- */
static __inline__ int8x16_t  vandq_s8(int8x16_t __a, int8x16_t __b)    { return __a & __b; }
static __inline__ uint8x16_t vandq_u8(uint8x16_t __a, uint8x16_t __b)  { return __a & __b; }
static __inline__ int16x8_t  vandq_s16(int16x8_t __a, int16x8_t __b)   { return __a & __b; }
static __inline__ uint16x8_t vandq_u16(uint16x8_t __a, uint16x8_t __b) { return __a & __b; }
static __inline__ int32x4_t  vandq_s32(int32x4_t __a, int32x4_t __b)   { return __a & __b; }
static __inline__ uint32x4_t vandq_u32(uint32x4_t __a, uint32x4_t __b) { return __a & __b; }
static __inline__ int64x2_t  vandq_s64(int64x2_t __a, int64x2_t __b)   { return __a & __b; }
static __inline__ uint64x2_t vandq_u64(uint64x2_t __a, uint64x2_t __b) { return __a & __b; }

static __inline__ int8x16_t  vorrq_s8(int8x16_t __a, int8x16_t __b)    { return __a | __b; }
static __inline__ uint8x16_t vorrq_u8(uint8x16_t __a, uint8x16_t __b)  { return __a | __b; }
static __inline__ int16x8_t  vorrq_s16(int16x8_t __a, int16x8_t __b)   { return __a | __b; }
static __inline__ uint16x8_t vorrq_u16(uint16x8_t __a, uint16x8_t __b) { return __a | __b; }
static __inline__ int32x4_t  vorrq_s32(int32x4_t __a, int32x4_t __b)   { return __a | __b; }
static __inline__ uint32x4_t vorrq_u32(uint32x4_t __a, uint32x4_t __b) { return __a | __b; }
static __inline__ int64x2_t  vorrq_s64(int64x2_t __a, int64x2_t __b)   { return __a | __b; }
static __inline__ uint64x2_t vorrq_u64(uint64x2_t __a, uint64x2_t __b) { return __a | __b; }

static __inline__ int8x16_t  veorq_s8(int8x16_t __a, int8x16_t __b)    { return __a ^ __b; }
static __inline__ uint8x16_t veorq_u8(uint8x16_t __a, uint8x16_t __b)  { return __a ^ __b; }
static __inline__ int16x8_t  veorq_s16(int16x8_t __a, int16x8_t __b)   { return __a ^ __b; }
static __inline__ uint16x8_t veorq_u16(uint16x8_t __a, uint16x8_t __b) { return __a ^ __b; }
static __inline__ int32x4_t  veorq_s32(int32x4_t __a, int32x4_t __b)   { return __a ^ __b; }
static __inline__ uint32x4_t veorq_u32(uint32x4_t __a, uint32x4_t __b) { return __a ^ __b; }
static __inline__ int64x2_t  veorq_s64(int64x2_t __a, int64x2_t __b)   { return __a ^ __b; }
static __inline__ uint64x2_t veorq_u64(uint64x2_t __a, uint64x2_t __b) { return __a ^ __b; }

static __inline__ int8x16_t  vbicq_s8(int8x16_t __a, int8x16_t __b)    { return __gpucc_v128_andnot(__a, __b); }
static __inline__ uint8x16_t vbicq_u8(uint8x16_t __a, uint8x16_t __b)  { return __gpucc_v128_andnot(__a, __b); }
static __inline__ int16x8_t  vbicq_s16(int16x8_t __a, int16x8_t __b)   { return __gpucc_v128_andnot(__a, __b); }
static __inline__ uint16x8_t vbicq_u16(uint16x8_t __a, uint16x8_t __b) { return __gpucc_v128_andnot(__a, __b); }
static __inline__ int32x4_t  vbicq_s32(int32x4_t __a, int32x4_t __b)   { return __gpucc_v128_andnot(__a, __b); }
static __inline__ uint32x4_t vbicq_u32(uint32x4_t __a, uint32x4_t __b) { return __gpucc_v128_andnot(__a, __b); }

static __inline__ float32x4_t vbslq_f32(uint32x4_t __m, float32x4_t __a, float32x4_t __b) { return __gpucc_v128_bsl((float32x4_t)__m, __a, __b); }
static __inline__ float64x2_t vbslq_f64(uint64x2_t __m, float64x2_t __a, float64x2_t __b) { return __gpucc_v128_bsl((float64x2_t)__m, __a, __b); }
static __inline__ int8x16_t   vbslq_s8(uint8x16_t __m, int8x16_t __a, int8x16_t __b)      { return __gpucc_v128_bsl((int8x16_t)__m, __a, __b); }
static __inline__ uint8x16_t  vbslq_u8(uint8x16_t __m, uint8x16_t __a, uint8x16_t __b)    { return __gpucc_v128_bsl(__m, __a, __b); }
static __inline__ int16x8_t   vbslq_s16(uint16x8_t __m, int16x8_t __a, int16x8_t __b)     { return __gpucc_v128_bsl((int16x8_t)__m, __a, __b); }
static __inline__ uint16x8_t  vbslq_u16(uint16x8_t __m, uint16x8_t __a, uint16x8_t __b)   { return __gpucc_v128_bsl(__m, __a, __b); }
static __inline__ int32x4_t   vbslq_s32(uint32x4_t __m, int32x4_t __a, int32x4_t __b)     { return __gpucc_v128_bsl((int32x4_t)__m, __a, __b); }
static __inline__ uint32x4_t  vbslq_u32(uint32x4_t __m, uint32x4_t __a, uint32x4_t __b)   { return __gpucc_v128_bsl(__m, __a, __b); }
static __inline__ int64x2_t   vbslq_s64(uint64x2_t __m, int64x2_t __a, int64x2_t __b)     { return __gpucc_v128_bsl((int64x2_t)__m, __a, __b); }
static __inline__ uint64x2_t  vbslq_u64(uint64x2_t __m, uint64x2_t __a, uint64x2_t __b)   { return __gpucc_v128_bsl(__m, __a, __b); }

/* --- Comparisons (`vceqq_*`, `vcgtq_*`, `vcgeq_*`, `vcltq_*`, `vcleq_*`) --- */
static __inline__ uint32x4_t vceqq_f32(float32x4_t __a, float32x4_t __b) { return (uint32x4_t)(__a == __b); }
static __inline__ uint8x16_t vceqq_s8(int8x16_t __a, int8x16_t __b)      { return (uint8x16_t)(__a == __b); }
static __inline__ uint8x16_t vceqq_u8(uint8x16_t __a, uint8x16_t __b)    { return (uint8x16_t)(__a == __b); }
static __inline__ uint16x8_t vceqq_s16(int16x8_t __a, int16x8_t __b)     { return (uint16x8_t)(__a == __b); }
static __inline__ uint16x8_t vceqq_u16(uint16x8_t __a, uint16x8_t __b)   { return (uint16x8_t)(__a == __b); }
static __inline__ uint32x4_t vceqq_s32(int32x4_t __a, int32x4_t __b)     { return (uint32x4_t)(__a == __b); }
static __inline__ uint32x4_t vceqq_u32(uint32x4_t __a, uint32x4_t __b)   { return (uint32x4_t)(__a == __b); }

static __inline__ uint32x4_t vcgtq_f32(float32x4_t __a, float32x4_t __b) { return (uint32x4_t)(__a > __b); }
static __inline__ uint8x16_t vcgtq_s8(int8x16_t __a, int8x16_t __b)      { return (uint8x16_t)(__a > __b); }
static __inline__ uint8x16_t vcgtq_u8(uint8x16_t __a, uint8x16_t __b)    { return (uint8x16_t)(__a > __b); }
static __inline__ uint16x8_t vcgtq_s16(int16x8_t __a, int16x8_t __b)     { return (uint16x8_t)(__a > __b); }
static __inline__ uint16x8_t vcgtq_u16(uint16x8_t __a, uint16x8_t __b)   { return (uint16x8_t)(__a > __b); }
static __inline__ uint32x4_t vcgtq_s32(int32x4_t __a, int32x4_t __b)     { return (uint32x4_t)(__a > __b); }
static __inline__ uint32x4_t vcgtq_u32(uint32x4_t __a, uint32x4_t __b)   { return (uint32x4_t)(__a > __b); }

static __inline__ uint32x4_t vcgeq_f32(float32x4_t __a, float32x4_t __b) { return (uint32x4_t)(__a >= __b); }
static __inline__ uint8x16_t vcgeq_s8(int8x16_t __a, int8x16_t __b)      { return (uint8x16_t)(__a >= __b); }
static __inline__ uint8x16_t vcgeq_u8(uint8x16_t __a, uint8x16_t __b)    { return (uint8x16_t)(__a >= __b); }
static __inline__ uint16x8_t vcgeq_s16(int16x8_t __a, int16x8_t __b)     { return (uint16x8_t)(__a >= __b); }
static __inline__ uint16x8_t vcgeq_u16(uint16x8_t __a, uint16x8_t __b)   { return (uint16x8_t)(__a >= __b); }
static __inline__ uint32x4_t vcgeq_s32(int32x4_t __a, int32x4_t __b)     { return (uint32x4_t)(__a >= __b); }
static __inline__ uint32x4_t vcgeq_u32(uint32x4_t __a, uint32x4_t __b)   { return (uint32x4_t)(__a >= __b); }

static __inline__ uint32x4_t vcltq_f32(float32x4_t __a, float32x4_t __b) { return (uint32x4_t)(__a < __b); }
static __inline__ uint8x16_t vcltq_s8(int8x16_t __a, int8x16_t __b)      { return (uint8x16_t)(__a < __b); }
static __inline__ uint8x16_t vcltq_u8(uint8x16_t __a, uint8x16_t __b)    { return (uint8x16_t)(__a < __b); }
static __inline__ uint16x8_t vcltq_s16(int16x8_t __a, int16x8_t __b)     { return (uint16x8_t)(__a < __b); }
static __inline__ uint16x8_t vcltq_u16(uint16x8_t __a, uint16x8_t __b)   { return (uint16x8_t)(__a < __b); }
static __inline__ uint32x4_t vcltq_s32(int32x4_t __a, int32x4_t __b)     { return (uint32x4_t)(__a < __b); }
static __inline__ uint32x4_t vcltq_u32(uint32x4_t __a, uint32x4_t __b)   { return (uint32x4_t)(__a < __b); }

static __inline__ uint32x4_t vcleq_f32(float32x4_t __a, float32x4_t __b) { return (uint32x4_t)(__a <= __b); }
static __inline__ uint8x16_t vcleq_s8(int8x16_t __a, int8x16_t __b)      { return (uint8x16_t)(__a <= __b); }
static __inline__ uint8x16_t vcleq_u8(uint8x16_t __a, uint8x16_t __b)    { return (uint8x16_t)(__a <= __b); }
static __inline__ uint16x8_t vcleq_s16(int16x8_t __a, int16x8_t __b)     { return (uint16x8_t)(__a <= __b); }
static __inline__ uint16x8_t vcleq_u16(uint16x8_t __a, uint16x8_t __b)   { return (uint16x8_t)(__a <= __b); }
static __inline__ uint32x4_t vcleq_s32(int32x4_t __a, int32x4_t __b)     { return (uint32x4_t)(__a <= __b); }
static __inline__ uint32x4_t vcleq_u32(uint32x4_t __a, uint32x4_t __b)   { return (uint32x4_t)(__a <= __b); }

/* --- Min / Max (`vminq_*`, `vmaxq_*`) --- */
static __inline__ float32x4_t vminq_f32(float32x4_t __a, float32x4_t __b) { return __gpucc_v128_min(__a, __b); }
static __inline__ int8x16_t   vminq_s8(int8x16_t __a, int8x16_t __b)      { return __gpucc_v128_min(__a, __b); }
static __inline__ uint8x16_t  vminq_u8(uint8x16_t __a, uint8x16_t __b)    { return __gpucc_v128_min(__a, __b); }
static __inline__ int16x8_t   vminq_s16(int16x8_t __a, int16x8_t __b)     { return __gpucc_v128_min(__a, __b); }
static __inline__ uint16x8_t  vminq_u16(uint16x8_t __a, uint16x8_t __b)   { return __gpucc_v128_min(__a, __b); }
static __inline__ int32x4_t   vminq_s32(int32x4_t __a, int32x4_t __b)     { return __gpucc_v128_min(__a, __b); }
static __inline__ uint32x4_t  vminq_u32(uint32x4_t __a, uint32x4_t __b)   { return __gpucc_v128_min(__a, __b); }

static __inline__ float32x4_t vmaxq_f32(float32x4_t __a, float32x4_t __b) { return __gpucc_v128_max(__a, __b); }
static __inline__ int8x16_t   vmaxq_s8(int8x16_t __a, int8x16_t __b)      { return __gpucc_v128_max(__a, __b); }
static __inline__ uint8x16_t  vmaxq_u8(uint8x16_t __a, uint8x16_t __b)    { return __gpucc_v128_max(__a, __b); }
static __inline__ int16x8_t   vmaxq_s16(int16x8_t __a, int16x8_t __b)     { return __gpucc_v128_max(__a, __b); }
static __inline__ uint16x8_t  vmaxq_u16(uint16x8_t __a, uint16x8_t __b)   { return __gpucc_v128_max(__a, __b); }
static __inline__ int32x4_t   vmaxq_s32(int32x4_t __a, int32x4_t __b)     { return __gpucc_v128_max(__a, __b); }
static __inline__ uint32x4_t  vmaxq_u32(uint32x4_t __a, uint32x4_t __b)   { return __gpucc_v128_max(__a, __b); }

/* --- Conversions & Reinterprets (`vcvtq_*`, `vreinterpretq_*`) --- */
static __inline__ float32x4_t vcvtq_f32_s32(int32x4_t __a)   { return __gpucc_v128_cvt_s32_f32(__a); }
static __inline__ float32x4_t vcvtq_f32_u32(uint32x4_t __a)  { return __gpucc_v128_cvt_u32_f32(__a); }
static __inline__ int32x4_t   vcvtq_s32_f32(float32x4_t __a) { return __gpucc_v128_cvt_f32_s32(__a); }
static __inline__ uint32x4_t  vcvtq_u32_f32(float32x4_t __a) { return __gpucc_v128_cvt_f32_u32(__a); }

/* ACLE defines both directions of each distinct-type pair, but no
 * identity reinterprets. Equal-size vector casts preserve all 128 bits. */
#define __GPUCC_NEON_CAST_PAIR(__s1, __v1, __s2, __v2) \
    static __inline__ __v1 vreinterpretq_##__s1##_##__s2(__v2 __a) { return (__v1)__a; } \
    static __inline__ __v2 vreinterpretq_##__s2##_##__s1(__v1 __a) { return (__v2)__a; }
#define __GPUCC_NEON_WITH_8(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s8, int8x16_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u8, uint8x16_t)
#define __GPUCC_NEON_WITH_8_16(__s, __v) \
    __GPUCC_NEON_WITH_8(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s16, int16x8_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u16, uint16x8_t)
#define __GPUCC_NEON_WITH_8_32(__s, __v) \
    __GPUCC_NEON_WITH_8_16(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s32, int32x4_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u32, uint32x4_t)
#define __GPUCC_NEON_WITH_INTS(__s, __v) \
    __GPUCC_NEON_WITH_8_32(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s64, int64x2_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u64, uint64x2_t)
__GPUCC_NEON_CAST_PAIR(s8, int8x16_t, u8, uint8x16_t)
__GPUCC_NEON_WITH_8(s16, int16x8_t)
__GPUCC_NEON_WITH_8(u16, uint16x8_t)
__GPUCC_NEON_CAST_PAIR(s16, int16x8_t, u16, uint16x8_t)
__GPUCC_NEON_WITH_8_16(s32, int32x4_t)
__GPUCC_NEON_WITH_8_16(u32, uint32x4_t)
__GPUCC_NEON_CAST_PAIR(s32, int32x4_t, u32, uint32x4_t)
__GPUCC_NEON_WITH_8_32(s64, int64x2_t)
__GPUCC_NEON_WITH_8_32(u64, uint64x2_t)
__GPUCC_NEON_CAST_PAIR(s64, int64x2_t, u64, uint64x2_t)
__GPUCC_NEON_WITH_INTS(f32, float32x4_t)
__GPUCC_NEON_WITH_INTS(f64, float64x2_t)
__GPUCC_NEON_CAST_PAIR(f32, float32x4_t, f64, float64x2_t)
#undef __GPUCC_NEON_WITH_INTS
#undef __GPUCC_NEON_WITH_8_32
#undef __GPUCC_NEON_WITH_8_16
#undef __GPUCC_NEON_WITH_8
#undef __GPUCC_NEON_CAST_PAIR

/* --- Byte table lookup (TBL) / extension (TBX) ---
 * A TBL is a TBX with a zero destination. Read the object representations
 * through unsigned char so that even legacy signed indices (vtbl1_s8 and
 * vtbx1_s8) are interpreted as 0..255 before the bounds check. */
static __inline__ void __gpucc_neon_tbx(uint8_t *__d, const uint8_t *__t, const uint8_t *__idx,
                                       unsigned __lanes, unsigned __size) {
    for (unsigned __i = 0; __i < __lanes; ++__i) {
        unsigned __k = __idx[__i];
        if (__k < __size) __d[__i] = __t[__k];
    }
}

static __inline__ uint8x16_t vqtbx1q_u8(uint8x16_t __d, uint8x16_t __t, uint8x16_t __idx) {
    __gpucc_neon_tbx((uint8_t *)&__d, (const uint8_t *)&__t, (const uint8_t *)&__idx, 16, 16);
    return __d;
}
static __inline__ uint8x16_t vqtbl1q_u8(uint8x16_t __t, uint8x16_t __idx) {
    return vqtbx1q_u8(vdupq_n_u8(0), __t, __idx);
}
static __inline__ int8x16_t vqtbx1q_s8(int8x16_t __d, int8x16_t __t, uint8x16_t __idx) {
    return (int8x16_t)vqtbx1q_u8((uint8x16_t)__d, (uint8x16_t)__t, __idx);
}
static __inline__ int8x16_t vqtbl1q_s8(int8x16_t __t, uint8x16_t __idx) {
    return (int8x16_t)vqtbl1q_u8((uint8x16_t)__t, __idx);
}

static __inline__ uint8x8_t vqtbx1_u8(uint8x8_t __d, uint8x16_t __t, uint8x8_t __idx) {
    __gpucc_neon_tbx((uint8_t *)&__d, (const uint8_t *)&__t, (const uint8_t *)&__idx, 8, 16);
    return __d;
}
static __inline__ uint8x8_t vqtbl1_u8(uint8x16_t __t, uint8x8_t __idx) {
    uint8x8_t __zero = {0};
    return vqtbx1_u8(__zero, __t, __idx);
}
static __inline__ int8x8_t vqtbx1_s8(int8x8_t __d, int8x16_t __t, uint8x8_t __idx) {
    return (int8x8_t)vqtbx1_u8((uint8x8_t)__d, (uint8x16_t)__t, __idx);
}
static __inline__ int8x8_t vqtbl1_s8(int8x16_t __t, uint8x8_t __idx) {
    return (int8x8_t)vqtbl1_u8((uint8x16_t)__t, __idx);
}

static __inline__ uint8x8_t vtbx1_u8(uint8x8_t __d, uint8x8_t __t, uint8x8_t __idx) {
    __gpucc_neon_tbx((uint8_t *)&__d, (const uint8_t *)&__t, (const uint8_t *)&__idx, 8, 8);
    return __d;
}
static __inline__ uint8x8_t vtbl1_u8(uint8x8_t __t, uint8x8_t __idx) {
    uint8x8_t __zero = {0};
    return vtbx1_u8(__zero, __t, __idx);
}
static __inline__ int8x8_t vtbx1_s8(int8x8_t __d, int8x8_t __t, int8x8_t __idx) {
    return (int8x8_t)vtbx1_u8((uint8x8_t)__d, (uint8x8_t)__t, (uint8x8_t)__idx);
}
static __inline__ int8x8_t vtbl1_s8(int8x8_t __t, int8x8_t __idx) {
    return (int8x8_t)vtbl1_u8((uint8x8_t)__t, (uint8x8_t)__idx);
}

#define __GPUCC_NEON_TBL(__k, __s, __v, __tab, __ix) \
    static __inline__ __v vtbx##__k##_##__s(__v __d, __tab __t, __ix __idx) { \
        __gpucc_neon_tbx((uint8_t *)&__d, (const uint8_t *)&__t, (const uint8_t *)&__idx, 8, 8 * __k); \
        return __d; \
    } \
    static __inline__ __v vtbl##__k##_##__s(__tab __t, __ix __idx) { \
        __v __zero = {0}; \
        return vtbx##__k##_##__s(__zero, __t, __idx); \
    }
#define __GPUCC_NEON_TABLES(__s, __v, __ix) \
    __GPUCC_NEON_TBL(2, __s, __v##_t, __v##x2_t, __ix) \
    __GPUCC_NEON_TBL(3, __s, __v##_t, __v##x3_t, __ix) \
    __GPUCC_NEON_TBL(4, __s, __v##_t, __v##x4_t, __ix)
__GPUCC_NEON_TBL(1, p8, poly8x8_t, poly8x8_t, uint8x8_t)
__GPUCC_NEON_TABLES(p8, poly8x8, uint8x8_t)
__GPUCC_NEON_TABLES(s8, int8x8, int8x8_t)
__GPUCC_NEON_TABLES(u8, uint8x8, uint8x8_t)
#undef __GPUCC_NEON_TABLES
#undef __GPUCC_NEON_TBL

/* --- Reverse elements within each 64-, 32-, or 16-bit block --- */
#define __GPUCC_NEON_REV(__name, __type, ...) \
    static __inline__ __type __name(__type __a) { \
        return __builtin_shufflevector(__a, __a, __VA_ARGS__); \
    }
__GPUCC_NEON_REV(vrev64q_u8,  uint8x16_t,   7,6,5,4,3,2,1,0, 15,14,13,12,11,10,9,8)
__GPUCC_NEON_REV(vrev64q_s8,  int8x16_t,    7,6,5,4,3,2,1,0, 15,14,13,12,11,10,9,8)
__GPUCC_NEON_REV(vrev64q_u16, uint16x8_t,   3,2,1,0, 7,6,5,4)
__GPUCC_NEON_REV(vrev64q_s16, int16x8_t,    3,2,1,0, 7,6,5,4)
__GPUCC_NEON_REV(vrev64q_u32, uint32x4_t,   1,0, 3,2)
__GPUCC_NEON_REV(vrev64q_s32, int32x4_t,    1,0, 3,2)
__GPUCC_NEON_REV(vrev64q_f32, float32x4_t,  1,0, 3,2)
__GPUCC_NEON_REV(vrev32q_u8,  uint8x16_t,   3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12)
__GPUCC_NEON_REV(vrev32q_s8,  int8x16_t,    3,2,1,0, 7,6,5,4, 11,10,9,8, 15,14,13,12)
__GPUCC_NEON_REV(vrev32q_u16, uint16x8_t,   1,0, 3,2, 5,4, 7,6)
__GPUCC_NEON_REV(vrev32q_s16, int16x8_t,    1,0, 3,2, 5,4, 7,6)
__GPUCC_NEON_REV(vrev16q_u8,  uint8x16_t,   1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14)
__GPUCC_NEON_REV(vrev16q_s8,  int8x16_t,    1,0, 3,2, 5,4, 7,6, 9,8, 11,10, 13,12, 15,14)
__GPUCC_NEON_REV(vrev16_s8, int8x8_t, 1,0,3,2,5,4,7,6)
__GPUCC_NEON_REV(vrev32_s8, int8x8_t, 3,2,1,0,7,6,5,4)
__GPUCC_NEON_REV(vrev64_s8, int8x8_t, 7,6,5,4,3,2,1,0)
__GPUCC_NEON_REV(vrev16_u8, uint8x8_t, 1,0,3,2,5,4,7,6)
__GPUCC_NEON_REV(vrev32_u8, uint8x8_t, 3,2,1,0,7,6,5,4)
__GPUCC_NEON_REV(vrev64_u8, uint8x8_t, 7,6,5,4,3,2,1,0)
__GPUCC_NEON_REV(vrev16_p8, poly8x8_t, 1,0,3,2,5,4,7,6)
__GPUCC_NEON_REV(vrev32_p8, poly8x8_t, 3,2,1,0,7,6,5,4)
__GPUCC_NEON_REV(vrev64_p8, poly8x8_t, 7,6,5,4,3,2,1,0)
__GPUCC_NEON_REV(vrev32_s16, int16x4_t, 1,0,3,2)
__GPUCC_NEON_REV(vrev64_s16, int16x4_t, 3,2,1,0)
__GPUCC_NEON_REV(vrev32_u16, uint16x4_t, 1,0,3,2)
__GPUCC_NEON_REV(vrev64_u16, uint16x4_t, 3,2,1,0)
__GPUCC_NEON_REV(vrev32_p16, poly16x4_t, 1,0,3,2)
__GPUCC_NEON_REV(vrev64_p16, poly16x4_t, 3,2,1,0)
__GPUCC_NEON_REV(vrev64_s32, int32x2_t, 1,0)
__GPUCC_NEON_REV(vrev64_u32, uint32x2_t, 1,0)
__GPUCC_NEON_REV(vrev64_f32, float32x2_t, 1,0)
#undef __GPUCC_NEON_REV

/* Interleave halves, separate even/odd lanes, and transpose pairs.
 * A mask depends only on the number of lanes, not their element type. */
#define __GPUCC_NEON_SHUFFLE(__name, __type, ...) \
    static __inline__ __type __name(__type __a, __type __b) { \
        return __builtin_shufflevector(__a, __b, __VA_ARGS__); \
    }
#define __GPUCC_NEON_LANES_16(__s, __v, __infix) \
    __GPUCC_NEON_SHUFFLE(vzip1##__infix##__s, __v, 0,16, 1,17, 2,18, 3,19, 4,20, 5,21, 6,22, 7,23) \
    __GPUCC_NEON_SHUFFLE(vzip2##__infix##__s, __v, 8,24, 9,25, 10,26, 11,27, 12,28, 13,29, 14,30, 15,31) \
    __GPUCC_NEON_SHUFFLE(vuzp1##__infix##__s, __v, 0,2,4,6,8,10,12,14, 16,18,20,22,24,26,28,30) \
    __GPUCC_NEON_SHUFFLE(vuzp2##__infix##__s, __v, 1,3,5,7,9,11,13,15, 17,19,21,23,25,27,29,31) \
    __GPUCC_NEON_SHUFFLE(vtrn1##__infix##__s, __v, 0,16, 2,18, 4,20, 6,22, 8,24, 10,26, 12,28, 14,30) \
    __GPUCC_NEON_SHUFFLE(vtrn2##__infix##__s, __v, 1,17, 3,19, 5,21, 7,23, 9,25, 11,27, 13,29, 15,31)
#define __GPUCC_NEON_LANES_8(__s, __v, __infix) \
    __GPUCC_NEON_SHUFFLE(vzip1##__infix##__s, __v, 0,8, 1,9, 2,10, 3,11) \
    __GPUCC_NEON_SHUFFLE(vzip2##__infix##__s, __v, 4,12, 5,13, 6,14, 7,15) \
    __GPUCC_NEON_SHUFFLE(vuzp1##__infix##__s, __v, 0,2,4,6, 8,10,12,14) \
    __GPUCC_NEON_SHUFFLE(vuzp2##__infix##__s, __v, 1,3,5,7, 9,11,13,15) \
    __GPUCC_NEON_SHUFFLE(vtrn1##__infix##__s, __v, 0,8, 2,10, 4,12, 6,14) \
    __GPUCC_NEON_SHUFFLE(vtrn2##__infix##__s, __v, 1,9, 3,11, 5,13, 7,15)
#define __GPUCC_NEON_LANES_4(__s, __v, __infix) \
    __GPUCC_NEON_SHUFFLE(vzip1##__infix##__s, __v, 0,4, 1,5) \
    __GPUCC_NEON_SHUFFLE(vzip2##__infix##__s, __v, 2,6, 3,7) \
    __GPUCC_NEON_SHUFFLE(vuzp1##__infix##__s, __v, 0,2, 4,6) \
    __GPUCC_NEON_SHUFFLE(vuzp2##__infix##__s, __v, 1,3, 5,7) \
    __GPUCC_NEON_SHUFFLE(vtrn1##__infix##__s, __v, 0,4, 2,6) \
    __GPUCC_NEON_SHUFFLE(vtrn2##__infix##__s, __v, 1,5, 3,7)
#define __GPUCC_NEON_LANES_2(__s, __v, __infix) \
    __GPUCC_NEON_SHUFFLE(vzip1##__infix##__s, __v, 0,2) \
    __GPUCC_NEON_SHUFFLE(vzip2##__infix##__s, __v, 1,3) \
    __GPUCC_NEON_SHUFFLE(vuzp1##__infix##__s, __v, 0,2) \
    __GPUCC_NEON_SHUFFLE(vuzp2##__infix##__s, __v, 1,3) \
    __GPUCC_NEON_SHUFFLE(vtrn1##__infix##__s, __v, 0,2) \
    __GPUCC_NEON_SHUFFLE(vtrn2##__infix##__s, __v, 1,3)
#define __GPUCC_NEON_SHUFFLES(__s, __v, __t, __n) __GPUCC_NEON_LANES_##__n(__s, __v##_t, q_)
__GPUCC_NEON_Q_TYPES(__GPUCC_NEON_SHUFFLES)
#undef __GPUCC_NEON_SHUFFLES
#define __GPUCC_NEON_D_SHUFFLABLE(__apply) \
    __GPUCC_NEON_D_SMALL_INT(__apply) \
    __apply(f32, float32x2, float32_t, 2, float32x4_t, uint32x2_t) \
    __apply(p8,  poly8x8,   poly8_t,   8, poly8x16_t,  uint8x8_t) \
    __apply(p16, poly16x4,  poly16_t,  4, poly16x8_t,  uint16x4_t)
#define __GPUCC_NEON_D_SHUFFLES(__s, __v, __t, __n, __q, __m) __GPUCC_NEON_LANES_##__n(__s, __v##_t, _)
__GPUCC_NEON_D_SHUFFLABLE(__GPUCC_NEON_D_SHUFFLES)
#undef __GPUCC_NEON_D_SHUFFLES
#undef __GPUCC_NEON_LANES_2
#undef __GPUCC_NEON_LANES_4
#undef __GPUCC_NEON_LANES_8
#undef __GPUCC_NEON_LANES_16
#undef __GPUCC_NEON_SHUFFLE

#define __GPUCC_NEON_PAIR(__op, __s, __v, __infix) \
    static __inline__ __v##x2_t __op##__infix##__s(__v##_t __a, __v##_t __b) { \
        __v##x2_t __r; \
        __r.val[0] = __op##1##__infix##__s(__a, __b); \
        __r.val[1] = __op##2##__infix##__s(__a, __b); \
        return __r; \
    }
#define __GPUCC_NEON_PAIRS(__s, __v, __t, __n) \
    __GPUCC_NEON_PAIR(vzip, __s, __v, q_) \
    __GPUCC_NEON_PAIR(vuzp, __s, __v, q_) \
    __GPUCC_NEON_PAIR(vtrn, __s, __v, q_)
__GPUCC_NEON_Q_8_32(__GPUCC_NEON_PAIRS)
#undef __GPUCC_NEON_PAIRS
#define __GPUCC_NEON_D_PAIRS(__s, __v, __t, __n, __q, __m) \
    __GPUCC_NEON_PAIR(vzip, __s, __v, _) \
    __GPUCC_NEON_PAIR(vuzp, __s, __v, _) \
    __GPUCC_NEON_PAIR(vtrn, __s, __v, _)
__GPUCC_NEON_D_SHUFFLABLE(__GPUCC_NEON_D_PAIRS)
#undef __GPUCC_NEON_D_PAIRS
#undef __GPUCC_NEON_D_SHUFFLABLE
#undef __GPUCC_NEON_PAIR

/* Compute offsets in bytes, never in a potentially unaligned scalar array.
 * LD1/ST1 with multiple registers transfer whole vectors consecutively. */
#define __GPUCC_NEON_CONTIGUOUS(__s, __v, __t, __k) \
    static __inline__ __v##x##__k##_t vld1q_##__s##_x##__k(const __t *__p) { \
        const unsigned char *__in = (const unsigned char *)__p; \
        __v##x##__k##_t __r; \
        for (unsigned __i = 0; __i < __k; ++__i) \
            __r.val[__i] = (__v##_t)vld1q_u8(__in + 16 * __i); \
        return __r; \
    } \
    static __inline__ void vst1q_##__s##_x##__k(__t *__p, __v##x##__k##_t __a) { \
        unsigned char *__out = (unsigned char *)__p; \
        for (unsigned __i = 0; __i < __k; ++__i) \
            vst1q_u8(__out + 16 * __i, (uint8x16_t)__a.val[__i]); \
    }

/* LD2/ST2 are even/odd splits and their inverse, including for 64-bit lanes. */
#define __GPUCC_NEON_INTERLEAVED_2(__s, __v, __t) \
    static __inline__ __v##x2_t vld2q_##__s(const __t *__p) { \
        __v##x2_t __a = vld1q_##__s##_x2(__p); \
        __v##x2_t __r; \
        __r.val[0] = vuzp1q_##__s(__a.val[0], __a.val[1]); \
        __r.val[1] = vuzp2q_##__s(__a.val[0], __a.val[1]); \
        return __r; \
    } \
    static __inline__ void vst2q_##__s(__t *__p, __v##x2_t __a) { \
        __v##x2_t __r; \
        __r.val[0] = vzip1q_##__s(__a.val[0], __a.val[1]); \
        __r.val[1] = vzip2q_##__s(__a.val[0], __a.val[1]); \
        vst1q_##__s##_x2(__p, __r); \
    }

/* For LD3/LD4 and ST3/ST4, lane i of vector j belongs to element k*i+j.
 * Copy object representations (including floating-point payloads) through
 * unsigned char, without depending on libc in freestanding code. */
#define __GPUCC_NEON_STRIDED(__s, __v, __t, __n, __k, __infix) \
    static __inline__ __v##x##__k##_t vld##__k##__infix##__s(const __t *__p) { \
        const unsigned char *__in = (const unsigned char *)__p; \
        __v##x##__k##_t __r; \
        for (unsigned __j = 0; __j < __k; ++__j) { \
            unsigned char *__out = (unsigned char *)&__r.val[__j]; \
            for (unsigned __i = 0; __i < __n; ++__i) \
                for (unsigned __b = 0; __b < sizeof(__t); ++__b) \
                    __out[__i * sizeof(__t) + __b] = __in[(__k * __i + __j) * sizeof(__t) + __b]; \
        } \
        return __r; \
    } \
    static __inline__ void vst##__k##__infix##__s(__t *__p, __v##x##__k##_t __a) { \
        unsigned char *__out = (unsigned char *)__p; \
        for (unsigned __j = 0; __j < __k; ++__j) { \
            const unsigned char *__in = (const unsigned char *)&__a.val[__j]; \
            for (unsigned __i = 0; __i < __n; ++__i) \
                for (unsigned __b = 0; __b < sizeof(__t); ++__b) \
                    __out[(__k * __i + __j) * sizeof(__t) + __b] = __in[__i * sizeof(__t) + __b]; \
        } \
    }
#define __GPUCC_NEON_TRANSFERS(__s, __v, __t, __n) \
    __GPUCC_NEON_CONTIGUOUS(__s, __v, __t, 2) \
    __GPUCC_NEON_CONTIGUOUS(__s, __v, __t, 3) \
    __GPUCC_NEON_CONTIGUOUS(__s, __v, __t, 4) \
    __GPUCC_NEON_INTERLEAVED_2(__s, __v, __t) \
    __GPUCC_NEON_STRIDED(__s, __v, __t, __n, 3, q_) \
    __GPUCC_NEON_STRIDED(__s, __v, __t, __n, 4, q_)
__GPUCC_NEON_Q_TYPES(__GPUCC_NEON_TRANSFERS)
#undef __GPUCC_NEON_TRANSFERS
#define __GPUCC_NEON_D_TRANSFERS(__s, __v, __t, __n, __q, __m) \
    __GPUCC_NEON_STRIDED(__s, __v, __t, __n, 2, _) \
    __GPUCC_NEON_STRIDED(__s, __v, __t, __n, 3, _) \
    __GPUCC_NEON_STRIDED(__s, __v, __t, __n, 4, _)
__GPUCC_NEON_D_TYPES(__GPUCC_NEON_D_TRANSFERS)
#undef __GPUCC_NEON_D_TRANSFERS
#undef __GPUCC_NEON_STRIDED
#undef __GPUCC_NEON_INTERLEAVED_2
#undef __GPUCC_NEON_CONTIGUOUS
#undef __GPUCC_NEON_Q_TYPES
#undef __GPUCC_NEON_Q_8_32

/* Count bits in successively wider groups. The masks isolate each byte
 * while using word shifts available on both NEON and SSE2. */
static __inline__ uint8x16_t vcntq_u8(uint8x16_t __a) {
    uint32x4_t __x = (uint32x4_t)__a;
    uint32x4_t __m = vdupq_n_u32(0x33333333);
    __x = __x - ((__x >> 1) & vdupq_n_u32(0x55555555));
    __x = (__x & __m) + ((__x >> 2) & __m);
    return (uint8x16_t)((__x + (__x >> 4)) & vdupq_n_u32(0x0f0f0f0f));
}
static __inline__ int8x16_t vcntq_s8(int8x16_t __a) {
    return (int8x16_t)vcntq_u8((uint8x16_t)__a);
}

/* --- Horizontal Reductions & Pairwise (`vaddvq_*`, `vpaddq_*`) --- */
static __inline__ float32_t vaddvq_f32(float32x4_t __a) { return __gpucc_v128_hadd_all(__a); }
static __inline__ int32_t   vaddvq_s32(int32x4_t __a)   { return __gpucc_v128_hadd_all(__a); }
static __inline__ uint32_t  vaddvq_u32(uint32x4_t __a)  { return __gpucc_v128_hadd_all(__a); }
static __inline__ int16_t   vaddvq_s16(int16x8_t __a)   { return __gpucc_v128_hadd_all(__a); }
static __inline__ uint16_t  vaddvq_u16(uint16x8_t __a)  { return __gpucc_v128_hadd_all(__a); }
static __inline__ uint8_t   vaddvq_u8(uint8x16_t __a)   { return __gpucc_v128_hadd_all(__a); }

static __inline__ float32x4_t vpaddq_f32(float32x4_t __a, float32x4_t __b) { return __gpucc_v128_padd(__a, __b); }
static __inline__ int32x4_t   vpaddq_s32(int32x4_t __a, int32x4_t __b)     { return __gpucc_v128_padd(__a, __b); }
static __inline__ uint32x4_t  vpaddq_u32(uint32x4_t __a, uint32x4_t __b)   { return __gpucc_v128_padd(__a, __b); }
static __inline__ int16x8_t   vpaddq_s16(int16x8_t __a, int16x8_t __b)     { return __gpucc_v128_padd(__a, __b); }
static __inline__ uint16x8_t  vpaddq_u16(uint16x8_t __a, uint16x8_t __b)   { return __gpucc_v128_padd(__a, __b); }

/* There is no byte-width horizontal add on SSE. */
static __inline__ uint8x16_t vpaddq_u8(uint8x16_t __a, uint8x16_t __b) {
    return vuzp1q_u8(__a, __b) + vuzp2q_u8(__a, __b);
}
static __inline__ int8x16_t vpaddq_s8(int8x16_t __a, int8x16_t __b) {
    return (int8x16_t)vpaddq_u8((uint8x16_t)__a, (uint8x16_t)__b);
}

/* Each wider lane holds a pair. Shift its low half into place unsigned,
 * then sign- or zero-extend both halves before adding. */
#define __GPUCC_NEON_PADDL(__name, __src, __dst, __udst, __bits) \
    static __inline__ __dst __name(__src __a) { \
        __dst __lo = (__dst)((__udst)__a << __bits); \
        return (__lo >> __bits) + ((__dst)__a >> __bits); \
    }
__GPUCC_NEON_PADDL(vpaddlq_u8,  uint8x16_t, uint16x8_t, uint16x8_t, 8)
__GPUCC_NEON_PADDL(vpaddlq_s8,  int8x16_t,  int16x8_t,  uint16x8_t, 8)
__GPUCC_NEON_PADDL(vpaddlq_u16, uint16x8_t, uint32x4_t, uint32x4_t, 16)
__GPUCC_NEON_PADDL(vpaddlq_s16, int16x8_t,  int32x4_t,  uint32x4_t, 16)
__GPUCC_NEON_PADDL(vpaddlq_u32, uint32x4_t, uint64x2_t, uint64x2_t, 32)
__GPUCC_NEON_PADDL(vpaddlq_s32, int32x4_t,  int64x2_t,  uint64x2_t, 32)
#undef __GPUCC_NEON_PADDL

/* --- Immediate Lane Get / Set / Shift / Extract (`vgetq_lane_*`, `vsetq_lane_*`, `vextq_*`, `vshlq_n_*`, `vshrq_n_*`) --- */
#define vgetq_lane_f32(__v, __i) __gpucc_v128_get_lane((float32x4_t)(__v), (__i))
#define vgetq_lane_f64(__v, __i) __gpucc_v128_get_lane((float64x2_t)(__v), (__i))
#define vgetq_lane_s8(__v, __i)  __gpucc_v128_get_lane((int8x16_t)(__v), (__i))
#define vgetq_lane_u8(__v, __i)  __gpucc_v128_get_lane((uint8x16_t)(__v), (__i))
#define vgetq_lane_s16(__v, __i) __gpucc_v128_get_lane((int16x8_t)(__v), (__i))
#define vgetq_lane_u16(__v, __i) __gpucc_v128_get_lane((uint16x8_t)(__v), (__i))
#define vgetq_lane_s32(__v, __i) __gpucc_v128_get_lane((int32x4_t)(__v), (__i))
#define vgetq_lane_u32(__v, __i) __gpucc_v128_get_lane((uint32x4_t)(__v), (__i))
#define vgetq_lane_s64(__v, __i) __gpucc_v128_get_lane((int64x2_t)(__v), (__i))
#define vgetq_lane_u64(__v, __i) __gpucc_v128_get_lane((uint64x2_t)(__v), (__i))

#define vsetq_lane_f32(__x, __v, __i) __gpucc_v128_set_lane((float32x4_t)(__v), (__x), (__i))
#define vsetq_lane_f64(__x, __v, __i) __gpucc_v128_set_lane((float64x2_t)(__v), (__x), (__i))
#define vsetq_lane_s8(__x, __v, __i)  __gpucc_v128_set_lane((int8x16_t)(__v), (__x), (__i))
#define vsetq_lane_u8(__x, __v, __i)  __gpucc_v128_set_lane((uint8x16_t)(__v), (__x), (__i))
#define vsetq_lane_s16(__x, __v, __i) __gpucc_v128_set_lane((int16x8_t)(__v), (__x), (__i))
#define vsetq_lane_u16(__x, __v, __i) __gpucc_v128_set_lane((uint16x8_t)(__v), (__x), (__i))
#define vsetq_lane_s32(__x, __v, __i) __gpucc_v128_set_lane((int32x4_t)(__v), (__x), (__i))
#define vsetq_lane_u32(__x, __v, __i) __gpucc_v128_set_lane((uint32x4_t)(__v), (__x), (__i))
#define vsetq_lane_s64(__x, __v, __i) __gpucc_v128_set_lane((int64x2_t)(__v), (__x), (__i))
#define vsetq_lane_u64(__x, __v, __i) __gpucc_v128_set_lane((uint64x2_t)(__v), (__x), (__i))

/* The shared extract builtin permits a byte offset of 16 (the entire
 * second input), but ACLE requires an immediate in [0, lanes). Check the
 * lane before scaling, without evaluating either vector more than once. */
#define __gpucc_neon_ext(__type, __a, __b, __n, __bytes) \
    ((void)sizeof(char[(unsigned long)__n < 16 / (__bytes) ? 1 : -1]), \
     __gpucc_v128_ext_bytes((__type)__a, (__type)__b, __n * __bytes))
#define vextq_f32(__a, __b, __n) __gpucc_neon_ext(float32x4_t, (__a), (__b), (__n), 4)
#define vextq_f64(__a, __b, __n) __gpucc_neon_ext(float64x2_t, (__a), (__b), (__n), 8)
#define vextq_s64(__a, __b, __n) __gpucc_neon_ext(int64x2_t, (__a), (__b), (__n), 8)
#define vextq_u64(__a, __b, __n) __gpucc_neon_ext(uint64x2_t, (__a), (__b), (__n), 8)
#define vextq_s32(__a, __b, __n) __gpucc_neon_ext(int32x4_t, (__a), (__b), (__n), 4)
#define vextq_u32(__a, __b, __n) __gpucc_neon_ext(uint32x4_t, (__a), (__b), (__n), 4)
#define vextq_s16(__a, __b, __n) __gpucc_neon_ext(int16x8_t, (__a), (__b), (__n), 2)
#define vextq_u16(__a, __b, __n) __gpucc_neon_ext(uint16x8_t, (__a), (__b), (__n), 2)
#define vextq_s8(__a, __b, __n)  __gpucc_neon_ext(int8x16_t, (__a), (__b), (__n), 1)
#define vextq_u8(__a, __b, __n)  __gpucc_neon_ext(uint8x16_t, (__a), (__b), (__n), 1)

#define vshlq_n_s8(__v, __n)  ((int8x16_t)(__v) << (__n))
#define vshlq_n_u8(__v, __n)  ((uint8x16_t)(__v) << (__n))
#define vshlq_n_s16(__v, __n) ((int16x8_t)(__v) << (__n))
#define vshlq_n_u16(__v, __n) ((uint16x8_t)(__v) << (__n))
#define vshlq_n_s32(__v, __n) ((int32x4_t)(__v) << (__n))
#define vshlq_n_u32(__v, __n) ((uint32x4_t)(__v) << (__n))
#define vshlq_n_s64(__v, __n) ((int64x2_t)(__v) << (__n))
#define vshlq_n_u64(__v, __n) ((uint64x2_t)(__v) << (__n))
#define vshrq_n_s8(__v, __n)  ((int8x16_t)(__v) >> (__n))
#define vshrq_n_u8(__v, __n)  ((uint8x16_t)(__v) >> (__n))
#define vshrq_n_s16(__v, __n) ((int16x8_t)(__v) >> (__n))
#define vshrq_n_u16(__v, __n) ((uint16x8_t)(__v) >> (__n))
#define vshrq_n_s32(__v, __n) ((int32x4_t)(__v) >> (__n))
#define vshrq_n_u32(__v, __n) ((uint32x4_t)(__v) >> (__n))
#define vshrq_n_s64(__v, __n) ((int64x2_t)(__v) >> (__n))
#define vshrq_n_u64(__v, __n) ((uint64x2_t)(__v) >> (__n))

/* --- D-register loads, broadcasts and D/Q joins --- */
#define __GPUCC_NEON_D_BASE(__s, __v, __t, __n, __q, __m) \
    static __inline__ __v##_t vdup_n_##__s(__t __x) { return __gpucc_v128_splat_d_##__s(__x); } \
    static __inline__ __v##_t vmov_n_##__s(__t __x) { return vdup_n_##__s(__x); } \
    static __inline__ __v##_t vcreate_##__s(uint64_t __x) { \
        uint64x1_t __bits = { __x }; return (__v##_t)__bits; \
    } \
    static __inline__ __v##_t vget_low_##__s(__q __x) { return __gpucc_v128_low(__x); } \
    static __inline__ __v##_t vget_high_##__s(__q __x) { return __gpucc_v128_high(__x); } \
    static __inline__ __q vcombine_##__s(__v##_t __a, __v##_t __b) { return __gpucc_v128_combine(__a, __b); } \
    static __inline__ __v##_t vld1_##__s(const __t *__p) { return __gpucc_v128_loadu_d_##__s(__p); } \
    static __inline__ void vst1_##__s(__t *__p, __v##_t __x) { __gpucc_v128_storeu(__p, __x); } \
    static __inline__ __v##_t vld1_dup_##__s(const __t *__p) { return vdup_n_##__s(*__p); } \
    static __inline__ __v##_t vbsl_##__s(__m __mask, __v##_t __a, __v##_t __b) { \
        return __gpucc_v128_bsl((__v##_t)__mask, __a, __b); \
    }
__GPUCC_NEON_D_TYPES(__GPUCC_NEON_D_BASE)
#undef __GPUCC_NEON_D_BASE

/* Lane immediates stay at the call site for the frontend's bounds check. */
#define vget_lane_s8(__v, __i) __gpucc_v128_get_lane((int8x8_t)(__v), (__i))
#define vset_lane_s8(__x, __v, __i) __gpucc_v128_set_lane((int8x8_t)(__v), (__x), (__i))
#define vdup_lane_s8(__v, __i) vdup_n_s8(vget_lane_s8(__v, __i))
#define vdupq_lane_s8(__v, __i) __gpucc_v128_splat_s8(vget_lane_s8(__v, __i))
#define vld1_lane_s8(__p, __v, __i) vset_lane_s8(*(__p), __v, __i)
#define vst1_lane_s8(__p, __v, __i) ((void)(*(__p) = vget_lane_s8(__v, __i)))
#define vext_s8(__a, __b, __i) __gpucc_neon_ext_d(int8x8_t, (__a), (__b), (__i), 1)
#define vget_lane_u8(__v, __i) __gpucc_v128_get_lane((uint8x8_t)(__v), (__i))
#define vset_lane_u8(__x, __v, __i) __gpucc_v128_set_lane((uint8x8_t)(__v), (__x), (__i))
#define vdup_lane_u8(__v, __i) vdup_n_u8(vget_lane_u8(__v, __i))
#define vdupq_lane_u8(__v, __i) __gpucc_v128_splat_u8(vget_lane_u8(__v, __i))
#define vld1_lane_u8(__p, __v, __i) vset_lane_u8(*(__p), __v, __i)
#define vst1_lane_u8(__p, __v, __i) ((void)(*(__p) = vget_lane_u8(__v, __i)))
#define vext_u8(__a, __b, __i) __gpucc_neon_ext_d(uint8x8_t, (__a), (__b), (__i), 1)
#define vget_lane_s16(__v, __i) __gpucc_v128_get_lane((int16x4_t)(__v), (__i))
#define vset_lane_s16(__x, __v, __i) __gpucc_v128_set_lane((int16x4_t)(__v), (__x), (__i))
#define vdup_lane_s16(__v, __i) vdup_n_s16(vget_lane_s16(__v, __i))
#define vdupq_lane_s16(__v, __i) __gpucc_v128_splat_s16(vget_lane_s16(__v, __i))
#define vld1_lane_s16(__p, __v, __i) vset_lane_s16(*(__p), __v, __i)
#define vst1_lane_s16(__p, __v, __i) ((void)(*(__p) = vget_lane_s16(__v, __i)))
#define vext_s16(__a, __b, __i) __gpucc_neon_ext_d(int16x4_t, (__a), (__b), (__i), 2)
#define vget_lane_u16(__v, __i) __gpucc_v128_get_lane((uint16x4_t)(__v), (__i))
#define vset_lane_u16(__x, __v, __i) __gpucc_v128_set_lane((uint16x4_t)(__v), (__x), (__i))
#define vdup_lane_u16(__v, __i) vdup_n_u16(vget_lane_u16(__v, __i))
#define vdupq_lane_u16(__v, __i) __gpucc_v128_splat_u16(vget_lane_u16(__v, __i))
#define vld1_lane_u16(__p, __v, __i) vset_lane_u16(*(__p), __v, __i)
#define vst1_lane_u16(__p, __v, __i) ((void)(*(__p) = vget_lane_u16(__v, __i)))
#define vext_u16(__a, __b, __i) __gpucc_neon_ext_d(uint16x4_t, (__a), (__b), (__i), 2)
#define vget_lane_s32(__v, __i) __gpucc_v128_get_lane((int32x2_t)(__v), (__i))
#define vset_lane_s32(__x, __v, __i) __gpucc_v128_set_lane((int32x2_t)(__v), (__x), (__i))
#define vdup_lane_s32(__v, __i) vdup_n_s32(vget_lane_s32(__v, __i))
#define vdupq_lane_s32(__v, __i) __gpucc_v128_splat_s32(vget_lane_s32(__v, __i))
#define vld1_lane_s32(__p, __v, __i) vset_lane_s32(*(__p), __v, __i)
#define vst1_lane_s32(__p, __v, __i) ((void)(*(__p) = vget_lane_s32(__v, __i)))
#define vext_s32(__a, __b, __i) __gpucc_neon_ext_d(int32x2_t, (__a), (__b), (__i), 4)
#define vget_lane_u32(__v, __i) __gpucc_v128_get_lane((uint32x2_t)(__v), (__i))
#define vset_lane_u32(__x, __v, __i) __gpucc_v128_set_lane((uint32x2_t)(__v), (__x), (__i))
#define vdup_lane_u32(__v, __i) vdup_n_u32(vget_lane_u32(__v, __i))
#define vdupq_lane_u32(__v, __i) __gpucc_v128_splat_u32(vget_lane_u32(__v, __i))
#define vld1_lane_u32(__p, __v, __i) vset_lane_u32(*(__p), __v, __i)
#define vst1_lane_u32(__p, __v, __i) ((void)(*(__p) = vget_lane_u32(__v, __i)))
#define vext_u32(__a, __b, __i) __gpucc_neon_ext_d(uint32x2_t, (__a), (__b), (__i), 4)
#define vget_lane_s64(__v, __i) __gpucc_v128_get_lane((int64x1_t)(__v), (__i))
#define vset_lane_s64(__x, __v, __i) __gpucc_v128_set_lane((int64x1_t)(__v), (__x), (__i))
#define vdup_lane_s64(__v, __i) vdup_n_s64(vget_lane_s64(__v, __i))
#define vdupq_lane_s64(__v, __i) __gpucc_v128_splat_s64(vget_lane_s64(__v, __i))
#define vld1_lane_s64(__p, __v, __i) vset_lane_s64(*(__p), __v, __i)
#define vst1_lane_s64(__p, __v, __i) ((void)(*(__p) = vget_lane_s64(__v, __i)))
#define vext_s64(__a, __b, __i) __gpucc_neon_ext_d(int64x1_t, (__a), (__b), (__i), 8)
#define vget_lane_u64(__v, __i) __gpucc_v128_get_lane((uint64x1_t)(__v), (__i))
#define vset_lane_u64(__x, __v, __i) __gpucc_v128_set_lane((uint64x1_t)(__v), (__x), (__i))
#define vdup_lane_u64(__v, __i) vdup_n_u64(vget_lane_u64(__v, __i))
#define vdupq_lane_u64(__v, __i) __gpucc_v128_splat_u64(vget_lane_u64(__v, __i))
#define vld1_lane_u64(__p, __v, __i) vset_lane_u64(*(__p), __v, __i)
#define vst1_lane_u64(__p, __v, __i) ((void)(*(__p) = vget_lane_u64(__v, __i)))
#define vext_u64(__a, __b, __i) __gpucc_neon_ext_d(uint64x1_t, (__a), (__b), (__i), 8)
#define vget_lane_f32(__v, __i) __gpucc_v128_get_lane((float32x2_t)(__v), (__i))
#define vset_lane_f32(__x, __v, __i) __gpucc_v128_set_lane((float32x2_t)(__v), (__x), (__i))
#define vdup_lane_f32(__v, __i) vdup_n_f32(vget_lane_f32(__v, __i))
#define vdupq_lane_f32(__v, __i) __gpucc_v128_splat_f32(vget_lane_f32(__v, __i))
#define vld1_lane_f32(__p, __v, __i) vset_lane_f32(*(__p), __v, __i)
#define vst1_lane_f32(__p, __v, __i) ((void)(*(__p) = vget_lane_f32(__v, __i)))
#define vext_f32(__a, __b, __i) __gpucc_neon_ext_d(float32x2_t, (__a), (__b), (__i), 4)
#define vget_lane_f64(__v, __i) __gpucc_v128_get_lane((float64x1_t)(__v), (__i))
#define vset_lane_f64(__x, __v, __i) __gpucc_v128_set_lane((float64x1_t)(__v), (__x), (__i))
#define vdup_lane_f64(__v, __i) vdup_n_f64(vget_lane_f64(__v, __i))
#define vdupq_lane_f64(__v, __i) __gpucc_v128_splat_f64(vget_lane_f64(__v, __i))
#define vld1_lane_f64(__p, __v, __i) vset_lane_f64(*(__p), __v, __i)
#define vst1_lane_f64(__p, __v, __i) ((void)(*(__p) = vget_lane_f64(__v, __i)))
#define vext_f64(__a, __b, __i) __gpucc_neon_ext_d(float64x1_t, (__a), (__b), (__i), 8)
#define vget_lane_p8(__v, __i) __gpucc_v128_get_lane((poly8x8_t)(__v), (__i))
#define vset_lane_p8(__x, __v, __i) __gpucc_v128_set_lane((poly8x8_t)(__v), (__x), (__i))
#define vdup_lane_p8(__v, __i) vdup_n_p8(vget_lane_p8(__v, __i))
#define vdupq_lane_p8(__v, __i) __gpucc_v128_splat_p8(vget_lane_p8(__v, __i))
#define vld1_lane_p8(__p, __v, __i) vset_lane_p8(*(__p), __v, __i)
#define vst1_lane_p8(__p, __v, __i) ((void)(*(__p) = vget_lane_p8(__v, __i)))
#define vext_p8(__a, __b, __i) __gpucc_neon_ext_d(poly8x8_t, (__a), (__b), (__i), 1)
#define vget_lane_p16(__v, __i) __gpucc_v128_get_lane((poly16x4_t)(__v), (__i))
#define vset_lane_p16(__x, __v, __i) __gpucc_v128_set_lane((poly16x4_t)(__v), (__x), (__i))
#define vdup_lane_p16(__v, __i) vdup_n_p16(vget_lane_p16(__v, __i))
#define vdupq_lane_p16(__v, __i) __gpucc_v128_splat_p16(vget_lane_p16(__v, __i))
#define vld1_lane_p16(__p, __v, __i) vset_lane_p16(*(__p), __v, __i)
#define vst1_lane_p16(__p, __v, __i) ((void)(*(__p) = vget_lane_p16(__v, __i)))
#define vext_p16(__a, __b, __i) __gpucc_neon_ext_d(poly16x4_t, (__a), (__b), (__i), 2)
#define __gpucc_neon_ext_d(__type, __a, __b, __n, __bytes) \
    ((void)sizeof(char[(unsigned long)__n < 8 / (__bytes) ? 1 : -1]), \
     __gpucc_v128_ext_bytes((__type)__a, (__type)__b, __n * __bytes))

#define __GPUCC_NEON_CAST_PAIR(__s1, __v1, __s2, __v2) \
    static __inline__ __v1 vreinterpret_##__s1##_##__s2(__v2 __a) { return (__v1)__a; } \
    static __inline__ __v2 vreinterpret_##__s2##_##__s1(__v1 __a) { return (__v2)__a; }
#define __GPUCC_NEON_WITH_8(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s8, int8x8_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u8, uint8x8_t)
#define __GPUCC_NEON_WITH_8_16(__s, __v) \
    __GPUCC_NEON_WITH_8(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s16, int16x4_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u16, uint16x4_t)
#define __GPUCC_NEON_WITH_8_32(__s, __v) \
    __GPUCC_NEON_WITH_8_16(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s32, int32x2_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u32, uint32x2_t)
#define __GPUCC_NEON_WITH_INTS(__s, __v) \
    __GPUCC_NEON_WITH_8_32(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, s64, int64x1_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, u64, uint64x1_t)
__GPUCC_NEON_CAST_PAIR(s8, int8x8_t, u8, uint8x8_t)
__GPUCC_NEON_WITH_8(s16, int16x4_t)
__GPUCC_NEON_WITH_8(u16, uint16x4_t)
__GPUCC_NEON_CAST_PAIR(s16, int16x4_t, u16, uint16x4_t)
__GPUCC_NEON_WITH_8_16(s32, int32x2_t)
__GPUCC_NEON_WITH_8_16(u32, uint32x2_t)
__GPUCC_NEON_CAST_PAIR(s32, int32x2_t, u32, uint32x2_t)
__GPUCC_NEON_WITH_8_32(s64, int64x1_t)
__GPUCC_NEON_WITH_8_32(u64, uint64x1_t)
__GPUCC_NEON_CAST_PAIR(s64, int64x1_t, u64, uint64x1_t)
__GPUCC_NEON_WITH_INTS(f32, float32x2_t)
__GPUCC_NEON_WITH_INTS(f64, float64x1_t)
__GPUCC_NEON_CAST_PAIR(f32, float32x2_t, f64, float64x1_t)
#define __GPUCC_NEON_CAST_POLY(__s, __v) \
    __GPUCC_NEON_WITH_INTS(__s, __v) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, f32, float32x2_t) \
    __GPUCC_NEON_CAST_PAIR(__s, __v, f64, float64x1_t)
__GPUCC_NEON_CAST_POLY(p8, poly8x8_t)
__GPUCC_NEON_CAST_POLY(p16, poly16x4_t)
__GPUCC_NEON_CAST_PAIR(p8, poly8x8_t, p16, poly16x4_t)
#undef __GPUCC_NEON_CAST_POLY
#undef __GPUCC_NEON_WITH_INTS
#undef __GPUCC_NEON_WITH_8_32
#undef __GPUCC_NEON_WITH_8_16
#undef __GPUCC_NEON_WITH_8
#undef __GPUCC_NEON_CAST_PAIR

/* Arithmetic, comparisons and bitwise masks. Use unsigned intermediates
 * wherever ACLE specifies wrapping on signed overflow. */
#define __GPUCC_NEON_D_ARITH(__s, __v, __t, __n, __q, __m) \
    static __inline__ __v##_t vadd_##__s(__v##_t __a, __v##_t __b) { return __a + __b; } \
    static __inline__ __v##_t vsub_##__s(__v##_t __a, __v##_t __b) { return __a - __b; } \
    static __inline__ __m vceq_##__s(__v##_t __a, __v##_t __b) { return (__m)(__a == __b); } \
    static __inline__ __m vcgt_##__s(__v##_t __a, __v##_t __b) { return (__m)(__a > __b); } \
    static __inline__ __m vcge_##__s(__v##_t __a, __v##_t __b) { return (__m)(__a >= __b); } \
    static __inline__ __m vclt_##__s(__v##_t __a, __v##_t __b) { return (__m)(__a < __b); } \
    static __inline__ __m vcle_##__s(__v##_t __a, __v##_t __b) { return (__m)(__a <= __b); }
__GPUCC_NEON_D_NUM(__GPUCC_NEON_D_ARITH)
#undef __GPUCC_NEON_D_ARITH
#define __GPUCC_NEON_D_LOGIC(__s, __v, __t, __n, __q, __m) \
    static __inline__ __v##_t vand_##__s(__v##_t __a, __v##_t __b) { return __a & __b; } \
    static __inline__ __v##_t vorr_##__s(__v##_t __a, __v##_t __b) { return __a | __b; } \
    static __inline__ __v##_t veor_##__s(__v##_t __a, __v##_t __b) { return __a ^ __b; } \
    static __inline__ __v##_t vbic_##__s(__v##_t __a, __v##_t __b) { return __a & ~__b; } \
    static __inline__ __v##_t vorn_##__s(__v##_t __a, __v##_t __b) { return __a | ~__b; } \
    static __inline__ __v##_t vmvn_##__s(__v##_t __a) { return ~__a; } \
    static __inline__ __m vtst_##__s(__v##_t __a, __v##_t __b) { return (__m)((__a & __b) != 0); }
__GPUCC_NEON_D_INT(__GPUCC_NEON_D_LOGIC)
__GPUCC_NEON_D_LOGIC(p8, poly8x8, poly8_t, 8, poly8x16_t, uint8x8_t)
__GPUCC_NEON_D_LOGIC(p16, poly16x4, poly16_t, 4, poly16x8_t, uint16x4_t)
#undef __GPUCC_NEON_D_LOGIC
#define __GPUCC_NEON_D_SIGNED(__s, __v) \
    static __inline__ __v vabs_##__s(__v __x) { return __gpucc_v128_abs(__x); } \
    static __inline__ __v vneg_##__s(__v __x) { return -__x; }
__GPUCC_NEON_D_SIGNED(s8, int8x8_t)
__GPUCC_NEON_D_SIGNED(s16, int16x4_t)
__GPUCC_NEON_D_SIGNED(s32, int32x2_t)
__GPUCC_NEON_D_SIGNED(s64, int64x1_t)
__GPUCC_NEON_D_SIGNED(f32, float32x2_t)
__GPUCC_NEON_D_SIGNED(f64, float64x1_t)
#undef __GPUCC_NEON_D_SIGNED

#define __GPUCC_NEON_D_MUL(__s, __v, __t, __n, __q, __m) \
    static __inline__ __v##_t vmul_##__s(__v##_t __a, __v##_t __b) { return __a * __b; } \
    static __inline__ __v##_t vmul_n_##__s(__v##_t __a, __t __x) { return __a * vdup_n_##__s(__x); } \
    static __inline__ __v##_t vmla_##__s(__v##_t __c, __v##_t __a, __v##_t __b) { return __c + __a * __b; } \
    static __inline__ __v##_t vmls_##__s(__v##_t __c, __v##_t __a, __v##_t __b) { return __c - __a * __b; } \
    static __inline__ __v##_t vmla_n_##__s(__v##_t __c, __v##_t __a, __t __x) { return __c + vmul_n_##__s(__a, __x); } \
    static __inline__ __v##_t vmls_n_##__s(__v##_t __c, __v##_t __a, __t __x) { return __c - vmul_n_##__s(__a, __x); } \
    static __inline__ __v##_t vmin_##__s(__v##_t __a, __v##_t __b) { return __gpucc_v128_min(__a, __b); } \
    static __inline__ __v##_t vmax_##__s(__v##_t __a, __v##_t __b) { return __gpucc_v128_max(__a, __b); }
__GPUCC_NEON_D_SMALL_INT(__GPUCC_NEON_D_MUL)
__GPUCC_NEON_D_MUL(f32, float32x2, float32_t, 2, float32x4_t, uint32x2_t)
__GPUCC_NEON_D_MUL(f64, float64x1, float64_t, 1, float64x2_t, uint64x1_t)
#undef __GPUCC_NEON_D_MUL
#define __GPUCC_NEON_D_FLOAT(__s, __v) \
    static __inline__ __v vfma_##__s(__v __c, __v __a, __v __b) { return __gpucc_v128_fma(__c, __a, __b); } \
    static __inline__ __v vfms_##__s(__v __c, __v __a, __v __b) { return __gpucc_v128_fms(__c, __a, __b); } \
    static __inline__ __v vdiv_##__s(__v __a, __v __b) { return __a / __b; } \
    static __inline__ __v vabd_##__s(__v __a, __v __b) { return vabs_##__s(__a - __b); }
__GPUCC_NEON_D_FLOAT(f32, float32x2_t)
__GPUCC_NEON_D_FLOAT(f64, float64x1_t)
#undef __GPUCC_NEON_D_FLOAT
static __inline__ float32x2_t vcvt_f32_s32(int32x2_t __a) { return __gpucc_v128_cvt_s32_f32(__a); }
static __inline__ float32x2_t vcvt_f32_u32(uint32x2_t __a) { return __gpucc_v128_cvt_u32_f32(__a); }
/* FCVTZS/FCVTZU saturate on overflow and convert NaNs to zero. SSE's
 * truncating conversions return an indefinite integer for out-of-range
 * inputs, so sanitize those lanes and restore the limits explicitly. */
static __inline__ int32x2_t vcvt_s32_f32(float32x2_t __a) {
    float32x2_t __zero = vdup_n_f32(0.0f);
    uint32x2_t __hi = vcge_f32(__a, vdup_n_f32(2147483648.0f));
    uint32x2_t __lo = vclt_f32(__a, vdup_n_f32(-2147483648.0f));
    uint32x2_t __ok = vceq_f32(__a, __a) & ~(__hi | __lo);
    int32x2_t __r = __gpucc_v128_cvt_f32_s32(vbsl_f32(__ok, __a, __zero));
    __r = vbsl_s32(__hi, vdup_n_s32(INT32_MAX), __r);
    return vbsl_s32(__lo, vdup_n_s32(INT32_MIN), __r);
}
static __inline__ uint32x2_t vcvt_u32_f32(float32x2_t __a) {
    float32x2_t __zero = vdup_n_f32(0.0f);
    uint32x2_t __hi = vcge_f32(__a, vdup_n_f32(4294967296.0f));
    uint32x2_t __ok = vcgt_f32(__a, __zero) & ~__hi;
    return __hi | __gpucc_v128_cvt_f32_u32(vbsl_f32(__ok, __a, __zero));
}

/* Halving without adding in the narrow lane first. The arithmetic right
 * shift of the XOR handles negative odd sums as well as positive ones. */
#define __GPUCC_NEON_D_HALF(__s, __v, __t, __n, __q, __m) \
    static __inline__ __v##_t vhadd_##__s(__v##_t __a, __v##_t __b) { \
        return (__a & __b) + ((__a ^ __b) >> 1); \
    } \
    static __inline__ __v##_t vrhadd_##__s(__v##_t __a, __v##_t __b) { \
        return (__a | __b) - ((__a ^ __b) >> 1); \
    } \
    static __inline__ __v##_t vabd_##__s(__v##_t __a, __v##_t __b) { \
        return (__v##_t)((__m)vmax_##__s(__a, __b) - (__m)vmin_##__s(__a, __b)); \
    } \
    static __inline__ __v##_t vaba_##__s(__v##_t __c, __v##_t __a, __v##_t __b) { \
        return (__v##_t)((__m)__c + (__m)vabd_##__s(__a, __b)); \
    }
__GPUCC_NEON_D_SMALL_INT(__GPUCC_NEON_D_HALF)
#undef __GPUCC_NEON_D_HALF

/* SSE has no saturating 32/64-bit add/sub. Detect signed overflow by the
 * sign changes of the wrapped sum/difference, unsigned by carry/borrow. */
#define __GPUCC_NEON_SAT_SHORT(__s, __v) \
    static __inline__ __v vqadd_##__s(__v __a, __v __b) { return __gpucc_v128_qadd(__a, __b); } \
    static __inline__ __v vqsub_##__s(__v __a, __v __b) { return __gpucc_v128_qsub(__a, __b); }
__GPUCC_NEON_SAT_SHORT(s8, int8x8_t)
__GPUCC_NEON_SAT_SHORT(u8, uint8x8_t)
__GPUCC_NEON_SAT_SHORT(s16, int16x4_t)
__GPUCC_NEON_SAT_SHORT(u16, uint16x4_t)
#undef __GPUCC_NEON_SAT_SHORT
#define __GPUCC_NEON_SAT_LONG(__s, __u, __v, __m, __bits, __max) \
    static __inline__ __v vqadd_##__s(__v __a, __v __b) { \
        __v __r = (__v)((__m)__a + (__m)__b); \
        __m __ov = (__m)(((__r ^ __a) & (__r ^ __b)) >> (__bits - 1)); \
        return vbsl_##__s(__ov, (__a >> (__bits - 1)) ^ vdup_n_##__s(__max), __r); \
    } \
    static __inline__ __v vqsub_##__s(__v __a, __v __b) { \
        __v __r = (__v)((__m)__a - (__m)__b); \
        __m __ov = (__m)(((__a ^ __b) & (__a ^ __r)) >> (__bits - 1)); \
        return vbsl_##__s(__ov, (__a >> (__bits - 1)) ^ vdup_n_##__s(__max), __r); \
    } \
    static __inline__ __m vqadd_##__u(__m __a, __m __b) { \
        __m __r = __a + __b; return __r | (__m)(__r < __a); \
    } \
    static __inline__ __m vqsub_##__u(__m __a, __m __b) { return (__a - __b) & (__m)(__a >= __b); }
__GPUCC_NEON_SAT_LONG(s32, u32, int32x2_t, uint32x2_t, 32, INT32_MAX)
__GPUCC_NEON_SAT_LONG(s64, u64, int64x1_t, uint64x1_t, 64, INT64_MAX)
#undef __GPUCC_NEON_SAT_LONG

/* Pairwise order is [a0+a1, ..., b0+b1, ...], not the low half of
 * a Q pairwise add. De-interleave at D width before combining lanes. */
#define __GPUCC_NEON_D_PAIRWISE(__s, __v, __t, __n, __q, __m) \
    static __inline__ __v##_t vpadd_##__s(__v##_t __a, __v##_t __b) { \
        return vuzp1_##__s(__a, __b) + vuzp2_##__s(__a, __b); \
    } \
    static __inline__ __v##_t vpmax_##__s(__v##_t __a, __v##_t __b) { \
        return vmax_##__s(vuzp1_##__s(__a, __b), vuzp2_##__s(__a, __b)); \
    } \
    static __inline__ __v##_t vpmin_##__s(__v##_t __a, __v##_t __b) { \
        return vmin_##__s(vuzp1_##__s(__a, __b), vuzp2_##__s(__a, __b)); \
    }
__GPUCC_NEON_D_SMALL_INT(__GPUCC_NEON_D_PAIRWISE)
__GPUCC_NEON_D_PAIRWISE(f32, float32x2, float32_t, 2, float32x4_t, uint32x2_t)
#undef __GPUCC_NEON_D_PAIRWISE

/* Horizontal D reductions use only the logical lanes. */
#define __GPUCC_NEON_REDUCE(__s, __v, __t, __n, __q, __m) \
    static __inline__ __t vaddv_##__s(__v##_t __a) { return __gpucc_v128_hadd_all(__a); } \
    static __inline__ __t vmaxv_##__s(__v##_t __a) { \
        for (int __i = __n; __i > 1; __i >>= 1) __a = vpmax_##__s(__a, __a); \
        return __a[0]; \
    } \
    static __inline__ __t vminv_##__s(__v##_t __a) { \
        for (int __i = __n; __i > 1; __i >>= 1) __a = vpmin_##__s(__a, __a); \
        return __a[0]; \
    }
__GPUCC_NEON_D_SMALL_INT(__GPUCC_NEON_REDUCE)
__GPUCC_NEON_REDUCE(f32, float32x2, float32_t, 2, float32x4_t, uint32x2_t)
#undef __GPUCC_NEON_REDUCE

/* Widen by interleaving extension lanes (little-endian LP64). Narrow by
 * concatenating even lanes from the low and high halves. No conversion of
 * either half through floating point, even for bit patterns encoding NaNs. */
#define __GPUCC_NEON_WIDE(__s, __w, __d, __q, __wide_d, __wide_q, __t, __ext, __lo, __hi, __um) \
    static __inline__ __wide_q vmovl_##__s(__d __a) { \
        __d __b = __ext; \
        return (__wide_q)vcombine_##__s(vzip1_##__s(__a, __b), vzip2_##__s(__a, __b)); \
    } \
    static __inline__ __d vmovn_##__w(__wide_q __a) { \
        __q __x = (__q)__a; \
        return vuzp1_##__s(vget_low_##__s(__x), vget_high_##__s(__x)); \
    } \
    static __inline__ __d vqmovn_##__w(__wide_q __a) { \
        __wide_q __x = __gpucc_v128_max(__a, vdupq_n_##__w(__lo)); \
        return vmovn_##__w(__gpucc_v128_min(__x, vdupq_n_##__w(__hi))); \
    } \
    static __inline__ __wide_q vaddl_##__s(__d __a, __d __b) { return vmovl_##__s(__a) + vmovl_##__s(__b); } \
    static __inline__ __wide_q vsubl_##__s(__d __a, __d __b) { return vmovl_##__s(__a) - vmovl_##__s(__b); } \
    static __inline__ __wide_q vaddw_##__s(__wide_q __a, __d __b) { return __a + vmovl_##__s(__b); } \
    static __inline__ __wide_q vsubw_##__s(__wide_q __a, __d __b) { return __a - vmovl_##__s(__b); } \
    static __inline__ __wide_q vmull_##__s(__d __a, __d __b) { return vmovl_##__s(__a) * vmovl_##__s(__b); } \
    static __inline__ __wide_q vmull_n_##__s(__d __a, __t __b) { return vmull_##__s(__a, vdup_n_##__s(__b)); } \
    static __inline__ __wide_q vmlal_##__s(__wide_q __c, __d __a, __d __b) { return __c + vmull_##__s(__a, __b); } \
    static __inline__ __wide_q vmlsl_##__s(__wide_q __c, __d __a, __d __b) { return __c - vmull_##__s(__a, __b); } \
    static __inline__ __wide_q vmlal_n_##__s(__wide_q __c, __d __a, __t __b) { return __c + vmull_n_##__s(__a, __b); } \
    static __inline__ __wide_q vmlsl_n_##__s(__wide_q __c, __d __a, __t __b) { return __c - vmull_n_##__s(__a, __b); } \
    static __inline__ __wide_q vabdl_##__s(__d __a, __d __b) { \
        return vsubl_##__s(vmax_##__s(__a, __b), vmin_##__s(__a, __b)); \
    } \
    static __inline__ __wide_q vabal_##__s(__wide_q __c, __d __a, __d __b) { return __c + vabdl_##__s(__a, __b); } \
    static __inline__ __wide_d vpaddl_##__s(__d __a) { \
        return vget_low_##__w(vpaddlq_##__s(vcombine_##__s(__a, __a))); \
    } \
    static __inline__ __wide_d vpadal_##__s(__wide_d __c, __d __a) { return __c + vpaddl_##__s(__a); } \
    static __inline__ __wide_q vshll_n_##__s(__d __a, const int __n) { \
        return (__wide_q)((__um)vmovl_##__s(__a) << __n); \
    } \
    static __inline__ __wide_q __gpucc_round_##__w(__wide_q __a, int __n) { \
        __wide_q __x = __a >> (__n - 1); \
        return (__x >> 1) + (__x & vdupq_n_##__w(1)); \
    } \
    static __inline__ __d vshrn_n_##__w(__wide_q __a, const int __n) { return vmovn_##__w(__a >> __n); } \
    static __inline__ __d vrshrn_n_##__w(__wide_q __a, const int __n) { return vmovn_##__w(__gpucc_round_##__w(__a, __n)); } \
    static __inline__ __d vqshrn_n_##__w(__wide_q __a, const int __n) { return vqmovn_##__w(__a >> __n); } \
    static __inline__ __d vqrshrn_n_##__w(__wide_q __a, const int __n) { return vqmovn_##__w(__gpucc_round_##__w(__a, __n)); }
__GPUCC_NEON_WIDE(s8, s16, int8x8_t, int8x16_t, int16x4_t, int16x8_t, int8_t, __a >> 7, INT8_MIN, INT8_MAX, uint16x8_t)
__GPUCC_NEON_WIDE(u8, u16, uint8x8_t, uint8x16_t, uint16x4_t, uint16x8_t, uint8_t, vdup_n_u8(0), 0, UINT8_MAX, uint16x8_t)
__GPUCC_NEON_WIDE(s16, s32, int16x4_t, int16x8_t, int32x2_t, int32x4_t, int16_t, __a >> 15, INT16_MIN, INT16_MAX, uint32x4_t)
__GPUCC_NEON_WIDE(u16, u32, uint16x4_t, uint16x8_t, uint32x2_t, uint32x4_t, uint16_t, vdup_n_u16(0), 0, UINT16_MAX, uint32x4_t)
__GPUCC_NEON_WIDE(s32, s64, int32x2_t, int32x4_t, int64x1_t, int64x2_t, int32_t, __a >> 31, INT32_MIN, INT32_MAX, uint64x2_t)
__GPUCC_NEON_WIDE(u32, u64, uint32x2_t, uint32x4_t, uint64x1_t, uint64x2_t, uint32_t, vdup_n_u32(0), 0, UINT32_MAX, uint64x2_t)
#undef __GPUCC_NEON_WIDE

#define __GPUCC_NEON_NARROW_UNSIGNED(__s, __u, __d, __q, __uq) \
    static __inline__ __d vqmovun_##__s(__q __a) { \
        return vqmovn_##__u((__uq)__gpucc_v128_max(__a, vdupq_n_##__s(0))); \
    } \
    static __inline__ __d vqshrun_n_##__s(__q __a, const int __n) { return vqmovun_##__s(__a >> __n); } \
    static __inline__ __d vqrshrun_n_##__s(__q __a, const int __n) { return vqmovun_##__s(__gpucc_round_##__s(__a, __n)); }
__GPUCC_NEON_NARROW_UNSIGNED(s16, u16, uint8x8_t, int16x8_t, uint16x8_t)
__GPUCC_NEON_NARROW_UNSIGNED(s32, u32, uint16x4_t, int32x4_t, uint32x4_t)
__GPUCC_NEON_NARROW_UNSIGNED(s64, u64, uint32x2_t, int64x2_t, uint64x2_t)
#undef __GPUCC_NEON_NARROW_UNSIGNED

/* Shift amounts in SSHL/USHL are the signed low byte of each count.
 * Handle overshifts explicitly rather than relying on C's undefined cases.
 * Use two right shifts so the full-width immediate is also well-defined. */
#define __GPUCC_NEON_D_SHIFT(__s, __v, __t, __sv, __m, __bits, __max, __min) \
    static __inline__ __v vshl_##__s(__v __a, __sv __b) { \
        __v __r; \
        for (int __i = 0; __i < 64 / __bits; ++__i) { \
            int __n = (int8_t)__b[__i]; \
            __t __x = __a[__i]; \
            if (__n >= __bits) __r[__i] = 0; \
            else if (__n >= 0) __r[__i] = (__t)((uint64_t)__x << __n); \
            else if (__n <= -__bits) __r[__i] = (__x >> (__bits - 1)) >> 1; \
            else __r[__i] = __x >> -__n; \
        } \
        return __r; \
    } \
    static __inline__ __v vshl_n_##__s(__v __a, const int __n) { return (__v)((__m)__a << __n); } \
    static __inline__ __v vshr_n_##__s(__v __a, const int __n) { return (__a >> (__n - 1)) >> 1; } \
    static __inline__ __v vsra_n_##__s(__v __c, __v __a, const int __n) { return __c + vshr_n_##__s(__a, __n); } \
    static __inline__ __v vrshr_n_##__s(__v __a, const int __n) { \
        __v __x = __a >> (__n - 1); \
        return (__x >> 1) + (__x & vdup_n_##__s(1)); \
    } \
    static __inline__ __v vqshl_n_##__s(__v __a, const int __n) { \
        __v __hi = vdup_n_##__s(__max); \
        __v __lo = vdup_n_##__s(__min); \
        __v __r = vshl_n_##__s(__a, __n); \
        __r = vbsl_##__s((__m)(__a > (__hi >> __n)), __hi, __r); \
        return vbsl_##__s((__m)(__a < (__lo >> __n)), __lo, __r); \
    }
#define __GPUCC_NEON_D_SHIFT_PAIR(__s, __u, __sv, __uv, __st, __ut, __bits, __max, __min, __umax) \
    __GPUCC_NEON_D_SHIFT(__s, __sv, __st, __sv, __uv, __bits, __max, __min) \
    __GPUCC_NEON_D_SHIFT(__u, __uv, __ut, __sv, __uv, __bits, __umax, 0) \
    static __inline__ __uv vqshlu_n_##__s(__sv __a, const int __n) { \
        return vqshl_n_##__u((__uv)__gpucc_v128_max(__a, vdup_n_##__s(0)), __n); \
    }
__GPUCC_NEON_D_SHIFT_PAIR(s8, u8, int8x8_t, uint8x8_t, int8_t, uint8_t, 8, INT8_MAX, INT8_MIN, UINT8_MAX)
__GPUCC_NEON_D_SHIFT_PAIR(s16, u16, int16x4_t, uint16x4_t, int16_t, uint16_t, 16, INT16_MAX, INT16_MIN, UINT16_MAX)
__GPUCC_NEON_D_SHIFT_PAIR(s32, u32, int32x2_t, uint32x2_t, int32_t, uint32_t, 32, INT32_MAX, INT32_MIN, UINT32_MAX)
__GPUCC_NEON_D_SHIFT_PAIR(s64, u64, int64x1_t, uint64x1_t, int64_t, uint64_t, 64, INT64_MAX, INT64_MIN, UINT64_MAX)
#undef __GPUCC_NEON_D_SHIFT_PAIR
#undef __GPUCC_NEON_D_SHIFT

#undef __GPUCC_NEON_D_TYPES
#undef __GPUCC_NEON_D_NUM
#undef __GPUCC_NEON_D_INT
#undef __GPUCC_NEON_D_SMALL_INT
#endif /* _GPUCC_ARM_NEON_H */
"#;

const XMMINTRIN_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <xmmintrin.h> (SSE) */
#ifndef _GPUCC_XMMINTRIN_H
#define _GPUCC_XMMINTRIN_H

#include <stddef.h>

typedef float __m128 __attribute__((__vector_size__(16)));
typedef int   __gpucc_xmm_v4si __attribute__((__vector_size__(16)));

#define _MM_SHUFFLE(z, y, x, w) ((((z) & 3) << 6) | (((y) & 3) << 4) | (((x) & 3) << 2) | ((w) & 3))

static __inline__ __m128 _mm_setzero_ps(void) { return __gpucc_v128_zero_f32(); }
static __inline__ __m128 _mm_set_ss(float __w) {
    __m128 __r = { __w, 0.0f, 0.0f, 0.0f };
    return __r;
}
static __inline__ __m128 _mm_set1_ps(float __w) { return __gpucc_v128_splat_f32(__w); }
static __inline__ __m128 _mm_set_ps1(float __w) { return __gpucc_v128_splat_f32(__w); }
static __inline__ __m128 _mm_set_ps(float __e3, float __e2, float __e1, float __e0) {
    __m128 __r = { __e0, __e1, __e2, __e3 };
    return __r;
}
static __inline__ __m128 _mm_setr_ps(float __e0, float __e1, float __e2, float __e3) {
    __m128 __r = { __e0, __e1, __e2, __e3 };
    return __r;
}

static __inline__ __m128 _mm_loadu_ps(const float *__p) { return __gpucc_v128_loadu_f32(__p); }
static __inline__ __m128 _mm_load_ps(const float *__p)  { return __gpucc_v128_loadu_f32(__p); }
static __inline__ void _mm_storeu_ps(float *__p, __m128 __v) { __gpucc_v128_storeu(__p, __v); }
static __inline__ void _mm_store_ps(float *__p, __m128 __v)  { __gpucc_v128_storeu(__p, __v); }

static __inline__ __m128 _mm_add_ps(__m128 __a, __m128 __b)  { return __a + __b; }
static __inline__ __m128 _mm_sub_ps(__m128 __a, __m128 __b)  { return __a - __b; }
static __inline__ __m128 _mm_mul_ps(__m128 __a, __m128 __b)  { return __a * __b; }
static __inline__ __m128 _mm_div_ps(__m128 __a, __m128 __b)  { return __a / __b; }
static __inline__ __m128 _mm_sqrt_ps(__m128 __a)             { return __gpucc_v128_sqrt(__a); }
static __inline__ __m128 _mm_min_ps(__m128 __a, __m128 __b)  { return __gpucc_v128_min(__a, __b); }
static __inline__ __m128 _mm_max_ps(__m128 __a, __m128 __b)  { return __gpucc_v128_max(__a, __b); }

static __inline__ __m128 _mm_and_ps(__m128 __a, __m128 __b)    { return (__m128)((__gpucc_xmm_v4si)__a & (__gpucc_xmm_v4si)__b); }
static __inline__ __m128 _mm_or_ps(__m128 __a, __m128 __b)     { return (__m128)((__gpucc_xmm_v4si)__a | (__gpucc_xmm_v4si)__b); }
static __inline__ __m128 _mm_xor_ps(__m128 __a, __m128 __b)    { return (__m128)((__gpucc_xmm_v4si)__a ^ (__gpucc_xmm_v4si)__b); }
static __inline__ __m128 _mm_andnot_ps(__m128 __a, __m128 __b) { return __gpucc_v128_andnot(__b, __a); }

static __inline__ __m128 _mm_cmpeq_ps(__m128 __a, __m128 __b)  { return (__m128)(__a == __b); }
static __inline__ __m128 _mm_cmpneq_ps(__m128 __a, __m128 __b) { return (__m128)(__a != __b); }
static __inline__ __m128 _mm_cmplt_ps(__m128 __a, __m128 __b)  { return (__m128)(__a < __b); }
static __inline__ __m128 _mm_cmple_ps(__m128 __a, __m128 __b)  { return (__m128)(__a <= __b); }
static __inline__ __m128 _mm_cmpgt_ps(__m128 __a, __m128 __b)  { return (__m128)(__a > __b); }
static __inline__ __m128 _mm_cmpge_ps(__m128 __a, __m128 __b)  { return (__m128)(__a >= __b); }

#define _mm_shuffle_ps(__a, __b, __imm) __gpucc_v128_shuffle_ps((__m128)(__a), (__m128)(__b), (__imm))

static __inline__ float _mm_cvtss_f32(__m128 __a) { return __gpucc_v128_get_lane(__a, 0); }
static __inline__ int _mm_movemask_ps(__m128 __a) { return __gpucc_v128_movemask_ps(__a); }

#endif /* _GPUCC_XMMINTRIN_H */
"#;

const EMMINTRIN_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <emmintrin.h> (SSE2) */
#ifndef _GPUCC_EMMINTRIN_H
#define _GPUCC_EMMINTRIN_H

#include <xmmintrin.h>

typedef double             __m128d       __attribute__((__vector_size__(16)));
typedef long long          __m128i       __attribute__((__vector_size__(16)));
typedef signed char        __gpucc_v16qi __attribute__((__vector_size__(16)));
typedef unsigned char      __gpucc_v16qu __attribute__((__vector_size__(16)));
typedef short              __gpucc_v8hi  __attribute__((__vector_size__(16)));
typedef unsigned short     __gpucc_v8hu  __attribute__((__vector_size__(16)));
typedef int                __gpucc_v4si  __attribute__((__vector_size__(16)));
typedef unsigned int       __gpucc_v4su  __attribute__((__vector_size__(16)));
typedef long long          __gpucc_v2di  __attribute__((__vector_size__(16)));
typedef unsigned long long __gpucc_v2du  __attribute__((__vector_size__(16)));

/* --- Double-Precision (`pd`) --- */
static __inline__ __m128d _mm_setzero_pd(void) { return __gpucc_v128_zero_f64(); }
static __inline__ __m128d _mm_set_sd(double __w) {
    __m128d __r = { __w, 0.0 };
    return __r;
}
static __inline__ __m128d _mm_set1_pd(double __w) { return __gpucc_v128_splat_f64(__w); }
static __inline__ __m128d _mm_set_pd1(double __w) { return __gpucc_v128_splat_f64(__w); }
static __inline__ __m128d _mm_set_pd(double __e1, double __e0) {
    __m128d __r = { __e0, __e1 };
    return __r;
}
static __inline__ __m128d _mm_setr_pd(double __e0, double __e1) {
    __m128d __r = { __e0, __e1 };
    return __r;
}
static __inline__ __m128d _mm_loadu_pd(const double *__p) { return __gpucc_v128_loadu_f64(__p); }
static __inline__ __m128d _mm_load_pd(const double *__p)  { return __gpucc_v128_loadu_f64(__p); }
static __inline__ void _mm_storeu_pd(double *__p, __m128d __v) { __gpucc_v128_storeu(__p, __v); }
static __inline__ void _mm_store_pd(double *__p, __m128d __v)  { __gpucc_v128_storeu(__p, __v); }

static __inline__ __m128d _mm_add_pd(__m128d __a, __m128d __b)  { return __a + __b; }
static __inline__ __m128d _mm_sub_pd(__m128d __a, __m128d __b)  { return __a - __b; }
static __inline__ __m128d _mm_mul_pd(__m128d __a, __m128d __b)  { return __a * __b; }
static __inline__ __m128d _mm_div_pd(__m128d __a, __m128d __b)  { return __a / __b; }
static __inline__ __m128d _mm_sqrt_pd(__m128d __a)             { return __gpucc_v128_sqrt(__a); }
static __inline__ __m128d _mm_min_pd(__m128d __a, __m128d __b)  { return __gpucc_v128_min(__a, __b); }
static __inline__ __m128d _mm_max_pd(__m128d __a, __m128d __b)  { return __gpucc_v128_max(__a, __b); }

static __inline__ __m128d _mm_and_pd(__m128d __a, __m128d __b)    { return (__m128d)((__m128i)__a & (__m128i)__b); }
static __inline__ __m128d _mm_or_pd(__m128d __a, __m128d __b)     { return (__m128d)((__m128i)__a | (__m128i)__b); }
static __inline__ __m128d _mm_xor_pd(__m128d __a, __m128d __b)    { return (__m128d)((__m128i)__a ^ (__m128i)__b); }
static __inline__ __m128d _mm_andnot_pd(__m128d __a, __m128d __b) { return __gpucc_v128_andnot(__b, __a); }

static __inline__ __m128d _mm_cmpeq_pd(__m128d __a, __m128d __b) { return (__m128d)(__a == __b); }
static __inline__ __m128d _mm_cmplt_pd(__m128d __a, __m128d __b) { return (__m128d)(__a < __b); }
static __inline__ __m128d _mm_cmple_pd(__m128d __a, __m128d __b) { return (__m128d)(__a <= __b); }
static __inline__ __m128d _mm_cmpgt_pd(__m128d __a, __m128d __b) { return (__m128d)(__a > __b); }
static __inline__ __m128d _mm_cmpge_pd(__m128d __a, __m128d __b) { return (__m128d)(__a >= __b); }
static __inline__ double _mm_cvtsd_f64(__m128d __a) { return __gpucc_v128_get_lane(__a, 0); }

/* --- 128-bit Packed Integer (`si128` / `epi*` / `epu*`) --- */
static __inline__ __m128i _mm_setzero_si128(void) { return __gpucc_v128_zero_i64(); }
static __inline__ __m128i _mm_set1_epi8(char __b)      { return (__m128i)__gpucc_v128_splat_i8((signed char)__b); }
static __inline__ __m128i _mm_set1_epi16(short __w)    { return (__m128i)__gpucc_v128_splat_i16(__w); }
static __inline__ __m128i _mm_set1_epi32(int __i)      { return (__m128i)__gpucc_v128_splat_i32(__i); }
static __inline__ __m128i _mm_set1_epi64x(long long __q) { return (__m128i)__gpucc_v128_splat_i64((long)__q); }

static __inline__ __m128i _mm_set_epi32(int __e3, int __e2, int __e1, int __e0) {
    __gpucc_v4si __r = { __e0, __e1, __e2, __e3 };
    return (__m128i)__r;
}
static __inline__ __m128i _mm_setr_epi32(int __e0, int __e1, int __e2, int __e3) {
    __gpucc_v4si __r = { __e0, __e1, __e2, __e3 };
    return (__m128i)__r;
}
static __inline__ __m128i _mm_set_epi16(short __e7, short __e6, short __e5, short __e4,
                                        short __e3, short __e2, short __e1, short __e0) {
    __gpucc_v8hi __r = { __e0, __e1, __e2, __e3, __e4, __e5, __e6, __e7 };
    return (__m128i)__r;
}
static __inline__ __m128i _mm_setr_epi16(short __e0, short __e1, short __e2, short __e3,
                                         short __e4, short __e5, short __e6, short __e7) {
    __gpucc_v8hi __r = { __e0, __e1, __e2, __e3, __e4, __e5, __e6, __e7 };
    return (__m128i)__r;
}
static __inline__ __m128i _mm_set_epi8(char __e15, char __e14, char __e13, char __e12,
                                       char __e11, char __e10, char __e9,  char __e8,
                                       char __e7,  char __e6,  char __e5,  char __e4,
                                       char __e3,  char __e2,  char __e1,  char __e0) {
    __gpucc_v16qi __r = {
        (signed char)__e0,  (signed char)__e1,  (signed char)__e2,  (signed char)__e3,
        (signed char)__e4,  (signed char)__e5,  (signed char)__e6,  (signed char)__e7,
        (signed char)__e8,  (signed char)__e9,  (signed char)__e10, (signed char)__e11,
        (signed char)__e12, (signed char)__e13, (signed char)__e14, (signed char)__e15
    };
    return (__m128i)__r;
}
static __inline__ __m128i _mm_setr_epi8(char __e0,  char __e1,  char __e2,  char __e3,
                                        char __e4,  char __e5,  char __e6,  char __e7,
                                        char __e8,  char __e9,  char __e10, char __e11,
                                        char __e12, char __e13, char __e14, char __e15) {
    __gpucc_v16qi __r = {
        (signed char)__e0,  (signed char)__e1,  (signed char)__e2,  (signed char)__e3,
        (signed char)__e4,  (signed char)__e5,  (signed char)__e6,  (signed char)__e7,
        (signed char)__e8,  (signed char)__e9,  (signed char)__e10, (signed char)__e11,
        (signed char)__e12, (signed char)__e13, (signed char)__e14, (signed char)__e15
    };
    return (__m128i)__r;
}
static __inline__ __m128i _mm_set_epi64x(long long __e1, long long __e0) {
    __m128i __r = { __e0, __e1 };
    return __r;
}

static __inline__ __m128i _mm_loadu_si128(const __m128i *__p) { return (__m128i)__gpucc_v128_loadu_i64(__p); }
static __inline__ __m128i _mm_load_si128(const __m128i *__p)  { return (__m128i)__gpucc_v128_loadu_i64(__p); }
static __inline__ void _mm_storeu_si128(__m128i *__p, __m128i __v) { __gpucc_v128_storeu(__p, __v); }
static __inline__ void _mm_store_si128(__m128i *__p, __m128i __v)  { __gpucc_v128_storeu(__p, __v); }

static __inline__ __m128i _mm_add_epi8(__m128i __a, __m128i __b)  { return (__m128i)((__gpucc_v16qi)__a + (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_add_epi16(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v8hi)__a + (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_add_epi32(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v4si)__a + (__gpucc_v4si)__b); }
static __inline__ __m128i _mm_add_epi64(__m128i __a, __m128i __b) { return __a + __b; }

static __inline__ __m128i _mm_sub_epi8(__m128i __a, __m128i __b)  { return (__m128i)((__gpucc_v16qi)__a - (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_sub_epi16(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v8hi)__a - (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_sub_epi32(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v4si)__a - (__gpucc_v4si)__b); }
static __inline__ __m128i _mm_sub_epi64(__m128i __a, __m128i __b) { return __a - __b; }

static __inline__ __m128i _mm_adds_epi8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_qadd((__gpucc_v16qi)__a, (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_adds_epu8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_qadd((__gpucc_v16qu)__a, (__gpucc_v16qu)__b); }
static __inline__ __m128i _mm_adds_epi16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_qadd((__gpucc_v8hi)__a, (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_adds_epu16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_qadd((__gpucc_v8hu)__a, (__gpucc_v8hu)__b); }

static __inline__ __m128i _mm_subs_epi8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_qsub((__gpucc_v16qi)__a, (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_subs_epu8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_qsub((__gpucc_v16qu)__a, (__gpucc_v16qu)__b); }
static __inline__ __m128i _mm_subs_epi16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_qsub((__gpucc_v8hi)__a, (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_subs_epu16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_qsub((__gpucc_v8hu)__a, (__gpucc_v8hu)__b); }

static __inline__ __m128i _mm_mullo_epi16(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v8hi)__a * (__gpucc_v8hi)__b); }

static __inline__ __m128i _mm_and_si128(__m128i __a, __m128i __b)    { return __a & __b; }
static __inline__ __m128i _mm_or_si128(__m128i __a, __m128i __b)     { return __a | __b; }
static __inline__ __m128i _mm_xor_si128(__m128i __a, __m128i __b)    { return __a ^ __b; }
static __inline__ __m128i _mm_andnot_si128(__m128i __a, __m128i __b) { return __gpucc_v128_andnot(__b, __a); }

static __inline__ __m128i _mm_cmpeq_epi8(__m128i __a, __m128i __b)  { return (__m128i)((__gpucc_v16qi)__a == (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_cmpeq_epi16(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v8hi)__a == (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_cmpeq_epi32(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v4si)__a == (__gpucc_v4si)__b); }

static __inline__ __m128i _mm_cmpgt_epi8(__m128i __a, __m128i __b)  { return (__m128i)((__gpucc_v16qi)__a > (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_cmpgt_epi16(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v8hi)__a > (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_cmpgt_epi32(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v4si)__a > (__gpucc_v4si)__b); }

static __inline__ __m128i _mm_cmplt_epi8(__m128i __a, __m128i __b)  { return (__m128i)((__gpucc_v16qi)__a < (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_cmplt_epi16(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v8hi)__a < (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_cmplt_epi32(__m128i __a, __m128i __b) { return (__m128i)((__gpucc_v4si)__a < (__gpucc_v4si)__b); }

static __inline__ __m128i _mm_min_epu8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_min((__gpucc_v16qu)__a, (__gpucc_v16qu)__b); }
static __inline__ __m128i _mm_max_epu8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_max((__gpucc_v16qu)__a, (__gpucc_v16qu)__b); }
static __inline__ __m128i _mm_min_epi16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_min((__gpucc_v8hi)__a, (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_max_epi16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_max((__gpucc_v8hi)__a, (__gpucc_v8hi)__b); }

static __inline__ __m128i _mm_slli_epi16(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shl_scalar((__gpucc_v8hu)__a, __n); }
static __inline__ __m128i _mm_slli_epi32(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shl_scalar((__gpucc_v4su)__a, __n); }
static __inline__ __m128i _mm_slli_epi64(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shl_scalar((__gpucc_v2du)__a, __n); }

static __inline__ __m128i _mm_srli_epi16(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shr_scalar((__gpucc_v8hu)__a, __n); }
static __inline__ __m128i _mm_srli_epi32(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shr_scalar((__gpucc_v4su)__a, __n); }
static __inline__ __m128i _mm_srli_epi64(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shr_scalar((__gpucc_v2du)__a, __n); }

static __inline__ __m128i _mm_srai_epi16(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shr_scalar((__gpucc_v8hi)__a, __n); }
static __inline__ __m128i _mm_srai_epi32(__m128i __a, int __n) { return (__m128i)__gpucc_v128_shr_scalar((__gpucc_v4si)__a, __n); }

#define _mm_shuffle_epi32(__a, __imm) ((__m128i)__gpucc_v128_shuffle_epi32((__gpucc_v4si)(__a), (__imm)))
#define _mm_extract_epi16(__a, __imm) ((int)(unsigned short)__gpucc_v128_get_lane((__gpucc_v8hu)(__a), (__imm)))
#define _mm_insert_epi16(__a, __v, __imm) ((__m128i)__gpucc_v128_set_lane((__gpucc_v8hi)(__a), (short)(__v), (__imm)))

static __inline__ int _mm_cvtsi128_si32(__m128i __a) { return __gpucc_v128_get_lane((__gpucc_v4si)__a, 0); }
static __inline__ __m128i _mm_cvtsi32_si128(int __a) {
    __gpucc_v4si __z = { __a, 0, 0, 0 };
    return (__m128i)__z;
}
static __inline__ int _mm_movemask_epi8(__m128i __a) { return __gpucc_v128_movemask_epi8((__gpucc_v16qi)__a); }

static __inline__ __m128  _mm_cvtepi32_ps(__m128i __a) { return __gpucc_v128_cvt_s32_f32((__gpucc_v4si)__a); }
static __inline__ __m128i _mm_cvttps_epi32(__m128 __a) { return (__m128i)__gpucc_v128_cvt_f32_s32(__a); }

static __inline__ __m128i _mm_castps_si128(__m128 __a)  { return (__m128i)__a; }
static __inline__ __m128  _mm_castsi128_ps(__m128i __a) { return (__m128)__a; }
static __inline__ __m128  _mm_castpd_ps(__m128d __a)    { return (__m128)__a; }
static __inline__ __m128d _mm_castps_pd(__m128 __a)     { return (__m128d)__a; }
static __inline__ __m128i _mm_castpd_si128(__m128d __a) { return (__m128i)__a; }
static __inline__ __m128d _mm_castsi128_pd(__m128i __a) { return (__m128d)__a; }

#endif /* _GPUCC_EMMINTRIN_H */
"#;

const SMMINTRIN_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <smmintrin.h> (SSE4.1) */
#ifndef _GPUCC_SMMINTRIN_H
#define _GPUCC_SMMINTRIN_H

#include <emmintrin.h>

static __inline__ __m128 _mm_blendv_ps(__m128 __a, __m128 __b, __m128 __mask) {
    return __gpucc_v128_blendv_ps(__a, __b, __mask);
}
static __inline__ __m128d _mm_blendv_pd(__m128d __a, __m128d __b, __m128d __mask) {
    return __gpucc_v128_blendv_pd(__a, __b, __mask);
}
static __inline__ __m128i _mm_blendv_epi8(__m128i __a, __m128i __b, __m128i __mask) {
    return (__m128i)__gpucc_v128_blendv_epi8((__gpucc_v16qi)__a, (__gpucc_v16qi)__b, (__gpucc_v16qi)__mask);
}

static __inline__ __m128i _mm_mullo_epi32(__m128i __a, __m128i __b) {
    return (__m128i)((__gpucc_v4si)__a * (__gpucc_v4si)__b);
}

static __inline__ __m128i _mm_min_epi8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_min((__gpucc_v16qi)__a, (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_max_epi8(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_max((__gpucc_v16qi)__a, (__gpucc_v16qi)__b); }
static __inline__ __m128i _mm_min_epu16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_min((__gpucc_v8hu)__a, (__gpucc_v8hu)__b); }
static __inline__ __m128i _mm_max_epu16(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_max((__gpucc_v8hu)__a, (__gpucc_v8hu)__b); }
static __inline__ __m128i _mm_min_epi32(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_min((__gpucc_v4si)__a, (__gpucc_v4si)__b); }
static __inline__ __m128i _mm_max_epi32(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_max((__gpucc_v4si)__a, (__gpucc_v4si)__b); }
static __inline__ __m128i _mm_min_epu32(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_min((__gpucc_v4su)__a, (__gpucc_v4su)__b); }
static __inline__ __m128i _mm_max_epu32(__m128i __a, __m128i __b) { return (__m128i)__gpucc_v128_max((__gpucc_v4su)__a, (__gpucc_v4su)__b); }

static __inline__ __m128i _mm_cmpeq_epi64(__m128i __a, __m128i __b) { return __a == __b; }

#define _mm_extract_epi8(__a, __imm)  ((int)(unsigned char)__gpucc_v128_get_lane((__gpucc_v16qu)(__a), (__imm)))
#define _mm_extract_epi32(__a, __imm) __gpucc_v128_get_lane((__gpucc_v4si)(__a), (__imm))
#define _mm_extract_epi64(__a, __imm) __gpucc_v128_get_lane((__m128i)(__a), (__imm))

#define _mm_insert_epi8(__a, __v, __imm)  ((__m128i)__gpucc_v128_set_lane((__gpucc_v16qi)(__a), (signed char)(__v), (__imm)))
#define _mm_insert_epi32(__a, __v, __imm) ((__m128i)__gpucc_v128_set_lane((__gpucc_v4si)(__a), (int)(__v), (__imm)))
#define _mm_insert_epi64(__a, __v, __imm) ((__m128i)__gpucc_v128_set_lane((__m128i)(__a), (long long)(__v), (__imm)))

/* SSE3 / SSSE3 horizontal pairwise add & byte align included in `<smmintrin.h>` chain */
static __inline__ __m128  _mm_hadd_ps(__m128 __a, __m128 __b)       { return __gpucc_v128_padd(__a, __b); }
static __inline__ __m128d _mm_hadd_pd(__m128d __a, __m128d __b)     { return __gpucc_v128_padd(__a, __b); }
static __inline__ __m128i _mm_hadd_epi32(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_padd((__gpucc_v4si)__a, (__gpucc_v4si)__b); }
static __inline__ __m128i _mm_hadd_epi16(__m128i __a, __m128i __b)  { return (__m128i)__gpucc_v128_padd((__gpucc_v8hi)__a, (__gpucc_v8hi)__b); }
static __inline__ __m128i _mm_abs_epi8(__m128i __a)                 { return (__m128i)__gpucc_v128_abs((__gpucc_v16qi)__a); }
static __inline__ __m128i _mm_abs_epi16(__m128i __a)                { return (__m128i)__gpucc_v128_abs((__gpucc_v8hi)__a); }
static __inline__ __m128i _mm_abs_epi32(__m128i __a)                { return (__m128i)__gpucc_v128_abs((__gpucc_v4si)__a); }
#define _mm_alignr_epi8(__a, __b, __imm) ((__m128i)__gpucc_v128_ext_bytes((__gpucc_v16qu)(__b), (__gpucc_v16qu)(__a), (__imm)))

#endif /* _GPUCC_SMMINTRIN_H */
"#;

const IMMINTRIN_H: &str = r#"/* SPDX-License-Identifier: MIT OR Apache-2.0 — gpucc clean-room <immintrin.h> */
#ifndef _GPUCC_IMMINTRIN_H
#define _GPUCC_IMMINTRIN_H

#include <smmintrin.h>

static __inline__ __m128 _mm_fmadd_ps(__m128 __a, __m128 __b, __m128 __c) {
    return __gpucc_v128_fma(__c, __a, __b);
}
static __inline__ __m128d _mm_fmadd_pd(__m128d __a, __m128d __b, __m128d __c) {
    return __gpucc_v128_fma(__c, __a, __b);
}
static __inline__ __m128 _mm_fmsub_ps(__m128 __a, __m128 __b, __m128 __c) {
    return __gpucc_v128_fma(-__c, __a, __b);
}
static __inline__ __m128d _mm_fmsub_pd(__m128d __a, __m128d __b, __m128d __c) {
    return __gpucc_v128_fma(-__c, __a, __b);
}
static __inline__ __m128 _mm_fnmadd_ps(__m128 __a, __m128 __b, __m128 __c) {
    return __gpucc_v128_fms(__c, __a, __b);
}
static __inline__ __m128d _mm_fnmadd_pd(__m128d __a, __m128d __b, __m128d __c) {
    return __gpucc_v128_fms(__c, __a, __b);
}
static __inline__ __m128 _mm_fnmsub_ps(__m128 __a, __m128 __b, __m128 __c) {
    return __gpucc_v128_fms(-__c, __a, __b);
}
static __inline__ __m128d _mm_fnmsub_pd(__m128d __a, __m128d __b, __m128d __c) {
    return __gpucc_v128_fms(-__c, __a, __b);
}

#endif /* _GPUCC_IMMINTRIN_H */
"#;
