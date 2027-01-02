/* SPDX-License-Identifier: MIT OR Apache-2.0
 * Freestanding compiler resource: C99 complex types and projection builtins. */
#ifndef GPUCC_COMPLEX_H
#define GPUCC_COMPLEX_H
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
