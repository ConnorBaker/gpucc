//! `AffineAlign` & `EulerMonoid`: Closed-form 3-tuple power-of-two affine struct/section layout
//! monoid (`#[repr(C, align(16))]`, 16 bytes) and Euler-tour tree depth/subtree monoid
//! (`#[repr(C, align(8))]`, 8 bytes) (RFC-0001 §3.4).

use crate::{CopyMonoid, Monoid};

/// Round `x` up to the next multiple of power-of-two `align` (overflow-checked in all build profiles).
#[inline]
pub const fn align_up(x: u32, align: u32) -> u32 {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    match x.checked_add(mask) {
        Some(sum) => sum & !mask,
        None => panic!("align_up u32 arithmetic overflow"),
    }
}

/// Wrapping 64-bit power-of-two alignment matching SPIR-V `OpIAdd` / `OpISub` / `OpBitwiseAnd`
/// bit-for-bit across all 64-bit values (including out-of-domain CPU fallbacks).
#[inline(always)]
pub const fn align_up_u64(x: u64, a: u64) -> u64 {
    let mask = a.wrapping_sub(1);
    x.wrapping_add(mask) & !mask
}

/// 16-byte aligned 3-tuple closed-form power-of-two affine alignment monoid:
/// `f(x) = align_up(x + pre_pad, align) + post_size`, with `align = 2^k` and `0 <= pre_pad < align`.
///
/// Exact SPIR-V 1.6 `PhysicalStorageBuffer64` ABI layout (`AffineAlignMem`):
/// - byte offset 0: `pre_pad: u32`
/// - byte offset 4: `align: u32`
/// - byte offset 8: `post_size: u64`
#[repr(C, align(16))]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AffineAlign {
    pub pre_pad: u32,
    pub align: u32,
    pub post_size: u64,
}

const _: () = assert!(core::mem::size_of::<AffineAlign>() == 16);
const _: () = assert!(core::mem::align_of::<AffineAlign>() == 16);
const _: () = assert!(core::mem::offset_of!(AffineAlign, pre_pad) == 0);
const _: () = assert!(core::mem::offset_of!(AffineAlign, align) == 4);
const _: () = assert!(core::mem::offset_of!(AffineAlign, post_size) == 8);

pub type AffineLayoutMonoid = AffineAlign;

impl AffineAlign {
    pub const IDENTITY: Self = Self {
        pre_pad: 0,
        align: 1,
        post_size: 0,
    };

    /// Alignment of [`AffineAlign::group_boundary_rebase`]: the largest power of two an
    /// `AffineAlign` can carry (`2^31`), so every element's alignment divides it.
    pub const GROUP_BOUNDARY_ALIGN: u32 = 1 << 31;

    #[inline(always)]
    pub const fn new(pre_pad: u32, align: u32, post_size: u64) -> Self {
        assert!(
            align.is_power_of_two(),
            "AffineAlign requires power-of-two alignment"
        );
        assert!(
            pre_pad < align,
            "AffineAlign: pre_pad must satisfy 0 <= pre_pad < align"
        );
        Self {
            pre_pad,
            align,
            post_size,
        }
    }

    #[inline(always)]
    pub const fn try_new(pre_pad: u32, align: u32, post_size: u64) -> Option<Self> {
        if align.is_power_of_two() && pre_pad < align {
            Some(Self {
                pre_pad,
                align,
                post_size,
            })
        } else {
            None
        }
    }

    /// True iff `align` is a power of two and `0 <= pre_pad < align`.
    #[inline(always)]
    pub const fn is_valid(self) -> bool {
        self.align.is_power_of_two() && self.pre_pad < self.align
    }

    /// Construct the transfer function `x -> align_up(x, align) + size` for a 32-bit C/C++ struct field.
    #[inline(always)]
    pub const fn field(align: u32, size: u32) -> Self {
        Self::new(0, align, size as u64)
    }

    /// Construct the transfer function `x -> align_up(x, align) + size` for a 64-bit ELF section/field.
    #[inline(always)]
    pub const fn field_u64(align: u32, size: u64) -> Self {
        Self::new(0, align, size)
    }

    /// Group boundary element `(pre_pad 0, align 2^31, size 0)`: rounds the running offset up to a
    /// multiple of `2^31`. The group that follows then lays out exactly as it would from offset 0,
    /// shifted by that multiple (mod `2^64`).
    #[inline(always)]
    pub const fn group_boundary_rebase() -> Self {
        Self::new(0, Self::GROUP_BOUNDARY_ALIGN, 0)
    }

    #[inline(always)]
    pub const fn pre_pad(self) -> u32 {
        self.pre_pad
    }

    #[inline(always)]
    pub const fn align(self) -> u32 {
        self.align
    }

    #[inline(always)]
    pub const fn post_size(self) -> u64 {
        self.post_size
    }

    /// Evaluate `F(x) = align_up(x + pre_pad, align) + post_size` in overflow-checked 32-bit struct-layout arithmetic.
    #[inline(always)]
    pub const fn apply(self, x: u32) -> u32 {
        let Some(shifted) = x.checked_add(self.pre_pad) else {
            panic!("AffineAlign::apply pre_pad u32 arithmetic overflow");
        };
        let aligned = align_up(shifted, self.align);
        if self.post_size > (u32::MAX as u64) {
            panic!("AffineAlign::apply post_size u32 arithmetic overflow");
        }
        match aligned.checked_add(self.post_size as u32) {
            Some(sum) => sum,
            None => panic!("AffineAlign::apply post_size u32 arithmetic overflow"),
        }
    }

    /// Evaluate `F(x) = align_up_u64(x + pre_pad, align) + post_size` mod `2^64` (SPIR-V bit-exact).
    #[inline(always)]
    pub const fn apply_u64(self, x: u64) -> u64 {
        align_up_u64(x.wrapping_add(self.pre_pad as u64), self.align as u64)
            .wrapping_add(self.post_size)
    }

    #[inline(always)]
    pub const fn offset_after_prefix(prefix_before: Self, field_align: u32) -> u64 {
        assert!(
            field_align.is_power_of_two(),
            "field_align must be a power of two"
        );
        align_up_u64(prefix_before.apply_u64(0), field_align as u64)
    }

    /// Diagram-order composition `self ⊗ rhs` (`(rhs o self)(x) = rhs.apply_u64(self.apply_u64(x))`).
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        let a1 = self.align as u64;
        let a2 = rhs.align as u64;
        let m = self.post_size.wrapping_add(rhs.pre_pad as u64);
        if a1 >= a2 {
            Self {
                pre_pad: self.pre_pad,
                align: self.align,
                post_size: align_up_u64(m, a2).wrapping_add(rhs.post_size),
            }
        } else {
            let big_p = (self.pre_pad as u64).wrapping_add(align_up_u64(m, a1));
            let a2_m1 = a2.wrapping_sub(1);
            Self {
                pre_pad: (big_p & a2_m1) as u32,
                align: rhs.align,
                post_size: (big_p & !a2_m1).wrapping_add(rhs.post_size),
            }
        }
    }
}

impl Monoid for AffineAlign {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }

    #[inline(always)]
    fn as_affine_align_slice(items: &[Self]) -> Option<&[AffineAlign]> {
        Some(items)
    }
}

impl CopyMonoid for AffineAlign {
    const IDENTITY: Self = Self::IDENTITY;
}

/// 8-byte `#[repr(C, align(8))]` monoid scanned over the `2*N` Euler-tour edge array
/// (`Enter` = `(+1, 1)`, `Exit` = `(-1, 0)`).
#[repr(C, align(8))]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct EulerMonoid {
    pub delta_depth: i32,
    pub enter_count: u32,
}

const _: () = assert!(core::mem::size_of::<EulerMonoid>() == 8);
const _: () = assert!(core::mem::align_of::<EulerMonoid>() == 8);
const _: () = assert!(core::mem::offset_of!(EulerMonoid, delta_depth) == 0);
const _: () = assert!(core::mem::offset_of!(EulerMonoid, enter_count) == 4);

impl EulerMonoid {
    pub const IDENTITY: Self = Self {
        delta_depth: 0,
        enter_count: 0,
    };

    #[inline(always)]
    pub const fn new(delta_depth: i32, enter_count: u32) -> Self {
        Self {
            delta_depth,
            enter_count,
        }
    }

    #[inline(always)]
    pub const fn enter() -> Self {
        Self {
            delta_depth: 1,
            enter_count: 1,
        }
    }

    #[inline(always)]
    pub const fn exit() -> Self {
        Self {
            delta_depth: -1,
            enter_count: 0,
        }
    }

    /// Wrapping 32-bit group addition over $\mathbb{Z}_{2^{32}} \times \mathbb{Z}_{2^{32}}$,
    /// total and strictly associative across all `(i32, u32)` pairs in every build profile.
    #[inline(always)]
    pub const fn combine_const(self, rhs: Self) -> Self {
        Self {
            delta_depth: self.delta_depth.wrapping_add(rhs.delta_depth),
            enter_count: self.enter_count.wrapping_add(rhs.enter_count),
        }
    }
}

impl Monoid for EulerMonoid {
    #[inline(always)]
    fn identity() -> Self {
        Self::IDENTITY
    }

    #[inline(always)]
    fn combine(&self, other: &Self) -> Self {
        self.combine_const(*other)
    }

    #[inline(always)]
    fn as_euler_monoid_slice(items: &[Self]) -> Option<&[EulerMonoid]> {
        Some(items)
    }
}

impl CopyMonoid for EulerMonoid {
    const IDENTITY: Self = Self::IDENTITY;
}
