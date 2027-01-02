//! Priority keys for all nearest smaller values (ANSV) expression trees.

use crate::Monoid;

/// Lexicographic total-order priority key for Min-Cartesian Tree construction.
/// Smaller key = looser binding = closer to the root of the expression AST.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AnsvKey {
    pub depth: u32,
    pub prec: u8,
    pub tie: u32,
    pub index: u32,
}

/// Minimum key in an ANSV tournament subtree. `None` is the identity (no candidate),
/// so every actual key, even the largest representable one, wins against it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MinAnsvKey<T = Option<AnsvKey>>(pub T);

/// Padding- and niche-free specialization for `PhysicalStorageBuffer64`. Unlike
/// `Option<AnsvKey>`, *every* bit pattern is valid. Widening `prec` leaves room
/// for a distinct identity even when all fields of an actual key are maximal.
/// The default specialization preserves the host-facing `.0: Option<_>` API.
pub type GpuMinAnsvKey = MinAnsvKey<[u32; 4]>;

impl From<MinAnsvKey> for GpuMinAnsvKey {
    fn from(key: MinAnsvKey) -> Self {
        match key.0 {
            Some(k) => Self([k.depth, k.prec as u32, k.tie, k.index]),
            None => Self([u32::MAX; 4]),
        }
    }
}

impl From<GpuMinAnsvKey> for MinAnsvKey {
    fn from(MinAnsvKey([depth, prec, tie, index]): GpuMinAnsvKey) -> Self {
        Self(u8::try_from(prec).ok().map(|prec| AnsvKey {
            depth,
            prec,
            tie,
            index,
        }))
    }
}

impl Monoid for GpuMinAnsvKey {
    fn identity() -> Self {
        Self([u32::MAX; 4])
    }
    fn combine(&self, rhs: &Self) -> Self {
        Self(self.0.min(rhs.0))
    }
}

const _: () = assert!(size_of::<GpuMinAnsvKey>() == 16);

impl Monoid for MinAnsvKey {
    #[inline]
    fn identity() -> Self {
        Self(None)
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        match (self.0, other.0) {
            (None, x) | (x, None) => Self(x),
            (Some(a), Some(b)) => Self(Some(a.min(b))),
        }
    }
}
