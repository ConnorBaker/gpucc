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
pub struct MinAnsvKey(pub Option<AnsvKey>);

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
