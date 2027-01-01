//! Portable data-parallel algebraic engine (`Monoid` + `ComputeBackend`), re-exported from the
//! shared zero-dependency [`gpucc_algebra`] leaf crate.

pub use gpucc_algebra::{
    ComputeBackend, CondDirectiveOp, CondLevelState, CondMaskMonoid, CopyMonoid, DEFAULT_MIN_GRAIN,
    FlaggedMonoid, LexEndo16, LivenessGenKill, Monoid, Opposite, ParallelCpuBackend,
    PolyHashEndo64, RuntimeBackend, SequentialBackend, blelloch_tree_exclusive_scan,
    cpu_exclusive_scan, cpu_inclusive_scan,
};
