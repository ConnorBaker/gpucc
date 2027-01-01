//! Portable data-parallel algebraic engine (`Monoid` + `ComputeBackend`).
//!
//! Provides work-efficient sequential and multi-threaded Blelloch/two-phase
//! parallel prefix scans (`exclusive_scan`, `inclusive_scan`,
//! `segmented_inclusive_scan`), reductions, `parallel_map`, and coarse-grained
//! multi-TU / multi-function `parallel_compile_items` with grain-size control.

use std::thread;

/// Default minimum elements per worker thread (`4096`) before spawning OS threads
/// inside fine-grained array scans, avoiding `clone()` syscall overhead on L1-resident slices.
pub const DEFAULT_MIN_GRAIN: usize = 4096;

/// An associative algebraic structure `(M, combine, identity)` where:
/// - `identity().combine(&x) == x`
/// - `x.combine(&identity()) == x`
/// - `a.combine(&b).combine(&c) == a.combine(&b.combine(&c))`
pub trait Monoid: Clone + core::fmt::Debug + PartialEq + Eq + Send + Sync + 'static {
    fn identity() -> Self;
    fn combine(&self, other: &Self) -> Self;
}

/// Opposite (dual) monoid `M^op`: reverses multiplication order (`a *^op b = b * a`).
/// Used to turn backward dataflow suffix scans into standard forward prefix scans.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Opposite<M>(pub M);

impl<M: Monoid> Monoid for Opposite<M> {
    #[inline]
    fn identity() -> Self {
        Self(M::identity())
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self(other.0.combine(&self.0))
    }
}

/// Blelloch (1990) flagged monoid for segmented prefix scans.
/// When `flag == true`, a new segment begins at this element.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FlaggedMonoid<M> {
    pub flag: bool,
    pub val: M,
}

impl<M: Monoid> Monoid for FlaggedMonoid<M> {
    #[inline]
    fn identity() -> Self {
        Self {
            flag: false,
            val: M::identity(),
        }
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        if other.flag {
            Self {
                flag: true,
                val: other.val.clone(),
            }
        } else {
            Self {
                flag: self.flag,
                val: self.val.combine(&other.val),
            }
        }
    }
}

/// Explicit Blelloch (1990) power-of-two balanced binary tree up-sweep & down-sweep
/// exclusive scan. Returns `(exclusive_prefixes, total_reduction)`.
pub fn blelloch_tree_exclusive_scan<M: Monoid>(items: &[M]) -> (Vec<M>, M) {
    let n = items.len();
    if n == 0 {
        return (Vec::new(), M::identity());
    }
    if n == 1 {
        return (vec![M::identity()], items[0].clone());
    }

    let m = n.next_power_of_two();
    let mut tree = Vec::with_capacity(m);
    tree.extend_from_slice(items);
    tree.resize(m, M::identity());

    // Up-sweep (reduce) phase.
    let mut stride = 1usize;
    while stride < m {
        let step = stride * 2;
        let mut idx = step - 1;
        while idx < m {
            let left = &tree[idx - stride];
            let right = &tree[idx];
            tree[idx] = left.combine(right);
            idx += step;
        }
        stride = step;
    }

    let total = tree[m - 1].clone();
    tree[m - 1] = M::identity();

    // Down-sweep phase.
    let mut half = m / 2;
    while half >= 1 {
        let step = half * 2;
        let mut idx = step - 1;
        while idx < m {
            let left_idx = idx - half;
            let old_left = tree[left_idx].clone();
            let parent_prefix = tree[idx].clone();
            tree[left_idx] = parent_prefix.clone();
            tree[idx] = parent_prefix.combine(&old_left);
            idx += step;
        }
        if half == 1 {
            break;
        }
        half /= 2;
    }

    tree.truncate(n);
    (tree, total)
}

/// Portable data-parallel compute abstraction (CPU sequential, multi-threaded CPU, or GPU).
pub trait ComputeBackend: Sync {
    /// Exclusive prefix scan returning `(prefixes, total_reduction)`.
    fn exclusive_scan_with_total<M: Monoid>(&self, items: &[M]) -> (Vec<M>, M);

    /// Exclusive prefix scan returning `prefixes` of length `items.len()`.
    fn exclusive_scan<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        self.exclusive_scan_with_total(items).0
    }

    /// Inclusive prefix scan where `out[i] = items[0] * ... * items[i]`.
    fn inclusive_scan<M: Monoid>(&self, items: &[M]) -> Vec<M>;

    /// Total monoid reduction over `items`.
    fn reduce<M: Monoid>(&self, items: &[M]) -> M;

    /// Segmented inclusive scan where `heads[i] == true` starts a new segment at `i`.
    fn segmented_inclusive_scan<M: Monoid>(&self, items: &[M], heads: &[bool]) -> Vec<M> {
        assert_eq!(
            items.len(),
            heads.len(),
            "segmented_inclusive_scan: items and heads length mismatch"
        );
        let flagged: Vec<FlaggedMonoid<M>> = self.parallel_map(items.len(), |i| FlaggedMonoid {
            flag: heads[i],
            val: items[i].clone(),
        });
        let scanned = self.inclusive_scan(&flagged);
        self.parallel_map(scanned.len(), |i| scanned[i].val.clone())
    }

    /// Fine-grained data-parallel index-mapped construction `0..len -> T` (respects `min_grain`).
    fn parallel_map<T, F>(&self, len: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync;

    /// Coarse-grained task-parallel map across heavyweight independent compilation units
    /// (translation units or functions): forks at most `num_threads` workers once for the
    /// entire batch while running inner per-item passes inline in L1 cache.
    fn parallel_compile_items<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        items
            .iter()
            .enumerate()
            .map(|(idx, item)| f(idx, item))
            .collect()
    }
}

/// Reference single-threaded work-efficient backend.
#[derive(Clone, Copy, Debug, Default)]
pub struct SequentialBackend;

impl ComputeBackend for SequentialBackend {
    fn exclusive_scan_with_total<M: Monoid>(&self, items: &[M]) -> (Vec<M>, M) {
        let mut out = Vec::with_capacity(items.len());
        let mut acc = M::identity();
        for item in items {
            out.push(acc.clone());
            acc = acc.combine(item);
        }
        (out, acc)
    }

    fn inclusive_scan<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        let mut out = Vec::with_capacity(items.len());
        let mut acc = M::identity();
        for item in items {
            acc = acc.combine(item);
            out.push(acc.clone());
        }
        out
    }

    fn reduce<M: Monoid>(&self, items: &[M]) -> M {
        let mut acc = M::identity();
        for item in items {
            acc = acc.combine(item);
        }
        acc
    }

    fn parallel_map<T, F>(&self, len: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        (0..len).map(f).collect()
    }
}

/// Multi-threaded chunked two-phase + Blelloch spine parallel backend using `std::thread::scope`.
#[derive(Clone, Copy, Debug)]
pub struct ParallelCpuBackend {
    pub num_threads: usize,
    pub min_grain: usize,
}

impl Default for ParallelCpuBackend {
    fn default() -> Self {
        let hw = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .max(4);
        Self {
            num_threads: hw,
            min_grain: DEFAULT_MIN_GRAIN,
        }
    }
}

impl ParallelCpuBackend {
    pub fn with_threads(num_threads: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            min_grain: DEFAULT_MIN_GRAIN,
        }
    }

    pub fn with_threads_and_grain(num_threads: usize, min_grain: usize) -> Self {
        Self {
            num_threads: num_threads.max(1),
            min_grain: min_grain.max(1),
        }
    }

    #[inline]
    fn effective_workers(&self, n: usize) -> usize {
        let grain = self.min_grain.max(1);
        let max_by_grain = n / grain;
        self.num_threads.min(max_by_grain)
    }
}

impl ComputeBackend for ParallelCpuBackend {
    fn exclusive_scan_with_total<M: Monoid>(&self, items: &[M]) -> (Vec<M>, M) {
        let n = items.len();
        if n == 0 {
            return (Vec::new(), M::identity());
        }
        if n == 1 {
            return (vec![M::identity()], items[0].clone());
        }
        let p = self.effective_workers(n);
        if p <= 1 {
            return SequentialBackend.exclusive_scan_with_total(items);
        }

        let chunk_len = n.div_ceil(p);
        let num_chunks = n.div_ceil(chunk_len);

        // Phase 1: Parallel per-chunk up-sweep reduction.
        let chunk_totals: Vec<M> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_chunks);
            for chunk in items.chunks(chunk_len) {
                handles.push(s.spawn(move || {
                    let mut acc = M::identity();
                    for item in chunk {
                        acc = acc.combine(item);
                    }
                    acc
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        // Spine phase: Blelloch power-of-two tree exclusive scan across chunk totals.
        let (chunk_prefixes, total) = blelloch_tree_exclusive_scan(&chunk_totals);

        // Phase 2: Parallel down-sweep prefix propagation within each chunk.
        let mut out = vec![M::identity(); n];
        thread::scope(|s| {
            for ((in_chunk, out_chunk), prefix) in items
                .chunks(chunk_len)
                .zip(out.chunks_mut(chunk_len))
                .zip(chunk_prefixes.iter())
            {
                s.spawn(move || {
                    let mut acc = prefix.clone();
                    for (src, dst) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                        *dst = acc.clone();
                        acc = acc.combine(src);
                    }
                });
            }
        });

        (out, total)
    }

    fn inclusive_scan<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }
        let p = self.effective_workers(n);
        if p <= 1 {
            return SequentialBackend.inclusive_scan(items);
        }

        let chunk_len = n.div_ceil(p);
        let num_chunks = n.div_ceil(chunk_len);

        let chunk_totals: Vec<M> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_chunks);
            for chunk in items.chunks(chunk_len) {
                handles.push(s.spawn(move || {
                    let mut acc = M::identity();
                    for item in chunk {
                        acc = acc.combine(item);
                    }
                    acc
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let (chunk_prefixes, _) = blelloch_tree_exclusive_scan(&chunk_totals);

        let mut out = vec![M::identity(); n];
        thread::scope(|s| {
            for ((in_chunk, out_chunk), prefix) in items
                .chunks(chunk_len)
                .zip(out.chunks_mut(chunk_len))
                .zip(chunk_prefixes.iter())
            {
                s.spawn(move || {
                    let mut acc = prefix.clone();
                    for (src, dst) in in_chunk.iter().zip(out_chunk.iter_mut()) {
                        acc = acc.combine(src);
                        *dst = acc.clone();
                    }
                });
            }
        });
        out
    }

    fn reduce<M: Monoid>(&self, items: &[M]) -> M {
        let n = items.len();
        if n == 0 {
            return M::identity();
        }
        let p = self.effective_workers(n);
        if p <= 1 {
            return SequentialBackend.reduce(items);
        }
        let chunk_len = n.div_ceil(p);
        let chunk_totals: Vec<M> = thread::scope(|s| {
            let mut handles = Vec::new();
            for chunk in items.chunks(chunk_len) {
                handles.push(s.spawn(move || {
                    let mut acc = M::identity();
                    for item in chunk {
                        acc = acc.combine(item);
                    }
                    acc
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (_, total) = blelloch_tree_exclusive_scan(&chunk_totals);
        total
    }

    fn parallel_map<T, F>(&self, len: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        if len == 0 {
            return Vec::new();
        }
        let p = self.effective_workers(len);
        if p <= 1 {
            return (0..len).map(f).collect();
        }
        let chunk_len = len.div_ceil(p);
        let f_ref = &f;
        let chunks: Vec<Vec<T>> = thread::scope(|s| {
            let mut handles = Vec::new();
            let mut start = 0usize;
            while start < len {
                let end = (start + chunk_len).min(len);
                handles.push(s.spawn(move || (start..end).map(f_ref).collect::<Vec<T>>()));
                start = end;
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut out = Vec::with_capacity(len);
        for c in chunks {
            out.extend(c);
        }
        out
    }

    fn parallel_compile_items<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        let n = items.len();
        if n == 0 {
            return Vec::new();
        }
        let p = self.num_threads.min(n);
        if p <= 1 {
            return items
                .iter()
                .enumerate()
                .map(|(idx, item)| f(idx, item))
                .collect();
        }
        // Dynamic atomic work-stealing across `p` OS workers: eliminates stragglers when
        // functions or translation units vary widely in size, while maintaining exact
        // deterministic `[0..n]` output order with zero `unsafe` and zero mutex contention!
        let next_idx = std::sync::atomic::AtomicUsize::new(0);
        let f_ref = &f;
        let worker_batches: Vec<Vec<(usize, R)>> = thread::scope(|s| {
            let mut handles = Vec::with_capacity(p);
            for _ in 0..p {
                let next_ref = &next_idx;
                handles.push(s.spawn(move || {
                    let mut local = Vec::with_capacity(n.div_ceil(p) + 1);
                    loop {
                        let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if idx >= n {
                            break;
                        }
                        local.push((idx, f_ref(idx, &items[idx])));
                    }
                    local
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let mut ordered: Vec<Option<R>> = (0..n).map(|_| None).collect();
        for batch in worker_batches {
            for (idx, val) in batch {
                ordered[idx] = Some(val);
            }
        }
        ordered.into_iter().map(|slot| slot.unwrap()).collect()
    }
}

/// Runtime-selectable backend wrapper implementing `ComputeBackend`.
#[derive(Clone, Copy, Debug)]
pub enum RuntimeBackend {
    Sequential(SequentialBackend),
    Parallel(ParallelCpuBackend),
}

impl ComputeBackend for RuntimeBackend {
    fn exclusive_scan_with_total<M: Monoid>(&self, items: &[M]) -> (Vec<M>, M) {
        match self {
            Self::Sequential(b) => b.exclusive_scan_with_total(items),
            Self::Parallel(b) => b.exclusive_scan_with_total(items),
        }
    }

    fn inclusive_scan<M: Monoid>(&self, items: &[M]) -> Vec<M> {
        match self {
            Self::Sequential(b) => b.inclusive_scan(items),
            Self::Parallel(b) => b.inclusive_scan(items),
        }
    }

    fn reduce<M: Monoid>(&self, items: &[M]) -> M {
        match self {
            Self::Sequential(b) => b.reduce(items),
            Self::Parallel(b) => b.reduce(items),
        }
    }

    fn parallel_map<T, F>(&self, len: usize, f: F) -> Vec<T>
    where
        T: Send,
        F: Fn(usize) -> T + Sync,
    {
        match self {
            Self::Sequential(b) => b.parallel_map(len, f),
            Self::Parallel(b) => b.parallel_map(len, f),
        }
    }

    fn parallel_compile_items<T, R, F>(&self, items: &[T], f: F) -> Vec<R>
    where
        T: Sync,
        R: Send,
        F: Fn(usize, &T) -> R + Sync,
    {
        match self {
            Self::Sequential(b) => b.parallel_compile_items(items, f),
            Self::Parallel(b) => b.parallel_compile_items(items, f),
        }
    }
}
