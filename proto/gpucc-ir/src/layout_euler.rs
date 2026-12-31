//! Pass 4: Closed-Form Affine Struct Layout Monoid & Tarjan-Vishkin Euler-Tour Tree Scan.
//!
//! 1. **Affine Alignment Monoid**: Represents power-of-two field alignment & byte advancement
//!    in canonical closed form `F_{a, p, s}(x) = align(x + p, a) + s` (`0 <= p < a`, `a = 2^k`).
//!    Composition is exact and strictly associative, computing C/C++ struct field byte offsets
//!    and tail-padded total struct sizes via parallel `exclusive_scan`.
//! 2. **Tarjan-Vishkin / Wyllie Stackless Euler-Tour Scan**: Builds the `2*N` Enter/Exit
//!    Euler circuit of a flat scope/AST forest using local `O(1)` successor edges + parallel
//!    pointer-jumping list ranking (zero recursive DFS), then scans `EulerMonoid` to compute
//!    lexical depth, subtree sizes, `O(1)` ancestry queries, and nearest-enclosing-scope resolution.

use crate::algebra::{ComputeBackend, Monoid};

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

/// Canonical 3-parameter closed-form Power-of-Two Affine Alignment Monoid element:
/// `F(x) = align_up(x + pre_pad, align) + post_size`, with `align = 2^k` and `0 <= pre_pad < align`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineAlign {
    pub align: u32,
    pub pre_pad: u32,
    pub post_size: u32,
}

impl AffineAlign {
    /// Construct the transfer function `x -> align_up(x, align) + size` for a single struct field.
    #[inline]
    pub fn field(align: u32, size: u32) -> Self {
        assert!(
            align.is_power_of_two(),
            "AffineAlign requires power-of-two alignment, got {align}"
        );
        Self {
            align,
            pre_pad: 0,
            post_size: size,
        }
    }

    /// Evaluate `F(x) = align_up(x + pre_pad, align) + post_size` (overflow-checked).
    #[inline]
    pub fn apply(&self, x: u32) -> u32 {
        let shifted = x
            .checked_add(self.pre_pad)
            .expect("AffineAlign::apply pre_pad overflow");
        align_up(shifted, self.align)
            .checked_add(self.post_size)
            .expect("AffineAlign::apply post_size overflow")
    }
}

impl Monoid for AffineAlign {
    #[inline]
    fn identity() -> Self {
        Self {
            align: 1,
            pre_pad: 0,
            post_size: 0,
        }
    }

    /// Compose `self` followed by `other`: `(other o self)(x) = other.apply(self.apply(x))`.
    #[inline]
    fn combine(&self, other: &Self) -> Self {
        if self.align >= other.align {
            // `other.align` divides `self.align`, so `align_up(x + p1, a1)` is already a multiple of `a2`.
            Self {
                align: self.align,
                pre_pad: self.pre_pad,
                post_size: align_up(self.post_size + other.pre_pad, other.align) + other.post_size,
            }
        } else {
            // `self.align` divides `other.align`:
            // align_up(align_up(x + p1, a1) + s1 + p2, a2) == align_up(x + p1 + align_up(s1 + p2, a1), a2).
            let t = self.pre_pad + align_up(self.post_size + other.pre_pad, self.align);
            let new_pre_pad = t & (other.align - 1);
            let carry = t & !(other.align - 1);
            Self {
                align: other.align,
                pre_pad: new_pre_pad,
                post_size: carry + other.post_size,
            }
        }
    }
}

/// Computed C ABI struct layout.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructLayout {
    pub field_offsets: Vec<u32>,
    pub raw_size: u32,
    pub total_size: u32,
    pub align: u32,
}

/// Compute C/C++ struct field byte offsets and total aligned struct size via `exclusive_scan`.
/// `fields` is a slice of `(align, size)` pairs.
pub fn layout_struct<B: ComputeBackend>(fields: &[(u32, u32)], backend: &B) -> StructLayout {
    if fields.is_empty() {
        return StructLayout {
            field_offsets: Vec::new(),
            raw_size: 0,
            total_size: 0,
            align: 1,
        };
    }

    let elems = backend.parallel_map(fields.len(), |i| {
        let (align, size) = fields[i];
        AffineAlign::field(align, size)
    });
    let (prefixes, total) = backend.exclusive_scan_with_total(&elems);

    let field_offsets = backend.parallel_map(fields.len(), |i| {
        let cursor = prefixes[i].apply(0);
        align_up(cursor, fields[i].0)
    });

    let struct_align = total.align;
    let raw_size = total.apply(0);
    let total_size = align_up(raw_size, struct_align);

    StructLayout {
        field_offsets,
        raw_size,
        total_size,
        align: struct_align,
    }
}

pub const NO_NODE: u32 = u32::MAX;

/// Monoid scanned over the `2*N` Euler tour edge array (`Enter` = `(+1, 1)`, `Exit` = `(-1, 0)`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct EulerMonoid {
    pub delta_depth: i32,
    pub enter_count: u32,
}

impl Monoid for EulerMonoid {
    #[inline]
    fn identity() -> Self {
        Self {
            delta_depth: 0,
            enter_count: 0,
        }
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        Self {
            delta_depth: self.delta_depth + other.delta_depth,
            enter_count: self.enter_count + other.enter_count,
        }
    }
}

impl EulerMonoid {
    #[inline]
    pub fn enter() -> Self {
        Self {
            delta_depth: 1,
            enter_count: 1,
        }
    }

    #[inline]
    pub fn exit() -> Self {
        Self {
            delta_depth: -1,
            enter_count: 0,
        }
    }
}

/// Flat Euler-tour tree index over `N` scope/AST nodes.
#[derive(Clone, Debug)]
pub struct EulerTree {
    /// Linearized `2*N` Euler tour event array: even `2*v` = `Enter(v)`, odd `2*v + 1` = `Exit(v)`.
    pub tour_events: Vec<u32>,
    /// Position of `Enter(v)` in `tour_events` (`0..2*N`).
    pub enter_pos: Vec<u32>,
    /// Position of `Exit(v)` in `tour_events` (`0..2*N`).
    pub exit_pos: Vec<u32>,
    /// Tree depth of node `v` (roots have depth 0).
    pub depth: Vec<u32>,
    /// Number of nodes in `v`'s subtree (including `v` itself; leaves have `subtree_size == 1`).
    pub subtree_size: Vec<u32>,
    /// Nearest strictly enclosing (or self, if `is_scope[v]`) scope node for every node `v`, or `NO_NODE`.
    pub nearest_scope: Vec<u32>,
}

impl EulerTree {
    /// `O(1)` subtree ancestry query: returns `true` iff `ancestor` is an ancestor of `descendant` (or equal).
    #[inline]
    pub fn is_ancestor(&self, ancestor: usize, descendant: usize) -> bool {
        self.enter_pos[ancestor] <= self.enter_pos[descendant]
            && self.exit_pos[descendant] <= self.exit_pos[ancestor]
    }
}

/// Build an `EulerTree` over a flat parent-pointer forest (`parents[v] == NO_NODE` for roots)
/// using Tarjan-Vishkin `O(1)` next-edge wiring + Wyllie parallel pointer-jumping list ranking
/// + `EulerMonoid` parallel prefix scan (zero recursive DFS).
pub fn build_euler_tour<B: ComputeBackend>(
    parents: &[u32],
    is_scope: &[bool],
    backend: &B,
) -> EulerTree {
    let n = parents.len();
    assert_eq!(n, is_scope.len());
    if n == 0 {
        return EulerTree {
            tour_events: Vec::new(),
            enter_pos: Vec::new(),
            exit_pos: Vec::new(),
            depth: Vec::new(),
            subtree_size: Vec::new(),
            nearest_scope: Vec::new(),
        };
    }

    // Build ordered `first_child` / `next_sibling` links preserving node index order.
    let mut first_child = vec![NO_NODE; n];
    let mut last_child = vec![NO_NODE; n];
    let mut next_sibling = vec![NO_NODE; n];
    let mut roots = Vec::new();

    for v in 0..n {
        let p = parents[v];
        if p == NO_NODE {
            roots.push(v as u32);
        } else {
            let pu = p as usize;
            if first_child[pu] == NO_NODE {
                first_child[pu] = v as u32;
            } else {
                next_sibling[last_child[pu] as usize] = v as u32;
            }
            last_child[pu] = v as u32;
        }
    }

    let mut next_root = vec![NO_NODE; n];
    for w in roots.windows(2) {
        next_root[w[0] as usize] = w[1];
    }

    // Event encoding: `2*v` = Enter(v), `2*v + 1` = Exit(v).
    let num_events = 2 * n;
    let succ: Vec<u32> = backend.parallel_map(num_events, |e| {
        let v = e / 2;
        let is_exit = (e & 1) == 1;
        if !is_exit {
            // After Enter(v): descend into first child if any, else immediately Exit(v).
            let fc = first_child[v];
            if fc != NO_NODE {
                2 * fc
            } else {
                (2 * v + 1) as u32
            }
        } else {
            // After Exit(v): advance to next sibling's Enter, else Exit(parent), else next root's Enter.
            let ns = next_sibling[v];
            if ns != NO_NODE {
                2 * ns
            } else if parents[v] != NO_NODE {
                2 * parents[v] + 1
            } else if next_root[v] != NO_NODE {
                2 * next_root[v]
            } else {
                NO_NODE
            }
        }
    });

    // Wyllie parallel list ranking via pointer jumping (`O(log N)` parallel_map rounds).
    let mut jump: Vec<usize> = backend.parallel_map(num_events, |e| {
        if succ[e] == NO_NODE {
            e
        } else {
            succ[e] as usize
        }
    });
    let mut dist_to_end: Vec<u32> =
        backend.parallel_map(num_events, |e| if succ[e] == NO_NODE { 0 } else { 1 });

    let mut step = 1usize;
    while step < num_events {
        let prev_jump = &jump;
        let prev_dist = &dist_to_end;
        let next_pair: Vec<(usize, u32)> = backend.parallel_map(num_events, |e| {
            let mid = prev_jump[e];
            (prev_jump[mid], prev_dist[e] + prev_dist[mid])
        });
        for e in 0..num_events {
            jump[e] = next_pair[e].0;
            dist_to_end[e] = next_pair[e].1;
        }
        step *= 2;
    }

    let last_idx = (num_events - 1) as u32;
    let mut tour_events = vec![0u32; num_events];
    let mut enter_pos = vec![0u32; n];
    let mut exit_pos = vec![0u32; n];
    for e in 0..num_events {
        let pos = (last_idx - dist_to_end[e]) as usize;
        tour_events[pos] = e as u32;
        if (e & 1) == 0 {
            enter_pos[e / 2] = pos as u32;
        } else {
            exit_pos[e / 2] = pos as u32;
        }
    }

    // Parallel EulerMonoid prefix scan over `tour_events` for depth & subtree size!
    let euler_weights = backend.parallel_map(num_events, |pos| {
        if (tour_events[pos] & 1) == 0 {
            EulerMonoid::enter()
        } else {
            EulerMonoid::exit()
        }
    });
    let euler_scan = backend.exclusive_scan(&euler_weights);

    let depth = backend.parallel_map(n, |v| euler_scan[enter_pos[v] as usize].delta_depth as u32);
    let subtree_size = backend.parallel_map(n, |v| {
        euler_scan[exit_pos[v] as usize].enter_count - euler_scan[enter_pos[v] as usize].enter_count
    });

    // Nearest-enclosing-scope resolution via scope-filtered Euler depth scan + level bucketing!
    let scope_weights = backend.parallel_map(num_events, |pos| {
        let ev = tour_events[pos] as usize;
        let v = ev / 2;
        if !is_scope[v] {
            EulerMonoid::identity()
        } else if (ev & 1) == 0 {
            EulerMonoid::enter()
        } else {
            EulerMonoid::exit()
        }
    });
    let scope_scan = backend.exclusive_scan(&scope_weights);

    let mut max_scope_depth = 0usize;
    for pos in 0..num_events {
        let ev = tour_events[pos] as usize;
        if (ev & 1) == 0 && is_scope[ev / 2] {
            let sd = scope_scan[pos].delta_depth as usize;
            max_scope_depth = max_scope_depth.max(sd + 1);
        }
    }

    let mut scope_enters_by_level: Vec<Vec<(u32, u32)>> = vec![Vec::new(); max_scope_depth];
    for pos in 0..num_events {
        let ev = tour_events[pos] as usize;
        if (ev & 1) == 0 && is_scope[ev / 2] {
            let sd = scope_scan[pos].delta_depth as usize;
            scope_enters_by_level[sd].push((pos as u32, (ev / 2) as u32));
        }
    }

    let nearest_scope = backend.parallel_map(n, |v| {
        if is_scope[v] {
            return v as u32;
        }
        let pos = enter_pos[v];
        let sd = scope_scan[pos as usize].delta_depth;
        if sd <= 0 {
            NO_NODE
        } else {
            let candidates = &scope_enters_by_level[(sd - 1) as usize];
            let idx = candidates.partition_point(|&(enter_p, _)| enter_p < pos);
            debug_assert!(idx > 0);
            candidates[idx - 1].1
        }
    });

    EulerTree {
        tour_events,
        enter_pos,
        exit_pos,
        depth,
        subtree_size,
        nearest_scope,
    }
}
