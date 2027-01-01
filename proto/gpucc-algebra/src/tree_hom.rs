//! Flat Array-FP Forests, Euler-Tour Linearization & Data-Parallel Tree Homomorphisms.
//!
//! # Literature Foundations
//! - A. W. Hsu (2019), *A Data Parallel Compiler Hosted on the GPU* (`Co-dfns`), Indiana University.
//! - M. Vollmer, S. Spall, B. Chamith, L. Koparkar, C. Koparkar, M. Kulkarni, S. Tobin-Hochstadt,
//!   R. R. Newton (2017), *Compiling Tree Transforms to Operate on Packed Representations*
//!   (`Gibbon`), ECOOP '17 / PLDI '19 *LoCal*.
//! - J. Gibbons (1996), *The Third Homomorphism Theorem*, J. Functional Programming 6(4).
//! - K. Morita, A. Morihata, K. Matsuzaki, Z. Hu, M. Takeichi (2007), *Automatic Inversion
//!   Generates Divide-and-Conquer Parallel Programs* (Parallel Tree Contraction via Linear
//!   Context Transformers), PLDI '07.

use crate::semiring::Semiring;
use crate::{ComputeBackend, CopyMonoid, EulerMonoid, Monoid};

/// Sentinel parent index for root nodes in [`FlatForest`].
pub const NO_PARENT: u32 = u32::MAX;

/// Balanced Euler-tour / Dyck bracket event (`Enter` = open subtree `(`, `Exit` = close subtree `)`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum EulerBracket {
    Enter = 0,
    Exit = 1,
}

impl EulerBracket {
    #[inline(always)]
    pub const fn to_euler_monoid(self) -> EulerMonoid {
        match self {
            Self::Enter => EulerMonoid::enter(),
            Self::Exit => EulerMonoid::exit(),
        }
    }
}

/// Structural validation errors when constructing a [`FlatForest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ForestError {
    /// Forest exceeds `u32::MAX - 1` nodes (`u32::MAX` is reserved for [`NO_PARENT`]).
    TooManyNodes { len: usize },
    /// `parent[node]` refers to an out-of-bounds index `>= num_nodes` (other than [`NO_PARENT`]).
    ParentOutOfBounds {
        node: usize,
        parent: u32,
        num_nodes: usize,
    },
    /// `parent[node] >= node`: violates the topological preorder invariant `parent[i] < i`.
    NotTopologicalPreorder { node: usize, parent: u32 },
    /// `parent[node]` refers to an ancestor whose DFS subtree was already closed by an earlier
    /// sibling or subsequent root (violating the Gibbon / Co-dfns contiguous `i..i+subtree_size[i]`
    /// preorder layout).
    NonContiguousSubtree { node: usize, parent: u32 },
    /// `node` belongs to a cycle in the general parent-pointer graph.
    CycleDetected { node: usize },
    /// Euler-tour bracket stream has odd length or non-zero total depth delta.
    UnbalancedEulerTour { len: usize, final_depth: i32 },
    /// Euler-tour bracket stream underflowed below depth `0` at event `pos`.
    NegativeEulerDepth { pos: usize },
}

/// Zero-pointer, unboxed columnar DFS-preorder forest (`Co-dfns` / `Gibbon` layout).
///
/// Every node `i in 0..num_nodes` satisfies:
/// - `parent[i] == NO_PARENT` (if `i` is a root) or `parent[i] < i`;
/// - Node `i`'s entire subtree is the **exact contiguous slice** `i .. i + subtree_size[i] as usize`;
/// - Node `i`'s ordered direct children are the flat CSR slice `self.children_of(i)`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlatForest {
    pub parent: Vec<u32>,
    pub depth: Vec<u32>,
    pub subtree_size: Vec<u32>,
    pub roots: Vec<u32>,
    pub child_offsets: Vec<u32>,
    pub children: Vec<u32>,
    pub level_offsets: Vec<u32>,
    pub level_nodes: Vec<u32>,
    pub max_depth: u32,
}

impl FlatForest {
    /// Construct and validate a [`FlatForest`] in strict $O(N)$ time (zero recursion) from a
    /// preorder parent vector (`NO_PARENT = u32::MAX` for roots, `parent[i] < i`, contiguous
    /// DFS subtrees).
    pub fn from_parents(parent: &[u32]) -> Result<Self, ForestError> {
        let n = parent.len();
        if n >= (NO_PARENT as usize) {
            return Err(ForestError::TooManyNodes { len: n });
        }
        if n == 0 {
            return Ok(Self {
                parent: Vec::new(),
                depth: Vec::new(),
                subtree_size: Vec::new(),
                roots: Vec::new(),
                child_offsets: vec![0],
                children: Vec::new(),
                level_offsets: vec![0],
                level_nodes: Vec::new(),
                max_depth: 0,
            });
        }

        let mut depth = vec![0u32; n];
        let mut subtree_size = vec![0u32; n];
        let mut roots = Vec::new();
        let mut child_counts = vec![0u32; n];
        let mut active_stack: Vec<usize> = Vec::new();
        let mut max_depth = 0u32;

        // Pass 1 (O(N) stack check): validate `parent[i] < i` + contiguous DFS preorder subtrees,
        // while computing `depth[i]` and closing `subtree_size[u] = close_idx - u` on pop!
        for (i, &p) in parent.iter().enumerate() {
            if p == NO_PARENT {
                while let Some(closed) = active_stack.pop() {
                    subtree_size[closed] = (i - closed) as u32;
                }
                roots.push(i as u32);
                depth[i] = 0;
                active_stack.push(i);
            } else {
                let pu = p as usize;
                if pu >= n {
                    return Err(ForestError::ParentOutOfBounds {
                        node: i,
                        parent: p,
                        num_nodes: n,
                    });
                }
                if pu >= i {
                    return Err(ForestError::NotTopologicalPreorder { node: i, parent: p });
                }
                while let Some(&top) = active_stack.last() {
                    if top == pu {
                        break;
                    }
                    active_stack.pop();
                    subtree_size[top] = (i - top) as u32;
                }
                if active_stack.last().copied() != Some(pu) {
                    return Err(ForestError::NonContiguousSubtree { node: i, parent: p });
                }
                let d = depth[pu] + 1;
                depth[i] = d;
                if d > max_depth {
                    max_depth = d;
                }
                child_counts[pu] += 1;
                active_stack.push(i);
            }
        }
        while let Some(closed) = active_stack.pop() {
            subtree_size[closed] = (n - closed) as u32;
        }

        Ok(Self::finalize_csr_and_levels(
            parent.to_vec(),
            depth,
            subtree_size,
            roots,
            &child_counts,
            max_depth,
        ))
    }

    /// Construct a [`FlatForest`] from an arbitrary acyclic parent-pointer array (even when
    /// `parent[i] > i` or nodes are in BFS order!) by validating acyclicity and linearizing into
    /// contiguous DFS preorder in $O(N)$ time. Returns `(forest, old_to_preorder_index)`.
    pub fn from_arbitrary_parents_reordered(
        parent: &[u32],
    ) -> Result<(Self, Vec<u32>), ForestError> {
        let n = parent.len();
        if n >= (NO_PARENT as usize) {
            return Err(ForestError::TooManyNodes { len: n });
        }
        if n == 0 {
            return Ok((Self::from_parents(&[])?, Vec::new()));
        }

        let mut counts = vec![0u32; n];
        let mut roots = Vec::new();
        for (i, &p) in parent.iter().enumerate() {
            if p == NO_PARENT {
                roots.push(i as u32);
            } else {
                let pu = p as usize;
                if pu >= n {
                    return Err(ForestError::ParentOutOfBounds {
                        node: i,
                        parent: p,
                        num_nodes: n,
                    });
                }
                if pu == i {
                    return Err(ForestError::CycleDetected { node: i });
                }
                counts[pu] += 1;
            }
        }

        let mut offsets = vec![0u32; n + 1];
        for i in 0..n {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut cursor = offsets[..n].to_vec();
        let mut children = vec![0u32; offsets[n] as usize];
        for (i, &p) in parent.iter().enumerate() {
            if p != NO_PARENT {
                let pos = cursor[p as usize] as usize;
                children[pos] = i as u32;
                cursor[p as usize] += 1;
            }
        }

        // Iterative preorder traversal from `roots`. Unvisited nodes lead into cycles.
        let mut old_to_new = vec![NO_PARENT; n];
        let mut new_parent = Vec::with_capacity(n);
        let mut stack: Vec<u32> = Vec::new();
        for &r in roots.iter().rev() {
            stack.push(r);
        }
        while let Some(u_u32) = stack.pop() {
            let u = u_u32 as usize;
            if old_to_new[u] != NO_PARENT {
                return Err(ForestError::CycleDetected { node: u });
            }
            let new_id = new_parent.len() as u32;
            old_to_new[u] = new_id;
            let p_old = parent[u];
            let p_new = if p_old == NO_PARENT {
                NO_PARENT
            } else {
                old_to_new[p_old as usize]
            };
            new_parent.push(p_new);

            let s = offsets[u] as usize;
            let e = offsets[u + 1] as usize;
            for &ch in children[s..e].iter().rev() {
                stack.push(ch);
            }
        }

        if new_parent.len() != n
            && let Some(mut node) = old_to_new.iter().position(|&id| id == NO_PARENT)
        {
            // A descendant of a cycle can precede every cycle member. Its entire
            // parent chain is unvisited; the first repeated node is on the cycle.
            while old_to_new[node] == NO_PARENT {
                old_to_new[node] = 0;
                node = parent[node] as usize;
            }
            return Err(ForestError::CycleDetected { node });
        }

        let forest = Self::from_parents(&new_parent)?;
        Ok((forest, old_to_new))
    }

    /// Construct and validate a [`FlatForest`] from a balanced `2*N` `(Enter, Exit)` Euler-tour /
    /// Dyck bracket stream using an [`EulerMonoid`] parallel prefix scan on [`ComputeBackend`].
    pub fn from_euler_brackets<B: ComputeBackend>(
        events: &[EulerBracket],
        backend: &B,
    ) -> Result<Self, ForestError> {
        let m = events.len();
        if m == 0 {
            return Self::from_parents(&[]);
        }
        if (m / 2) >= (NO_PARENT as usize) {
            return Err(ForestError::TooManyNodes { len: m / 2 });
        }

        let euler_elems: Vec<EulerMonoid> =
            backend.parallel_map(m, |k| events[k].to_euler_monoid());
        let (prefixes, total) = backend.exclusive_scan_with_total(&euler_elems);

        if (m & 1) != 0 || total.delta_depth != 0 {
            return Err(ForestError::UnbalancedEulerTour {
                len: m,
                final_depth: total.delta_depth,
            });
        }

        let n = total.enter_count as usize;
        let mut parent = vec![NO_PARENT; n];
        let mut depth = vec![0u32; n];
        let mut subtree_size = vec![0u32; n];
        let mut enter_count_at_open = vec![0u32; n];
        let mut roots = Vec::new();
        let mut child_counts = vec![0u32; n];
        let mut active_at_depth: Vec<u32> = Vec::new();
        let mut max_depth = 0u32;

        for (k, (&ev, &pref)) in events.iter().zip(prefixes.iter()).enumerate() {
            if pref.delta_depth < 0 {
                return Err(ForestError::NegativeEulerDepth { pos: k });
            }
            match ev {
                EulerBracket::Enter => {
                    let node_idx = pref.enter_count as usize;
                    let d = pref.delta_depth as u32;
                    let du = d as usize;
                    depth[node_idx] = d;
                    enter_count_at_open[node_idx] = pref.enter_count;
                    if d > max_depth {
                        max_depth = d;
                    }
                    if du >= active_at_depth.len() {
                        active_at_depth.resize(du + 1, NO_PARENT);
                    }
                    active_at_depth[du] = node_idx as u32;
                    if du == 0 {
                        parent[node_idx] = NO_PARENT;
                        roots.push(node_idx as u32);
                    } else {
                        let p = active_at_depth[du - 1];
                        parent[node_idx] = p;
                        child_counts[p as usize] += 1;
                    }
                }
                EulerBracket::Exit => {
                    if pref.delta_depth < 1 {
                        return Err(ForestError::NegativeEulerDepth { pos: k });
                    }
                    let du = (pref.delta_depth - 1) as usize;
                    let node_idx = active_at_depth[du] as usize;
                    // Exact EulerMonoid difference identity: every node inside `node_idx`'s
                    // subtree was entered between `Enter(node_idx)` and `Exit(node_idx)`.
                    subtree_size[node_idx] = pref.enter_count - enter_count_at_open[node_idx];
                }
            }
        }

        Ok(Self::finalize_csr_and_levels(
            parent,
            depth,
            subtree_size,
            roots,
            &child_counts,
            max_depth,
        ))
    }

    /// Parse an ASCII balanced-parenthesis string (`'('`/`'['`/`'{'` = `Enter`,
    /// `')'`/`']'`/`'}'` = `Exit`, ignoring whitespace) into a [`FlatForest`].
    pub fn from_ascii_parens<B: ComputeBackend>(
        parens: &[u8],
        backend: &B,
    ) -> Result<Self, ForestError> {
        let mut events = Vec::with_capacity(parens.len());
        for (idx, &b) in parens.iter().enumerate() {
            match b {
                b'(' | b'[' | b'{' => events.push(EulerBracket::Enter),
                b')' | b']' | b'}' => events.push(EulerBracket::Exit),
                b' ' | b'\t' | b'\n' | b'\r' => {}
                _ => {
                    return Err(ForestError::NegativeEulerDepth { pos: idx });
                }
            }
        }
        Self::from_euler_brackets(&events, backend)
    }

    fn finalize_csr_and_levels(
        parent: Vec<u32>,
        depth: Vec<u32>,
        subtree_size: Vec<u32>,
        roots: Vec<u32>,
        child_counts: &[u32],
        max_depth: u32,
    ) -> Self {
        let n = parent.len();
        let mut child_offsets = vec![0u32; n + 1];
        for i in 0..n {
            child_offsets[i + 1] = child_offsets[i] + child_counts[i];
        }
        let mut child_cursor = child_offsets[..n].to_vec();
        let mut children = vec![0u32; child_offsets[n] as usize];
        for (i, &p) in parent.iter().enumerate() {
            if p != NO_PARENT {
                let pos = child_cursor[p as usize] as usize;
                children[pos] = i as u32;
                child_cursor[p as usize] += 1;
            }
        }

        let num_levels = (max_depth as usize) + 1;
        let mut level_counts = vec![0u32; num_levels];
        for &d in &depth {
            level_counts[d as usize] += 1;
        }
        let mut level_offsets = vec![0u32; num_levels + 1];
        for l in 0..num_levels {
            level_offsets[l + 1] = level_offsets[l] + level_counts[l];
        }
        let mut level_cursor = level_offsets[..num_levels].to_vec();
        let mut level_nodes = vec![0u32; n];
        for (i, &d) in depth.iter().enumerate() {
            let pos = level_cursor[d as usize] as usize;
            level_nodes[pos] = i as u32;
            level_cursor[d as usize] += 1;
        }

        Self {
            parent,
            depth,
            subtree_size,
            roots,
            child_offsets,
            children,
            level_offsets,
            level_nodes,
            max_depth,
        }
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.parent.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// Ordered direct children slice of node `i`.
    #[inline]
    pub fn children_of(&self, i: usize) -> &[u32] {
        let s = self.child_offsets[i] as usize;
        let e = self.child_offsets[i + 1] as usize;
        &self.children[s..e]
    }

    /// Nodes at exact tree depth `d` (`0..=max_depth`).
    #[inline]
    pub fn nodes_at_depth(&self, d: u32) -> &[u32] {
        if (d as usize) + 1 >= self.level_offsets.len() {
            return &[];
        }
        let s = self.level_offsets[d as usize] as usize;
        let e = self.level_offsets[d as usize + 1] as usize;
        &self.level_nodes[s..e]
    }

    /// Contiguous `Gibbon` / `Co-dfns` preorder slice index range `i .. i + subtree_size[i]`
    /// containing node `i` and all of its descendants.
    #[inline]
    pub fn subtree_range(&self, i: usize) -> core::ops::Range<usize> {
        i..(i + self.subtree_size[i] as usize)
    }

    /// $O(1)$ Gibbon interval ancestry test: true iff `ancestor` is an ancestor of `descendant`
    /// (reflexive: `is_ancestor(u, u) == true`).
    #[inline]
    pub fn is_ancestor(&self, ancestor: usize, descendant: usize) -> bool {
        ancestor <= descendant && descendant < ancestor + (self.subtree_size[ancestor] as usize)
    }

    /// Serialize this [`FlatForest`] back into its canonical `2*N` balanced [`EulerBracket`]
    /// tour in $O(N)$ time (zero recursion, using preorder `subtree_size` end-events).
    pub fn to_euler_brackets(&self) -> Vec<EulerBracket> {
        let n = self.num_nodes();
        if n == 0 {
            return Vec::new();
        }
        let mut events = Vec::with_capacity(2 * n);
        let mut close_deadlines: Vec<usize> = Vec::new();
        for i in 0..n {
            while let Some(&end_idx) = close_deadlines.last() {
                if end_idx == i {
                    close_deadlines.pop();
                    events.push(EulerBracket::Exit);
                } else {
                    break;
                }
            }
            events.push(EulerBracket::Enter);
            close_deadlines.push(i + self.subtree_size[i] as usize);
        }
        while close_deadlines.pop().is_some() {
            events.push(EulerBracket::Exit);
        }
        events
    }

    // ========================================================================
    // Combinator 1: Parallel Inherited-Attribute Evaluation (`O(log D)` Passes)
    // ========================================================================

    /// Parallel inclusive root-to-node ancestral prefix scan in $O(\log D)$ pointer-doubling
    /// passes (`D = self.max_depth`):
    ///
    /// For every node `i in 0..num_nodes`, computes:
    /// $$\text{out}[i] \;=\; w[\text{root}(i)] \otimes \dots \otimes w[\text{parent}[i]] \otimes w[i]$$
    /// in exact root-to-leaf diagram order.
    ///
    /// **Requires ZERO group inverses and ZERO commutativity**: unlike Euler-tour linear prefix
    /// sums (which require inverse elements on `Exit` edges), pointer-doubling path composition
    /// works for **any** non-commutative, non-invertible [`Monoid`] (e.g., `LexEndo16`,
    /// `CondMaskMonoid`, `KnownBitsEndo64`, `ConstAffineEndo`, lexical scope tables).
    pub fn ancestral_prefix_scan<M, B>(&self, node_weights: &[M], backend: &B) -> Vec<M>
    where
        M: Monoid,
        B: ComputeBackend,
    {
        let n = self.num_nodes();
        assert_eq!(
            node_weights.len(),
            n,
            "ancestral_prefix_scan: node_weights length mismatch"
        );
        if n == 0 {
            return Vec::new();
        }

        let mut anc = self.parent.clone();
        let mut acc = node_weights.to_vec();

        let max_d = self.max_depth as usize;
        let mut stride = 1usize;
        while stride <= max_d {
            let prev_anc = &anc;
            let prev_acc = &acc;
            let next: Vec<(u32, M)> = backend.parallel_map(n, |i| {
                let p = prev_anc[i];
                if p == NO_PARENT {
                    (NO_PARENT, prev_acc[i].clone())
                } else {
                    let pu = p as usize;
                    (prev_anc[pu], prev_acc[pu].combine(&prev_acc[i]))
                }
            });
            for (i, (na, nm)) in next.into_iter().enumerate() {
                anc[i] = na;
                acc[i] = nm;
            }
            stride <<= 1;
        }
        acc
    }

    /// Parallel strict-ancestor (exclusive) root-to-parent scan:
    /// `out[root] = M::identity()`, `out[i] = w[root(i)] ⊗ ... ⊗ w[parent[i]]`.
    pub fn exclusive_ancestral_prefix_scan<M, B>(&self, node_weights: &[M], backend: &B) -> Vec<M>
    where
        M: Monoid,
        B: ComputeBackend,
    {
        let n = self.num_nodes();
        assert_eq!(
            node_weights.len(),
            n,
            "exclusive_ancestral_prefix_scan: node_weights length mismatch"
        );
        if n == 0 {
            return Vec::new();
        }
        let inclusive = self.ancestral_prefix_scan(node_weights, backend);
        backend.parallel_map(n, |i| {
            let p = self.parent[i];
            if p == NO_PARENT {
                M::identity()
            } else {
                inclusive[p as usize].clone()
            }
        })
    }

    // ========================================================================
    // Combinator 2A: Unboxed Bottom-Up Catamorphism (Reverse-Preorder & Level-Parallel)
    // ========================================================================

    /// Stackless unboxed bottom-up tree catamorphism over flat CSR child slices:
    /// evaluates `fold_node(node_idx, &child_refs)` in reverse topological preorder
    /// (`N - 1` down to `0`, guaranteeing every child `c > i` is already evaluated
    /// without recursion or `A: Clone` overhead).
    pub fn bottom_up_catamorphism<A, F>(&self, mut fold_node: F) -> Vec<A>
    where
        F: FnMut(usize, &[&A]) -> A,
    {
        let n = self.num_nodes();
        if n == 0 {
            return Vec::new();
        }
        let mut results: Vec<Option<A>> = (0..n).map(|_| None).collect();

        for i in (0..n).rev() {
            let (head, tail) = results.split_at_mut(i + 1);
            let kids = self.children_of(i);
            let child_refs: Vec<&A> = kids
                .iter()
                .map(|&c| {
                    tail[(c as usize) - (i + 1)]
                        .as_ref()
                        .expect("reverse preorder guarantees child c > i is already evaluated")
                })
                .collect();
            head[i] = Some(fold_node(i, &child_refs));
        }

        results
            .into_iter()
            .map(|slot| slot.expect("every node 0..n evaluated"))
            .collect()
    }

    /// Level-synchronous data-parallel bottom-up tree catamorphism (`d = max_depth` down to `0`),
    /// evaluating all nodes at the same tree depth concurrently via [`ComputeBackend::parallel_map`].
    pub fn parallel_bottom_up_catamorphism<A, F, B>(&self, backend: &B, fold_node: F) -> Vec<A>
    where
        A: Send + Sync,
        F: Fn(usize, &[&A]) -> A + Sync,
        B: ComputeBackend,
    {
        let n = self.num_nodes();
        if n == 0 {
            return Vec::new();
        }
        let mut results: Vec<Option<A>> = (0..n).map(|_| None).collect();
        let fold_ref = &fold_node;

        for d in (0..=self.max_depth).rev() {
            let level = self.nodes_at_depth(d);
            let frozen: &[Option<A>] = &results;
            let level_vals: Vec<A> = backend.parallel_map(level.len(), |pos| {
                let u = level[pos] as usize;
                let kids = self.children_of(u);
                let child_refs: Vec<&A> = kids
                    .iter()
                    .map(|&c| {
                        frozen[c as usize]
                            .as_ref()
                            .expect("deeper level d + 1 already finalized")
                    })
                    .collect();
                fold_ref(u, &child_refs)
            });
            for (&u_u32, val) in level.iter().zip(level_vals) {
                results[u_u32 as usize] = Some(val);
            }
        }

        results
            .into_iter()
            .map(|slot| slot.expect("every node across all levels evaluated"))
            .collect()
    }
}

// ============================================================================
// Combinator 2B: Morita `AffineSemiringEndo<S>` & Parallel Spine Tree Contraction
// ============================================================================

/// Morita-style `#[repr(C)]` associative linear context transformer over `S: Semiring`:
/// $$F(x) \;=\; \text{mul} \otimes x \;\oplus\; \text{add}.$$
///
/// Diagram-order composition (`self` inner context applied first, `other` outer context second):
/// `(self.combine(&other)).apply(&x) == other.apply(&self.apply(&x))`:
/// $$(a_1, b_1) \otimes_{\text{endo}} (a_2, b_2) \;=\; \bigl(a_2 \otimes a_1,\;\; (a_2 \otimes b_1) \oplus b_2\bigr).$$
///
/// Enables contracting arbitrarily deep right-skewed AST spines (`a + (b + (c + ...))`,
/// `a * (b + (c * ...))`, or long linear statement blocks) in **$O(\log N)$ parallel prefix
/// depth** via [`ComputeBackend`].
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct AffineSemiringEndo<S> {
    pub mul: S,
    pub add: S,
}

impl<S: Semiring> Default for AffineSemiringEndo<S> {
    #[inline]
    fn default() -> Self {
        Self::identity_endo()
    }
}

impl<S: Semiring> AffineSemiringEndo<S> {
    #[inline]
    pub fn new(mul: S, add: S) -> Self {
        Self { mul, add }
    }

    /// Identity context $x \mapsto \mathbf{1} \otimes x \oplus \mathbf{0} = x$.
    #[inline]
    pub fn identity_endo() -> Self {
        Self {
            mul: S::one(),
            add: S::zero(),
        }
    }

    /// Pure additive context $x \mapsto \mathbf{1} \otimes x \oplus b = x \oplus b$.
    #[inline]
    pub fn add_context(add: S) -> Self {
        Self {
            mul: S::one(),
            add,
        }
    }

    /// Pure left-multiplicative context $x \mapsto a \otimes x \oplus \mathbf{0} = a \otimes x$.
    #[inline]
    pub fn mul_context(mul: S) -> Self {
        Self {
            mul,
            add: S::zero(),
        }
    }

    /// Constant context $x \mapsto \mathbf{0} \otimes x \oplus c = c$.
    #[inline]
    pub fn constant_context(val: S) -> Self {
        Self {
            mul: S::zero(),
            add: val,
        }
    }

    /// Evaluate $F(x) = \text{mul} \otimes x \oplus \text{add}$.
    #[inline]
    pub fn apply(&self, x: &S) -> S {
        self.mul.mul(x).add(&self.add)
    }

    /// Diagram-order composition (`self` inner first, `other` outer second):
    /// `(self ⊗ other).apply(x) == other.apply(self.apply(x))`.
    #[inline]
    pub fn compose_diagram(&self, other: &Self) -> Self {
        Self {
            mul: other.mul.mul(&self.mul),
            add: other.mul.mul(&self.add).add(&other.add),
        }
    }
}

impl<S> Monoid for AffineSemiringEndo<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
{
    #[inline]
    fn identity() -> Self {
        Self::identity_endo()
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        self.compose_diagram(other)
    }
}

impl CopyMonoid for AffineSemiringEndo< crate::KnownBitsEndo64 > {
    const IDENTITY: Self = Self {
        mul: crate::KnownBitsEndo64::ONE,
        add: crate::KnownBitsEndo64::ZERO,
    };
}

impl CopyMonoid for AffineSemiringEndo< crate::ConstAffineEndo > {
    const IDENTITY: Self = Self {
        mul: crate::ConstAffineEndo::ONE,
        add: crate::ConstAffineEndo::ZERO,
    };
}

/// Two-sided (bilinear) Morita context transformer over a **non-commutative** `S: Semiring`:
/// $$H(x) \;=\; \text{left\_mul} \otimes x \otimes \text{right\_mul} \;\oplus\; \text{add}.$$
///
/// Handles left-skewed (`((x ⊗ r_2) ⊗ r_1)`) and zig-zag caterpillar spines over non-commutative
/// semirings without losing exact left/right operand ordering!
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct BilinearSemiringEndo<S> {
    pub left_mul: S,
    pub right_mul: S,
    pub add: S,
}

impl<S: Semiring> BilinearSemiringEndo<S> {
    #[inline]
    pub fn identity_endo() -> Self {
        Self {
            left_mul: S::one(),
            right_mul: S::one(),
            add: S::zero(),
        }
    }

    #[inline]
    pub fn apply(&self, x: &S) -> S {
        self.left_mul.mul(x).mul(&self.right_mul).add(&self.add)
    }

    /// Diagram-order composition (`self` inner first, `other` outer second):
    /// `(self ⊗ other).apply(x) == other.apply(self.apply(x))`.
    #[inline]
    pub fn compose_diagram(&self, other: &Self) -> Self {
        Self {
            left_mul: other.left_mul.mul(&self.left_mul),
            right_mul: self.right_mul.mul(&other.right_mul),
            add: other
                .left_mul
                .mul(&self.add)
                .mul(&other.right_mul)
                .add(&other.add),
        }
    }
}

impl<S> Monoid for BilinearSemiringEndo<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
{
    #[inline]
    fn identity() -> Self {
        Self::identity_endo()
    }

    #[inline]
    fn combine(&self, other: &Self) -> Self {
        self.compose_diagram(other)
    }
}

/// AST operation label for algebraic expression-tree contraction over [`FlatForest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SemiringTreeOp<S> {
    /// Leaf constant `s ∈ S`.
    Leaf(S),
    /// Semiring sum `c_0 ⊕ c_1 ⊕ ... ⊕ c_{k-1}` (`S::zero()` when 0 children).
    Add,
    /// Semiring sequential product `c_0 ⊗ c_1 ⊗ ... ⊗ c_{k-1}` (`S::one()` when 0 children).
    Mul,
    /// Unary affine transformer `x -> mul ⊗ x ⊕ add` applied to child sum.
    Affine { mul: S, add: S },
}

/// Contract a pure top-down linear spine `[outer_0, outer_1, ..., inner_{K-1}]` of
/// [`AffineSemiringEndo<S>`] transformers around `leaf_val` in **one single $O(\log K)$ parallel
/// inclusive scan** via [`ComputeBackend`], returning all `K + 1` node values
/// `[val_root_0, val_1, ..., val_{K-1}, leaf_val]`.
pub fn contract_affine_spine<S, B>(
    spine_top_down: &[AffineSemiringEndo<S>],
    leaf_val: &S,
    backend: &B,
) -> Vec<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
    B: ComputeBackend,
{
    let k = spine_top_down.len();
    if k == 0 {
        return vec![leaf_val.clone()];
    }
    // Reverse into bottom-up diagram order `[inner_{K-1}, ..., outer_0]` and run ONE parallel scan!
    let bottom_up: Vec<AffineSemiringEndo<S>> =
        backend.parallel_map(k, |i| spine_top_down[k - 1 - i].clone());
    let scanned = backend.inclusive_scan(&bottom_up);
    let mut out = backend.parallel_map(k, |idx| scanned[k - 1 - idx].apply(leaf_val));
    out.push(leaf_val.clone());
    out
}

/// Evaluate every node of an arbitrary [`FlatForest`] semiring expression tree (`ops.len() == N`)
/// in $O(\log N)$ Heavy-Light spine-contraction waves of parallel segmented prefix scans via
/// [`ComputeBackend`] (Morita et al. *PLDI 2007* + Sleator-Tarjan Heavy-Light Decomposition):
///
/// - **Zero recursion**: safely contracts 10,000+ or 100,000+ deep right-skewed, left-skewed, or
///   zig-zag AST spines without stack overflow.
/// - Dispatches [`AffineSemiringEndo<S>`] directly through [`ComputeBackend::segmented_inclusive_scan`]
///   whenever right-multipliers are trivial (all right-skewed spines, `Add`/`Affine` spines, etc.),
///   and [`BilinearSemiringEndo<S>`] when non-commutative left-skewed `Mul` contexts occur.
pub fn linear_spine_tree_contraction<S, B>(
    forest: &FlatForest,
    ops: &[SemiringTreeOp<S>],
    backend: &B,
) -> Vec<S>
where
    S: Semiring + core::fmt::Debug + Send + Sync,
    B: ComputeBackend,
{
    let n = forest.num_nodes();
    assert_eq!(
        ops.len(),
        n,
        "linear_spine_tree_contraction: ops length must equal forest.num_nodes()"
    );
    if n == 0 {
        return Vec::new();
    }

    // Step 1: Stackless O(N) Heavy-Light Decomposition + light-height wave ranking (`<= log2(N)`).
    let mut heavy_child = vec![NO_PARENT; n];
    let mut heavy_pos_in_kids = vec![0usize; n];
    let mut wave_rank = vec![0u32; n];
    let mut max_wave = 0u32;

    for i in (0..n).rev() {
        let kids = forest.children_of(i);
        if kids.is_empty() || matches!(ops[i], SemiringTreeOp::Leaf(_)) {
            heavy_child[i] = NO_PARENT;
            wave_rank[i] = 0;
            continue;
        }

        // Tie-break `>=` toward rightmost child so right-skewed spines `a + (b + (c + d))` form
        // one unbroken heavy chain all the way down to `d`.
        let mut best_pos = 0usize;
        let mut best_sz = 0u32;
        for (pos, &c) in kids.iter().enumerate() {
            let sz = forest.subtree_size[c as usize];
            if sz >= best_sz {
                best_sz = sz;
                best_pos = pos;
            }
        }

        let hc = kids[best_pos] as usize;
        heavy_child[i] = hc as u32;
        heavy_pos_in_kids[i] = best_pos;

        // Wave 0 is reserved strictly for 0-child / `Leaf` base nodes (`heavy_child == NO_PARENT`),
        // so every internal spine node has `wave_rank >= 1` (including unary chains above leaves!).
        let mut r = wave_rank[hc].max(1);
        for (pos, &c) in kids.iter().enumerate() {
            if pos != best_pos {
                let lw = wave_rank[c as usize] + 1;
                if lw > r {
                    r = lw;
                }
            }
        }
        wave_rank[i] = r;
        if r > max_wave {
            max_wave = r;
        }
    }

    // Bucket nodes by `wave_rank` (`0..=max_wave`).
    let num_waves = (max_wave as usize) + 1;
    let mut wave_buckets: Vec<Vec<usize>> = vec![Vec::new(); num_waves];
    for (i, &r) in wave_rank.iter().enumerate() {
        wave_buckets[r as usize].push(i);
    }

    let mut vals: Vec<Option<S>> = (0..n).map(|_| None).collect();

    // Step 2: Wave 0 — parallel evaluation of all leaves & 0-arity operators.
    if !wave_buckets[0].is_empty() {
        let w0 = &wave_buckets[0];
        let w0_vals: Vec<S> = backend.parallel_map(w0.len(), |idx| {
            let u = w0[idx];
            match &ops[u] {
                SemiringTreeOp::Leaf(s) => s.clone(),
                SemiringTreeOp::Add => S::zero(),
                SemiringTreeOp::Mul => S::one(),
                SemiringTreeOp::Affine { add, .. } => add.clone(),
            }
        });
        for (&u, v) in w0.iter().zip(w0_vals) {
            vals[u] = Some(v);
        }
    }

    // Step 3: Waves `1..=max_wave` — extract disjoint heavy spines, reverse each into bottom-up
    // diagram order, and contract all spines in the wave via ONE `segmented_inclusive_scan`!
    for w_nodes in wave_buckets.iter().skip(1) {
        if w_nodes.is_empty() {
            continue;
        }
        let r = wave_rank[w_nodes[0]];

        // Identify chain heads in `V_r`: `u` is a head iff `parent[u]` is not in `V_r` or `u` is
        // not the heavy child of `parent[u]`.
        let mut flat_nodes_bottom_up: Vec<usize> = Vec::with_capacity(w_nodes.len());
        let mut flat_heads: Vec<bool> = Vec::with_capacity(w_nodes.len());
        let mut flat_base_idx: Vec<usize> = Vec::with_capacity(w_nodes.len());
        let mut chain_scratch: Vec<usize> = Vec::new();

        for &u in w_nodes {
            let p = forest.parent[u];
            let is_continuation =
                p != NO_PARENT && wave_rank[p as usize] == r && heavy_child[p as usize] == u as u32;
            if is_continuation {
                continue;
            }

            chain_scratch.clear();
            let mut cur = u;
            loop {
                chain_scratch.push(cur);
                let hc = heavy_child[cur] as usize;
                if wave_rank[hc] == r {
                    cur = hc;
                } else {
                    // `hc` was already finalized in a strictly earlier wave `< r`!
                    let base_node = hc;
                    for (offset, &node_id) in chain_scratch.iter().rev().enumerate() {
                        flat_nodes_bottom_up.push(node_id);
                        flat_heads.push(offset == 0);
                        flat_base_idx.push(base_node);
                    }
                    break;
                }
            }
        }

        debug_assert_eq!(flat_nodes_bottom_up.len(), w_nodes.len());

        // Check whether any node in this wave requires a non-identity right-multiplier
        // (`Mul` with at least one light sibling to the RIGHT of `heavy_child`).
        let needs_right_mul = flat_nodes_bottom_up.iter().any(|&u| {
            matches!(ops[u], SemiringTreeOp::Mul)
                && (heavy_pos_in_kids[u] + 1) < forest.children_of(u).len()
        });

        let frozen_vals: &[Option<S>] = &vals;
        let wave_results: Vec<S> = if !needs_right_mul {
            // Fast path: 1-sided Morita `AffineSemiringEndo<S>` (`x -> mul ⊗ x ⊕ add`)!
            let endos: Vec<AffineSemiringEndo<S>> =
                backend.parallel_map(flat_nodes_bottom_up.len(), |k| {
                    let u = flat_nodes_bottom_up[k];
                    let kids = forest.children_of(u);
                    let hp = heavy_pos_in_kids[u];
                    match &ops[u] {
                        SemiringTreeOp::Add => {
                            let mut sum_light = S::zero();
                            for (pos, &c) in kids.iter().enumerate() {
                                if pos != hp {
                                    let cv = frozen_vals[c as usize]
                                        .as_ref()
                                        .expect("light child finalized in earlier wave");
                                    sum_light = sum_light.add(cv);
                                }
                            }
                            AffineSemiringEndo::add_context(sum_light)
                        }
                        SemiringTreeOp::Mul => {
                            // `hp == kids.len() - 1`, so all light siblings lie to the LEFT of `hc`.
                            let mut left_prod = S::one();
                            for &c in &kids[..hp] {
                                let cv = frozen_vals[c as usize]
                                    .as_ref()
                                    .expect("light child finalized in earlier wave");
                                left_prod = left_prod.mul(cv);
                            }
                            AffineSemiringEndo::mul_context(left_prod)
                        }
                        SemiringTreeOp::Affine { mul, add } => {
                            let mut sum_light = S::zero();
                            for (pos, &c) in kids.iter().enumerate() {
                                if pos != hp {
                                    let cv = frozen_vals[c as usize]
                                        .as_ref()
                                        .expect("light child finalized in earlier wave");
                                    sum_light = sum_light.add(cv);
                                }
                            }
                            AffineSemiringEndo::new(mul.clone(), mul.mul(&sum_light).add(add))
                        }
                        SemiringTreeOp::Leaf(s) => AffineSemiringEndo::constant_context(s.clone()),
                    }
                });

            let scanned = backend.segmented_inclusive_scan(&endos, &flat_heads);
            backend.parallel_map(scanned.len(), |k| {
                let base_val = frozen_vals[flat_base_idx[k]]
                    .as_ref()
                    .expect("chain base finalized in earlier wave");
                scanned[k].apply(base_val)
            })
        } else {
            // General non-commutative path: `BilinearSemiringEndo<S>` (`x -> l ⊗ x ⊗ r ⊕ b`)!
            let endos: Vec<BilinearSemiringEndo<S>> =
                backend.parallel_map(flat_nodes_bottom_up.len(), |k| {
                    let u = flat_nodes_bottom_up[k];
                    let kids = forest.children_of(u);
                    let hp = heavy_pos_in_kids[u];
                    match &ops[u] {
                        SemiringTreeOp::Add => {
                            let mut sum_light = S::zero();
                            for (pos, &c) in kids.iter().enumerate() {
                                if pos != hp {
                                    let cv = frozen_vals[c as usize]
                                        .as_ref()
                                        .expect("light child finalized in earlier wave");
                                    sum_light = sum_light.add(cv);
                                }
                            }
                            BilinearSemiringEndo {
                                left_mul: S::one(),
                                right_mul: S::one(),
                                add: sum_light,
                            }
                        }
                        SemiringTreeOp::Mul => {
                            let mut left_prod = S::one();
                            for &c in &kids[..hp] {
                                let cv = frozen_vals[c as usize]
                                    .as_ref()
                                    .expect("light child finalized in earlier wave");
                                left_prod = left_prod.mul(cv);
                            }
                            let mut right_prod = S::one();
                            for &c in &kids[(hp + 1)..] {
                                let cv = frozen_vals[c as usize]
                                    .as_ref()
                                    .expect("light child finalized in earlier wave");
                                right_prod = right_prod.mul(cv);
                            }
                            BilinearSemiringEndo {
                                left_mul: left_prod,
                                right_mul: right_prod,
                                add: S::zero(),
                            }
                        }
                        SemiringTreeOp::Affine { mul, add } => {
                            let mut sum_light = S::zero();
                            for (pos, &c) in kids.iter().enumerate() {
                                if pos != hp {
                                    let cv = frozen_vals[c as usize]
                                        .as_ref()
                                        .expect("light child finalized in earlier wave");
                                    sum_light = sum_light.add(cv);
                                }
                            }
                            BilinearSemiringEndo {
                                left_mul: mul.clone(),
                                right_mul: S::one(),
                                add: mul.mul(&sum_light).add(add),
                            }
                        }
                        SemiringTreeOp::Leaf(s) => BilinearSemiringEndo {
                            left_mul: S::zero(),
                            right_mul: S::zero(),
                            add: s.clone(),
                        },
                    }
                });

            let scanned = backend.segmented_inclusive_scan(&endos, &flat_heads);
            backend.parallel_map(scanned.len(), |k| {
                let base_val = frozen_vals[flat_base_idx[k]]
                    .as_ref()
                    .expect("chain base finalized in earlier wave");
                scanned[k].apply(base_val)
            })
        };

        for (&u, v) in flat_nodes_bottom_up.iter().zip(wave_results) {
            vals[u] = Some(v);
        }
    }

    vals.into_iter()
        .map(|slot| slot.expect("every tree node contracted"))
        .collect()
}
