#![forbid(unsafe_code)]
//! Exact analytical interventional marginalisation and fast batch evaluation
//! for axis-aligned decision-tree ensembles (LightGBM, XGBoost, sklearn RF/GBR/ET).
//!
//! For any additive tree ensemble $f(x) = b_0 + \sum_{b=1}^{B} f_b(x)$ whose
//! leaves define axis-aligned hyper-rectangles $R_\ell = R_\ell^{\mathrm{fix}}
//! \times R_\ell^{\mathrm{res}}$, the exact empirical Pearl back-door expectation
//! over a weather pool $S = \{w_1, \dots, w_M\}$ with weights $\omega_j$ is:
//!
//! $$\mathbb{E}_{w \sim S}[f_b(x_i^{\mathrm{fix}}, w)]
//!   = \sum_{\ell} v_\ell \,\mathbf{1}[x_i^{\mathrm{fix}} \in R_\ell^{\mathrm{fix}}]
//!     \underbrace{\sum_{j=1}^{M} \omega_j \,\mathbf{1}[w_j \in R_\ell^{\mathrm{res}}]}_{p_\ell(S)}.$$
//!
//! Computing $p_\ell(S)$ once per tree with pure-fixed subtree pruning, then
//! bottom-up collapsing pure-resampled subtrees into scalar constants, delivers
//! exact $n_{\mathrm{samples}} = \infty$ interventional normalisation, rolling-window
//! normalisation, Shapley/sequential decomposition, and partial dependence with
//! zero Monte Carlo variance and 50x–300x speedup over DataFrame resampling.

use std::collections::HashMap;

use rayon::prelude::*;

/// Non-owning view of a flat, contiguous decision-tree ensemble.
#[derive(Clone, Copy)]
pub struct TreeEnsemble<'a> {
    pub left: &'a [i32],
    pub right: &'a [i32],
    pub feature: &'a [i32],
    pub threshold: &'a [f64],
    pub default_left: &'a [u8],
    /// Non-zero bitmask means categorical `==` split over integer codes 0..63; 0 means numeric `<=`.
    pub cat_mask: &'a [u64],
    pub value: &'a [f64],
    pub tree_roots: &'a [usize],
    pub tree_ends: &'a [usize],
    pub base_offset: f64,
    pub n_features: usize,
}

impl<'a> TreeEnsemble<'a> {
    pub fn validate(&self) -> Result<(), String> {
        let n = self.left.len();
        if self.right.len() != n
            || self.feature.len() != n
            || self.threshold.len() != n
            || self.default_left.len() != n
            || self.cat_mask.len() != n
            || self.value.len() != n
        {
            return Err("tree node arrays must have equal length".to_string());
        }
        if self.tree_roots.len() != self.tree_ends.len() {
            return Err("tree_roots and tree_ends must have equal length".to_string());
        }
        for (&r, &e) in self.tree_roots.iter().zip(self.tree_ends.iter()) {
            if r >= e || e > n {
                return Err(format!("invalid tree span [{r}, {e}) for {n} nodes"));
            }
        }
        for i in 0..n {
            let l = self.left[i];
            let r = self.right[i];
            if l >= 0 {
                if r < 0 || (l as usize) >= n || (r as usize) >= n {
                    return Err(format!("invalid child indices ({l}, {r}) at node {i}"));
                }
                let f = self.feature[i];
                if f < 0 || (f as usize) >= self.n_features {
                    return Err(format!("feature index {f} out of range 0..{}", self.n_features));
                }
            }
        }
        Ok(())
    }

    #[inline]
    fn go_left(&self, node: usize, val: f64) -> bool {
        let cm = self.cat_mask[node];
        if cm != 0 {
            if val.is_nan() || val < 0.0 {
                return self.default_left[node] != 0;
            }
            let code = val as u64;
            return code < 64 && ((cm >> code) & 1) != 0;
        }
        if val.is_nan() {
            self.default_left[node] != 0
        } else {
            val <= self.threshold[node]
        }
    }

    /// Evaluate a single tree on one feature row.
    #[inline]
    fn eval_tree(&self, root: usize, row: &[f64]) -> f64 {
        let mut u = root;
        loop {
            let l = self.left[u];
            if l < 0 {
                return self.value[u];
            }
            let f = self.feature[u] as usize;
            u = if self.go_left(u, row[f]) {
                l as usize
            } else {
                self.right[u] as usize
            };
        }
    }

    /// Evaluate one tree on fixed row `x_row` with resampled columns taken from `w_row`.
    #[inline]
    fn eval_tree_mixed(&self, root: usize, x_row: &[f64], w_row: &[f64], is_res: &[u8]) -> f64 {
        let mut u = root;
        loop {
            let l = self.left[u];
            if l < 0 {
                return self.value[u];
            }
            let f = self.feature[u] as usize;
            let val = if is_res[f] != 0 { w_row[f] } else { x_row[f] };
            u = if self.go_left(u, val) {
                l as usize
            } else {
                self.right[u] as usize
            };
        }
    }
}

/// Post-order node traversal for a single tree rooted at `root`.
fn tree_postorder(ens: &TreeEnsemble<'_>, root: usize, cap: usize) -> Vec<usize> {
    let mut order = Vec::with_capacity(cap);
    let mut stack = Vec::with_capacity(64);
    stack.push(root);
    while let Some(u) = stack.pop() {
        order.push(u);
        let l = ens.left[u];
        if l >= 0 {
            stack.push(l as usize);
            stack.push(ens.right[u] as usize);
        }
    }
    order.reverse();
    order
}

/// Compact pre-marginalised tree ready for fast evaluation across `X_fixed`.
struct CollapsedTree {
    /// Local node indices (0 = root). `left[u] < 0` denotes a collapsed leaf.
    left: Vec<i32>,
    right: Vec<i32>,
    /// Feature index if fixed split (`>= 0`), or `-1` if resampled split (sum both children).
    feature: Vec<i32>,
    threshold: Vec<f64>,
    default_left: Vec<u8>,
    cat_mask: Vec<u64>,
    value: Vec<f64>,
}

impl CollapsedTree {
    #[inline]
    fn eval_with_stack(&self, row: &[f64], stack: &mut Vec<usize>) -> f64 {
        stack.clear();
        stack.push(0);
        let mut acc = 0.0f64;
        while let Some(u) = stack.pop() {
            let l = self.left[u];
            if l < 0 {
                acc += self.value[u];
                continue;
            }
            let f = self.feature[u];
            if f >= 0 {
                let v = row[f as usize];
                let cm = self.cat_mask[u];
                let go_l = if cm != 0 {
                    if v.is_nan() || v < 0.0 {
                        self.default_left[u] != 0
                    } else {
                        let code = v as u64;
                        code < 64 && ((cm >> code) & 1) != 0
                    }
                } else if v.is_nan() {
                    self.default_left[u] != 0
                } else {
                    v <= self.threshold[u]
                };
                stack.push(if go_l {
                    l as usize
                } else {
                    self.right[u] as usize
                });
            } else {
                // Resampled split with fixed descendants on at least one branch: sum both.
                stack.push(l as usize);
                stack.push(self.right[u] as usize);
            }
        }
        acc
    }
}

/// Build either a collapsed scalar constant or a compact `CollapsedTree` for tree `b`.
fn marginalise_one_tree(
    ens: &TreeEnsemble<'_>,
    root: usize,
    end: usize,
    w_pool: &[f64],
    n_pool: usize,
    pool_weights: Option<&[f64]>,
    is_res: &[u8],
) -> (f64, Option<CollapsedTree>) {
    let n_local = end - root;
    let post = tree_postorder(ens, root, n_local);

    let mut has_res = vec![false; n_local];
    let mut has_fix = vec![false; n_local];
    for &u in &post {
        let lu = u - root;
        let l = ens.left[u];
        if l >= 0 {
            let ll = (l as usize) - root;
            let lr = (ens.right[u] as usize) - root;
            let f_res = is_res[ens.feature[u] as usize] != 0;
            has_res[lu] = f_res || has_res[ll] || has_res[lr];
            has_fix[lu] = (!f_res) || has_fix[ll] || has_fix[lr];
        }
    }

    // Step 1: exact pool probabilities per node/leaf (pruning pure-fixed subtrees).
    let mut node_prob = vec![0.0f64; n_local];
    if !has_res[0] {
        // Pure-fixed tree: every leaf has resampled occupancy = 1.0.
        node_prob[0] = 1.0;
    } else {
        let nf = ens.n_features;
        let uniform_w = 1.0 / (n_pool as f64);
        let mut stack: Vec<usize> = Vec::with_capacity(128);
        for j in 0..n_pool {
            let w_row = &w_pool[j * nf..(j + 1) * nf];
            let weight = match pool_weights {
                Some(ws) => ws[j],
                None => uniform_w,
            };
            if weight == 0.0 {
                continue;
            }
            stack.clear();
            stack.push(root);
            while let Some(u) = stack.pop() {
                let lu = u - root;
                let l = ens.left[u];
                if l < 0 || !has_res[lu] {
                    node_prob[lu] += weight;
                    continue;
                }
                let f = ens.feature[u] as usize;
                if is_res[f] != 0 {
                    let next = if ens.go_left(u, w_row[f]) {
                        l as usize
                    } else {
                        ens.right[u] as usize
                    };
                    stack.push(next);
                } else {
                    stack.push(l as usize);
                    stack.push(ens.right[u] as usize);
                }
            }
        }
    }

    // Propagate accumulated probability at pure-fixed subtree roots downward to leaves.
    for &u in post.iter().rev() {
        let lu = u - root;
        let p = node_prob[lu];
        if p != 0.0 {
            let l = ens.left[u];
            if l >= 0 {
                let ll = (l as usize) - root;
                let lr = (ens.right[u] as usize) - root;
                node_prob[ll] += p;
                node_prob[lr] += p;
            }
        }
    }

    // Step 2: bottom-up collapse of pure-resampled subtrees into scalar constants.
    let mut sub_val = vec![0.0f64; n_local];
    for &u in &post {
        let lu = u - root;
        let l = ens.left[u];
        if l < 0 {
            sub_val[lu] = ens.value[u] * node_prob[lu];
        } else if !has_fix[lu] {
            let ll = (l as usize) - root;
            let lr = (ens.right[u] as usize) - root;
            sub_val[lu] = sub_val[ll] + sub_val[lr];
        }
    }

    if !has_fix[0] {
        // Entire tree collapsed into a single scalar constant.
        return (sub_val[0], None);
    }

    // Emit compact active tree (omitting collapsed pure-resampled subtrees).
    let mut ct = CollapsedTree {
        left: Vec::with_capacity(n_local),
        right: Vec::with_capacity(n_local),
        feature: Vec::with_capacity(n_local),
        threshold: Vec::with_capacity(n_local),
        default_left: Vec::with_capacity(n_local),
        cat_mask: Vec::with_capacity(n_local),
        value: Vec::with_capacity(n_local),
    };

    // Iterative pre-order emission avoids OS stack overflow on arbitrary-depth trees.
    let mut emit_stack: Vec<(usize, usize, bool)> = Vec::with_capacity(128);
    emit_stack.push((root, usize::MAX, false));
    while let Some((u, parent_idx, is_right)) = emit_stack.pop() {
        let lu = u - root;
        let idx = ct.left.len() as i32;
        if parent_idx != usize::MAX {
            if is_right {
                ct.right[parent_idx] = idx;
            } else {
                ct.left[parent_idx] = idx;
            }
        }
        let l = ens.left[u];
        if l < 0 || !has_fix[lu] {
            ct.left.push(-1);
            ct.right.push(-1);
            ct.feature.push(-1);
            ct.threshold.push(0.0);
            ct.default_left.push(0);
            ct.cat_mask.push(0);
            ct.value.push(sub_val[lu]);
            continue;
        }
        let f = ens.feature[u] as usize;
        let feat_code = if is_res[f] != 0 { -1 } else { f as i32 };
        ct.left.push(0);
        ct.right.push(0);
        ct.feature.push(feat_code);
        ct.threshold.push(ens.threshold[u]);
        ct.default_left.push(ens.default_left[u]);
        ct.cat_mask.push(ens.cat_mask[u]);
        ct.value.push(0.0);
        emit_stack.push((ens.right[u] as usize, idx as usize, true));
        emit_stack.push((l as usize, idx as usize, false));
    }
    (0.0, Some(ct))
}

/// Exact analytical Pearl back-door expectation over empirical pool `w_pool`.
pub fn exact_tree_normalise(
    ens: &TreeEnsemble<'_>,
    x_fixed: &[f64],
    n_rows: usize,
    w_pool: &[f64],
    n_pool: usize,
    is_res: &[u8],
    pool_weights: Option<&[f64]>,
) -> Result<Vec<f64>, String> {
    ens.validate()?;
    let nf = ens.n_features;
    if is_res.len() != nf {
        return Err("is_resampled length must equal n_features".to_string());
    }
    if x_fixed.len() != n_rows * nf || w_pool.len() != n_pool * nf {
        return Err("input matrix shape mismatch".to_string());
    }
    if n_pool == 0 {
        return Err("weather pool must be non-empty".to_string());
    }
    if let Some(ws) = pool_weights {
        if ws.len() != n_pool {
            return Err("pool_weights length must match n_pool".to_string());
        }
        if ws.iter().any(|&w| !w.is_finite() || w < 0.0)
            || (ws.iter().sum::<f64>() - 1.0).abs() > 1e-10
        {
            return Err("pool_weights must be finite, nonnegative and sum to one".to_string());
        }
    }

    let n_trees = ens.tree_roots.len();
    let per_tree: Vec<(f64, Option<CollapsedTree>)> = (0..n_trees)
        .into_par_iter()
        .map(|b| {
            marginalise_one_tree(
                ens,
                ens.tree_roots[b],
                ens.tree_ends[b],
                w_pool,
                n_pool,
                pool_weights,
                is_res,
            )
        })
        .collect();

    let mut const_bias = ens.base_offset;
    let mut active: Vec<CollapsedTree> = Vec::with_capacity(n_trees);
    for (c, maybe_tree) in per_tree {
        const_bias += c;
        if let Some(t) = maybe_tree {
            active.push(t);
        }
    }

    if active.is_empty() {
        return Ok(vec![const_bias; n_rows]);
    }

    let mut out = vec![0.0f64; n_rows];
    out.par_iter_mut().enumerate().for_each_init(
        || Vec::with_capacity(128),
        |stack, (i, slot)| {
            let row = &x_fixed[i * nf..(i + 1) * nf];
            let mut s = const_bias;
            for t in &active {
                s += t.eval_with_stack(row, stack);
            }
            *slot = s;
        },
    );
    Ok(out)
}

/// Exact analytical interventional expectation for multiple resampled-feature masks
/// (powers sequential and Shapley decomposition in one Rust call).
///
/// Bit-identical to calling [`exact_tree_normalise`] once per mask, with the
/// work shared across masks: a tree reads only the flags of the features it
/// splits on, so masks that agree on those features give it the same collapsed
/// tree and constant. Each tree is marginalised once per distinct restriction
/// (for 2^8 Shapley coalitions on a typical LightGBM model, about a third of
/// the tree-mask pairs), every row evaluates each collapsed tree once, and the
/// values are added to every mask that shares it. Per mask the additions keep
/// the single-mask order (constants in tree order, then active trees in tree
/// order), so the sums carry the same bits.
pub fn exact_tree_normalise_multi(
    ens: &TreeEnsemble<'_>,
    x_fixed: &[f64],
    n_rows: usize,
    w_pool: &[f64],
    n_pool: usize,
    masks: &[u8],
    n_masks: usize,
) -> Result<Vec<f64>, String> {
    ens.validate()?;
    let nf = ens.n_features;
    if masks.len() != n_masks * nf {
        return Err("masks shape mismatch".to_string());
    }
    if x_fixed.len() != n_rows * nf || w_pool.len() != n_pool * nf {
        return Err("input matrix shape mismatch".to_string());
    }
    if n_pool == 0 {
        return Err("weather pool must be non-empty".to_string());
    }
    if n_masks == 0 {
        return Ok(Vec::new());
    }
    let n_trees = ens.tree_roots.len();

    /// Distinct restrictions of the masks to one tree's split features.
    struct TreePlan {
        /// Index of each mask's restriction.
        key_of_mask: Vec<u32>,
        /// A mask carrying each restriction (its full flags serve the tree).
        rep_mask: Vec<usize>,
        /// Masks sharing each restriction.
        masks_of_key: Vec<Vec<u32>>,
    }
    let plans: Vec<TreePlan> = (0..n_trees)
        .into_par_iter()
        .map(|b| {
            let (r, e) = (ens.tree_roots[b], ens.tree_ends[b]);
            let mut feats: Vec<usize> = (r..e)
                .filter(|&u| ens.left[u] >= 0)
                .map(|u| ens.feature[u] as usize)
                .collect();
            feats.sort_unstable();
            feats.dedup();
            let mut ids: HashMap<Vec<u8>, u32> = HashMap::new();
            let mut plan = TreePlan {
                key_of_mask: Vec::with_capacity(n_masks),
                rep_mask: Vec::new(),
                masks_of_key: Vec::new(),
            };
            for m in 0..n_masks {
                let mask = &masks[m * nf..(m + 1) * nf];
                let key: Vec<u8> = feats.iter().map(|&f| u8::from(mask[f] != 0)).collect();
                let next = ids.len() as u32;
                let id = *ids.entry(key).or_insert(next);
                if id == next {
                    plan.rep_mask.push(m);
                    plan.masks_of_key.push(Vec::new());
                }
                plan.key_of_mask.push(id);
                plan.masks_of_key[id as usize].push(m as u32);
            }
            plan
        })
        .collect();

    // Marginalise every (tree, restriction) pair once.
    let mut key_offset = Vec::with_capacity(n_trees + 1);
    key_offset.push(0usize);
    for plan in &plans {
        key_offset.push(key_offset.last().unwrap() + plan.rep_mask.len());
    }
    let tasks: Vec<(usize, usize)> = plans
        .iter()
        .enumerate()
        .flat_map(|(b, plan)| plan.rep_mask.iter().map(move |&m| (b, m)))
        .collect();
    let collapsed: Vec<(f64, Option<CollapsedTree>)> = tasks
        .par_iter()
        .map(|&(b, m)| {
            marginalise_one_tree(
                ens,
                ens.tree_roots[b],
                ens.tree_ends[b],
                w_pool,
                n_pool,
                None,
                &masks[m * nf..(m + 1) * nf],
            )
        })
        .collect();

    // Per-mask constant, accumulated in tree order exactly as the single-mask path.
    let mut const_bias = vec![ens.base_offset; n_masks];
    for (b, plan) in plans.iter().enumerate() {
        for (m, cb) in const_bias.iter_mut().enumerate() {
            *cb += collapsed[key_offset[b] + plan.key_of_mask[m] as usize].0;
        }
    }

    // Row-major (n_rows x n_masks) so each row block owns a contiguous slice.
    const ROWS_PER_TASK: usize = 64;
    let mut by_row = vec![0.0f64; n_rows * n_masks];
    by_row
        .par_chunks_mut(ROWS_PER_TASK * n_masks)
        .enumerate()
        .for_each_init(
            || Vec::with_capacity(128),
            |stack, (blk, out_blk)| {
                let i0 = blk * ROWS_PER_TASK;
                for (di, out_row) in out_blk.chunks_mut(n_masks).enumerate() {
                    let i = i0 + di;
                    let row = &x_fixed[i * nf..(i + 1) * nf];
                    out_row.copy_from_slice(&const_bias);
                    for (b, plan) in plans.iter().enumerate() {
                        for (key, members) in plan.masks_of_key.iter().enumerate() {
                            if let Some(t) = &collapsed[key_offset[b] + key].1 {
                                let v = t.eval_with_stack(row, stack);
                                for &m in members {
                                    out_row[m as usize] += v;
                                }
                            }
                        }
                    }
                }
            },
        );

    let mut out = vec![0.0f64; n_masks * n_rows];
    out.par_chunks_mut(n_rows).enumerate().for_each(|(m, dst)| {
        for (i, slot) in dst.iter_mut().enumerate() {
            *slot = by_row[i * n_masks + m];
        }
    });
    Ok(out)
}

/// Exact analytical rolling-window expectation across `W` contiguous windows `[s_w, e_w)`
/// of a time-sorted weather pool `w_pool`, computed via elementary-interval binning so
/// the pool is scanned only ONCE across all windows.
pub fn exact_tree_rolling(
    ens: &TreeEnsemble<'_>,
    x_fixed: &[f64],
    n_rows: usize,
    w_pool: &[f64],
    n_pool: usize,
    is_res: &[u8],
    win_starts: &[usize],
    win_ends: &[usize],
) -> Result<Vec<f64>, String> {
    ens.validate()?;
    let nf = ens.n_features;
    let n_win = win_starts.len();
    if win_ends.len() != n_win {
        return Err("win_starts and win_ends must have equal length".to_string());
    }
    if is_res.len() != nf || x_fixed.len() != n_rows * nf || w_pool.len() != n_pool * nf {
        return Err("input matrix shape mismatch".to_string());
    }
    if n_win == 0 {
        return Ok(Vec::new());
    }
    for w in 0..n_win {
        if win_starts[w] >= win_ends[w] || win_ends[w] > n_pool {
            return Err(format!(
                "invalid window [{}, {}) for pool of {n_pool}",
                win_starts[w], win_ends[w]
            ));
        }
    }

    // Build sorted unique elementary interval boundaries over [0, n_pool].
    let mut bounds: Vec<usize> = Vec::with_capacity(2 * n_win + 2);
    bounds.push(0);
    bounds.push(n_pool);
    for w in 0..n_win {
        bounds.push(win_starts[w]);
        bounds.push(win_ends[w]);
    }
    bounds.sort_unstable();
    bounds.dedup();
    let n_bins = bounds.len() - 1;

    // Map each pool row j to its unique elementary bin id.
    let mut row_bin = vec![0usize; n_pool];
    for b in 0..n_bins {
        let lo = bounds[b];
        let hi = bounds[b + 1];
        for r in &mut row_bin[lo..hi] {
            *r = b;
        }
    }
    // Map each window w to [bin_lo[w], bin_hi[w]) and inverse window size.
    let win_bins: Vec<(usize, usize, f64)> = (0..n_win)
        .map(|w| {
            let blo = bounds.binary_search(&win_starts[w]).unwrap();
            let bhi = bounds.binary_search(&win_ends[w]).unwrap();
            let inv_len = 1.0 / ((win_ends[w] - win_starts[w]) as f64);
            (blo, bhi, inv_len)
        })
        .collect();

    struct RollingTree {
        left: Vec<i32>,
        right: Vec<i32>,
        feature: Vec<i32>,
        threshold: Vec<f64>,
        default_left: Vec<u8>,
        cat_mask: Vec<u64>,
        /// For each collapsed leaf index `k` (stored as `-1 - k` in `left`), slice of length `n_win`.
        leaf_win_vals: Vec<f64>,
    }

    let n_trees = ens.tree_roots.len();
    let per_tree: Vec<(Vec<f64>, Option<RollingTree>)> = (0..n_trees)
        .into_par_iter()
        .map(|b| {
            let root = ens.tree_roots[b];
            let end = ens.tree_ends[b];
            let n_local = end - root;
            let post = tree_postorder(ens, root, n_local);
            let mut has_res = vec![false; n_local];
            let mut has_fix = vec![false; n_local];
            for &u in &post {
                let lu = u - root;
                let l = ens.left[u];
                if l >= 0 {
                    let ll = (l as usize) - root;
                    let lr = (ens.right[u] as usize) - root;
                    let f_res = is_res[ens.feature[u] as usize] != 0;
                    has_res[lu] = f_res || has_res[ll] || has_res[lr];
                    has_fix[lu] = (!f_res) || has_fix[ll] || has_fix[lr];
                }
            }

            // Compute bin_counts[lu * n_bins + bin] in ONE pass over w_pool.
            let mut win_prob = vec![0.0f64; n_local * n_win];
            if !has_res[0] {
                win_prob[..n_win].fill(1.0);
            } else {
                let mut bin_counts = vec![0.0f64; n_local * n_bins];
                let mut stack: Vec<usize> = Vec::with_capacity(128);
                for j in 0..n_pool {
                    let bin = row_bin[j];
                    let w_row = &w_pool[j * nf..(j + 1) * nf];
                    stack.clear();
                    stack.push(root);
                    while let Some(u) = stack.pop() {
                        let lu = u - root;
                        let l = ens.left[u];
                        if l < 0 || !has_res[lu] {
                            bin_counts[lu * n_bins + bin] += 1.0;
                            continue;
                        }
                        let f = ens.feature[u] as usize;
                        if is_res[f] != 0 {
                            let next = if ens.go_left(u, w_row[f]) {
                                l as usize
                            } else {
                                ens.right[u] as usize
                            };
                            stack.push(next);
                        } else {
                            stack.push(l as usize);
                            stack.push(ens.right[u] as usize);
                        }
                    }
                }
                // Prefix sum bins -> exact per-window probabilities.
                let mut pref = vec![0.0f64; n_bins + 1];
                for lu in 0..n_local {
                    let row_bc = &bin_counts[lu * n_bins..(lu + 1) * n_bins];
                    let mut acc = 0.0f64;
                    pref[0] = 0.0;
                    for k in 0..n_bins {
                        acc += row_bc[k];
                        pref[k + 1] = acc;
                    }
                    if acc == 0.0 {
                        continue;
                    }
                    let wp = &mut win_prob[lu * n_win..(lu + 1) * n_win];
                    for (w, &(blo, bhi, inv_len)) in win_bins.iter().enumerate() {
                        wp[w] = (pref[bhi] - pref[blo]) * inv_len;
                    }
                }
            }

            // Propagate pure-fixed subtree root probabilities downward.
            for &u in post.iter().rev() {
                let lu = u - root;
                let l = ens.left[u];
                if l >= 0 {
                    let ll = (l as usize) - root;
                    let lr = (ens.right[u] as usize) - root;
                    for w in 0..n_win {
                        let p = win_prob[lu * n_win + w];
                        if p != 0.0 {
                            win_prob[ll * n_win + w] += p;
                            win_prob[lr * n_win + w] += p;
                        }
                    }
                }
            }

            // Bottom-up collapse of pure-resampled subtrees across all windows.
            let mut sub_val = vec![0.0f64; n_local * n_win];
            for &u in &post {
                let lu = u - root;
                let l = ens.left[u];
                if l < 0 {
                    let v = ens.value[u];
                    for w in 0..n_win {
                        sub_val[lu * n_win + w] = v * win_prob[lu * n_win + w];
                    }
                } else if !has_fix[lu] {
                    let ll = (l as usize) - root;
                    let lr = (ens.right[u] as usize) - root;
                    for w in 0..n_win {
                        sub_val[lu * n_win + w] =
                            sub_val[ll * n_win + w] + sub_val[lr * n_win + w];
                    }
                }
            }

            if !has_fix[0] {
                return (sub_val[0..n_win].to_vec(), None);
            }

            let mut rt = RollingTree {
                left: Vec::with_capacity(n_local),
                right: Vec::with_capacity(n_local),
                feature: Vec::with_capacity(n_local),
                threshold: Vec::with_capacity(n_local),
                default_left: Vec::with_capacity(n_local),
                cat_mask: Vec::with_capacity(n_local),
                leaf_win_vals: Vec::new(),
            };

            let mut emit_stack: Vec<(usize, usize, bool)> = Vec::with_capacity(128);
            emit_stack.push((root, usize::MAX, false));
            while let Some((u, parent_idx, is_right)) = emit_stack.pop() {
                let lu = u - root;
                let idx = rt.left.len() as i32;
                if parent_idx != usize::MAX {
                    if is_right {
                        rt.right[parent_idx] = idx;
                    } else {
                        rt.left[parent_idx] = idx;
                    }
                }
                let l = ens.left[u];
                if l < 0 || !has_fix[lu] {
                    let leaf_id = (rt.leaf_win_vals.len() / n_win) as i32;
                    rt.left.push(-1 - leaf_id);
                    rt.right.push(-1);
                    rt.feature.push(-1);
                    rt.threshold.push(0.0);
                    rt.default_left.push(0);
                    rt.cat_mask.push(0);
                    rt.leaf_win_vals
                        .extend_from_slice(&sub_val[lu * n_win..(lu + 1) * n_win]);
                    continue;
                }
                let f = ens.feature[u] as usize;
                let feat_code = if is_res[f] != 0 { -1 } else { f as i32 };
                rt.left.push(0);
                rt.right.push(0);
                rt.feature.push(feat_code);
                rt.threshold.push(ens.threshold[u]);
                rt.default_left.push(ens.default_left[u]);
                rt.cat_mask.push(ens.cat_mask[u]);
                emit_stack.push((ens.right[u] as usize, idx as usize, true));
                emit_stack.push((l as usize, idx as usize, false));
            }
            (vec![0.0f64; n_win], Some(rt))
        })
        .collect();

    let mut const_bias = vec![ens.base_offset; n_win];
    let mut active: Vec<RollingTree> = Vec::with_capacity(n_trees);
    for (cvec, maybe_rt) in per_tree {
        for w in 0..n_win {
            const_bias[w] += cvec[w];
        }
        if let Some(rt) = maybe_rt {
            active.push(rt);
        }
    }

    // Output layout: (n_rows, n_win) row-major so each row thread owns a disjoint slice!
    let mut out = vec![0.0f64; n_rows * n_win];
    out.par_chunks_mut(n_win).enumerate().for_each_init(
        || Vec::with_capacity(128),
        |stack, (i, out_row)| {
            out_row.copy_from_slice(&const_bias);
            let row = &x_fixed[i * nf..(i + 1) * nf];
            for rt in &active {
                stack.clear();
                stack.push(0);
                while let Some(u) = stack.pop() {
                    let l = rt.left[u];
                    if l < 0 {
                        let leaf_id = (-1 - l) as usize;
                        let lv = &rt.leaf_win_vals[leaf_id * n_win..(leaf_id + 1) * n_win];
                        for w in 0..n_win {
                            out_row[w] += lv[w];
                        }
                        continue;
                    }
                    let f = rt.feature[u];
                    if f >= 0 {
                        let v = row[f as usize];
                        let cm = rt.cat_mask[u];
                        let go_l = if cm != 0 {
                            if v.is_nan() || v < 0.0 {
                                rt.default_left[u] != 0
                            } else {
                                let code = v as u64;
                                code < 64 && ((cm >> code) & 1) != 0
                            }
                        } else if v.is_nan() {
                            rt.default_left[u] != 0
                        } else {
                            v <= rt.threshold[u]
                        };
                        stack.push(if go_l {
                            l as usize
                        } else {
                            rt.right[u] as usize
                        });
                    } else {
                        stack.push(l as usize);
                        stack.push(rt.right[u] as usize);
                    }
                }
            }
        },
    );
    Ok(out)
}

/// Exact analytical stratified expectation across `n_strata` discrete weather sub-pools.
///
/// Each pool row `j` belongs to stratum `0 <= pool_strata[j] < n_strata`.
/// Each target row `i` evaluates against stratum `row_strata[i]` (`0 <= s < n_strata`),
/// or against the full unstratified pool `w_pool` when `row_strata[i] < 0` or that
/// stratum has zero rows in `w_pool` (matching `normet`'s stratified fallback semantics).
///
/// `w_pool` is scanned only ONCE per tree across all strata simultaneously.
pub fn exact_tree_normalise_stratified(
    ens: &TreeEnsemble<'_>,
    x_fixed: &[f64],
    n_rows: usize,
    w_pool: &[f64],
    n_pool: usize,
    is_res: &[u8],
    row_strata: &[i32],
    pool_strata: &[i32],
    n_strata: usize,
) -> Result<Vec<f64>, String> {
    ens.validate()?;
    let nf = ens.n_features;
    if is_res.len() != nf || x_fixed.len() != n_rows * nf || w_pool.len() != n_pool * nf {
        return Err("input matrix shape mismatch".to_string());
    }
    if row_strata.len() != n_rows || pool_strata.len() != n_pool {
        return Err("strata index length mismatch".to_string());
    }
    if n_pool == 0 {
        return Err("weather pool must be non-empty".to_string());
    }
    if n_rows == 0 {
        return Ok(Vec::new());
    }
    if n_strata == 0 {
        return exact_tree_normalise(ens, x_fixed, n_rows, w_pool, n_pool, is_res, None);
    }

    // Slot `0..n_strata` holds per-stratum probabilities; slot `n_strata` holds full-pool fallback.
    let n_slots = n_strata + 1;
    let full_slot = n_strata;
    let mut stratum_counts = vec![0usize; n_strata];
    for &ps in pool_strata {
        if ps < 0 || (ps as usize) >= n_strata {
            return Err(format!("pool_strata entry {ps} out of range 0..{n_strata}"));
        }
        stratum_counts[ps as usize] += 1;
    }
    let mut eff_row_slot = Vec::with_capacity(n_rows);
    for &rs in row_strata {
        if rs < 0 {
            eff_row_slot.push(full_slot);
        } else {
            let su = rs as usize;
            if su >= n_strata {
                return Err(format!("row_strata entry {rs} out of range -1..{n_strata}"));
            }
            eff_row_slot.push(if stratum_counts[su] > 0 { su } else { full_slot });
        }
    }
    let inv_stratum: Vec<f64> = stratum_counts
        .iter()
        .map(|&c| if c > 0 { 1.0 / (c as f64) } else { 0.0 })
        .collect();
    let inv_full = 1.0 / (n_pool as f64);

    struct StratifiedTree {
        left: Vec<i32>,
        right: Vec<i32>,
        feature: Vec<i32>,
        threshold: Vec<f64>,
        default_left: Vec<u8>,
        cat_mask: Vec<u64>,
        /// For each collapsed leaf `k` (stored as `-1 - k` in `left`), slice of length `n_slots`.
        leaf_slot_vals: Vec<f64>,
    }

    let n_trees = ens.tree_roots.len();
    let per_tree: Vec<(Vec<f64>, Option<StratifiedTree>)> = (0..n_trees)
        .into_par_iter()
        .map(|b| {
            let root = ens.tree_roots[b];
            let end = ens.tree_ends[b];
            let n_local = end - root;
            let post = tree_postorder(ens, root, n_local);
            let mut has_res = vec![false; n_local];
            let mut has_fix = vec![false; n_local];
            for &u in &post {
                let lu = u - root;
                let l = ens.left[u];
                if l >= 0 {
                    let ll = (l as usize) - root;
                    let lr = (ens.right[u] as usize) - root;
                    let f_res = is_res[ens.feature[u] as usize] != 0;
                    has_res[lu] = f_res || has_res[ll] || has_res[lr];
                    has_fix[lu] = (!f_res) || has_fix[ll] || has_fix[lr];
                }
            }

            let mut slot_prob = vec![0.0f64; n_local * n_slots];
            if !has_res[0] {
                slot_prob[..n_slots].fill(1.0);
            } else {
                let mut stack: Vec<usize> = Vec::with_capacity(128);
                for j in 0..n_pool {
                    let s = pool_strata[j] as usize;
                    let w_s = inv_stratum[s];
                    let w_row = &w_pool[j * nf..(j + 1) * nf];
                    stack.clear();
                    stack.push(root);
                    while let Some(u) = stack.pop() {
                        let lu = u - root;
                        let l = ens.left[u];
                        if l < 0 || !has_res[lu] {
                            let base = lu * n_slots;
                            slot_prob[base + s] += w_s;
                            slot_prob[base + full_slot] += inv_full;
                            continue;
                        }
                        let f = ens.feature[u] as usize;
                        if is_res[f] != 0 {
                            let next = if ens.go_left(u, w_row[f]) {
                                l as usize
                            } else {
                                ens.right[u] as usize
                            };
                            stack.push(next);
                        } else {
                            stack.push(l as usize);
                            stack.push(ens.right[u] as usize);
                        }
                    }
                }
            }

            // Propagate pure-fixed subtree root probabilities downward across all slots.
            for &u in post.iter().rev() {
                let lu = u - root;
                let l = ens.left[u];
                if l >= 0 {
                    let ll = (l as usize) - root;
                    let lr = (ens.right[u] as usize) - root;
                    for s in 0..n_slots {
                        let p = slot_prob[lu * n_slots + s];
                        if p != 0.0 {
                            slot_prob[ll * n_slots + s] += p;
                            slot_prob[lr * n_slots + s] += p;
                        }
                    }
                }
            }

            // Bottom-up collapse of pure-resampled subtrees per slot.
            let mut sub_val = vec![0.0f64; n_local * n_slots];
            for &u in &post {
                let lu = u - root;
                let l = ens.left[u];
                if l < 0 {
                    let v = ens.value[u];
                    for s in 0..n_slots {
                        sub_val[lu * n_slots + s] = v * slot_prob[lu * n_slots + s];
                    }
                } else if !has_fix[lu] {
                    let ll = (l as usize) - root;
                    let lr = (ens.right[u] as usize) - root;
                    for s in 0..n_slots {
                        sub_val[lu * n_slots + s] =
                            sub_val[ll * n_slots + s] + sub_val[lr * n_slots + s];
                    }
                }
            }

            if !has_fix[0] {
                return (sub_val[0..n_slots].to_vec(), None);
            }

            let mut st = StratifiedTree {
                left: Vec::with_capacity(n_local),
                right: Vec::with_capacity(n_local),
                feature: Vec::with_capacity(n_local),
                threshold: Vec::with_capacity(n_local),
                default_left: Vec::with_capacity(n_local),
                cat_mask: Vec::with_capacity(n_local),
                leaf_slot_vals: Vec::new(),
            };

            let mut emit_stack: Vec<(usize, usize, bool)> = Vec::with_capacity(128);
            emit_stack.push((root, usize::MAX, false));
            while let Some((u, parent_idx, is_right)) = emit_stack.pop() {
                let lu = u - root;
                let idx = st.left.len() as i32;
                if parent_idx != usize::MAX {
                    if is_right {
                        st.right[parent_idx] = idx;
                    } else {
                        st.left[parent_idx] = idx;
                    }
                }
                let l = ens.left[u];
                if l < 0 || !has_fix[lu] {
                    let leaf_id = (st.leaf_slot_vals.len() / n_slots) as i32;
                    st.left.push(-1 - leaf_id);
                    st.right.push(-1);
                    st.feature.push(-1);
                    st.threshold.push(0.0);
                    st.default_left.push(0);
                    st.cat_mask.push(0);
                    st.leaf_slot_vals
                        .extend_from_slice(&sub_val[lu * n_slots..(lu + 1) * n_slots]);
                    continue;
                }
                let f = ens.feature[u] as usize;
                let feat_code = if is_res[f] != 0 { -1 } else { f as i32 };
                st.left.push(0);
                st.right.push(0);
                st.feature.push(feat_code);
                st.threshold.push(ens.threshold[u]);
                st.default_left.push(ens.default_left[u]);
                st.cat_mask.push(ens.cat_mask[u]);
                emit_stack.push((ens.right[u] as usize, idx as usize, true));
                emit_stack.push((l as usize, idx as usize, false));
            }
            (vec![0.0f64; n_slots], Some(st))
        })
        .collect();

    let mut const_bias = vec![ens.base_offset; n_slots];
    let mut active: Vec<StratifiedTree> = Vec::with_capacity(n_trees);
    for (cvec, maybe_st) in per_tree {
        for s in 0..n_slots {
            const_bias[s] += cvec[s];
        }
        if let Some(st) = maybe_st {
            active.push(st);
        }
    }

    let mut out = vec![0.0f64; n_rows];
    out.par_iter_mut().enumerate().for_each_init(
        || Vec::with_capacity(128),
        |stack, (i, slot_out)| {
            let s = eff_row_slot[i];
            let mut acc = const_bias[s];
            let row = &x_fixed[i * nf..(i + 1) * nf];
            for st in &active {
                stack.clear();
                stack.push(0);
                while let Some(u) = stack.pop() {
                    let l = st.left[u];
                    if l < 0 {
                        let leaf_id = (-1 - l) as usize;
                        acc += st.leaf_slot_vals[leaf_id * n_slots + s];
                        continue;
                    }
                    let f = st.feature[u];
                    if f >= 0 {
                        let v = row[f as usize];
                        let cm = st.cat_mask[u];
                        let go_l = if cm != 0 {
                            if v.is_nan() || v < 0.0 {
                                st.default_left[u] != 0
                            } else {
                                let code = v as u64;
                                code < 64 && ((cm >> code) & 1) != 0
                            }
                        } else if v.is_nan() {
                            st.default_left[u] != 0
                        } else {
                            v <= st.threshold[u]
                        };
                        stack.push(if go_l {
                            l as usize
                        } else {
                            st.right[u] as usize
                        });
                    } else {
                        stack.push(l as usize);
                        stack.push(st.right[u] as usize);
                    }
                }
            }
            *slot_out = acc;
        },
    );
    Ok(out)
}

/// Exact Partial Dependence (`pdp_mean`, `pdp_std`) for a single feature `var_idx`
/// over a sorted `grid`, computed in one zero-copy parallel pass over the rows.
///
/// `back_transform_mode`:
///   0 = identity (raw predictions)
///   1 = arithmetic log1p inverse `max(0, expm1(y))`
///   2 = geometric log1p (mean/std in log space, mapped at end via `expm1(m)` and `exp(m)*s`)
///   3 = Duan smearing `max(0, exp(y) * smearing_factor - 1)`
pub fn exact_tree_pdp_one(
    ens: &TreeEnsemble<'_>,
    x_data: &[f64],
    n_rows: usize,
    var_idx: usize,
    grid: &[f64],
    back_transform_mode: u8,
    smearing_factor: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    ens.validate()?;
    let nf = ens.n_features;
    if var_idx >= nf || x_data.len() != n_rows * nf {
        return Err("invalid feature index or data shape for PDP".to_string());
    }
    let g_len = grid.len();
    if g_len == 0 || n_rows == 0 {
        return Ok((vec![f64::NAN; g_len], vec![f64::NAN; g_len]));
    }
    if grid.iter().any(|v| !v.is_finite()) {
        return Err("PDP grid must contain finite values".to_string());
    }

    // Ensure sorted ascending grid for binary `partition_point` interval routing;
    // if caller supplied an unsorted/descending grid, permute and restore order at exit.
    let is_sorted = grid.windows(2).all(|w| w[0] <= w[1]);
    let mut order: Vec<usize> = Vec::new();
    let sorted_storage: Vec<f64>;
    let grid_eval: &[f64] = if is_sorted {
        grid
    } else {
        order = (0..g_len).collect();
        order.sort_by(|&a, &b| grid[a].total_cmp(&grid[b]));
        sorted_storage = order.iter().map(|&idx| grid[idx]).collect();
        &sorted_storage
    };

    // Partition trees into those that do NOT split on `var_idx` vs those that DO.
    let mut no_var_roots: Vec<usize> = Vec::new();
    let mut has_var_roots: Vec<usize> = Vec::new();
    for (&r, &e) in ens.tree_roots.iter().zip(ens.tree_ends.iter()) {
        let mut uses_v = false;
        for u in r..e {
            if ens.left[u] >= 0 && ens.feature[u] as usize == var_idx {
                uses_v = true;
                break;
            }
        }
        if uses_v {
            has_var_roots.push(r);
        } else {
            no_var_roots.push(r);
        }
    }

    // Parallel reduction with thread-local first-row-anchored shifted two-moment
    // accumulators `(anchor, sum(y - anchor), sum((y - anchor)^2), count)`.
    // Both inner-loop accumulation (zero division!) and cross-chunk re-anchoring operate on
    // O(spread) residuals rather than O(baseline), eliminating catastrophic cancellation in
    // both `pdp_mean` and `pdp_std`.
    type ChunkAcc = (Vec<f64>, Vec<f64>, Vec<f64>, Vec<u64>);
    let chunk_size = (n_rows / (rayon::current_num_threads() * 4).max(1)).clamp(64, 1024);
    let partials: Vec<ChunkAcc> = (0..n_rows)
        .into_par_iter()
        .chunks(chunk_size)
        .map(|chunk| {
            let mut anc = vec![0.0f64; g_len];
            let mut sum_d = vec![0.0f64; g_len];
            let mut sum_d2 = vec![0.0f64; g_len];
            let mut cnt = vec![0u64; g_len];
            let mut row_pred = vec![0.0f64; g_len];
            let mut stack: Vec<(usize, usize, usize)> = Vec::with_capacity(64);

            for i in chunk {
                let row = &x_data[i * nf..(i + 1) * nf];
                let mut base = ens.base_offset;
                for &r in &no_var_roots {
                    base += ens.eval_tree(r, row);
                }
                row_pred.fill(base);

                for &r in &has_var_roots {
                    stack.clear();
                    stack.push((r, 0, g_len));
                    while let Some((u, lo, hi)) = stack.pop() {
                        let l = ens.left[u];
                        if l < 0 {
                            let val = ens.value[u];
                            for slot in &mut row_pred[lo..hi] {
                                *slot += val;
                            }
                            continue;
                        }
                        let f = ens.feature[u] as usize;
                        if f != var_idx {
                            let next = if ens.go_left(u, row[f]) {
                                l as usize
                            } else {
                                ens.right[u] as usize
                            };
                            stack.push((next, lo, hi));
                        } else if ens.cat_mask[u] != 0 {
                            // Categorical split on PDP variable: evaluate each grid point in [lo, hi).
                            for (offset, &gv) in grid_eval[lo..hi].iter().enumerate() {
                                let g_i = lo + offset;
                                let next = if ens.go_left(u, gv) {
                                    l as usize
                                } else {
                                    ens.right[u] as usize
                                };
                                stack.push((next, g_i, g_i + 1));
                            }
                        } else {
                            let thresh = ens.threshold[u];
                            // Sorted grid: entries <= thresh go left, entries > thresh go right.
                            let rel = grid_eval[lo..hi].partition_point(|&gv| gv <= thresh);
                            let mid = lo + rel;
                            if mid > lo {
                                stack.push((l as usize, lo, mid));
                            }
                            if mid < hi {
                                stack.push((ens.right[u] as usize, mid, hi));
                            }
                        }
                    }
                }

                for g in 0..g_len {
                    let y = match back_transform_mode {
                        1 => row_pred[g].exp_m1().max(0.0),
                        3 => (row_pred[g].exp() * smearing_factor - 1.0).max(0.0),
                        _ => row_pred[g],
                    };
                    if y.is_finite() {
                        if cnt[g] == 0 {
                            anc[g] = y;
                            cnt[g] = 1;
                        } else {
                            let d = y - anc[g];
                            sum_d[g] += d;
                            sum_d2[g] += d * d;
                            cnt[g] += 1;
                        }
                    }
                }
            }
            (anc, sum_d, sum_d2, cnt)
        })
        .collect();

    let mut tot_anc = vec![0.0f64; g_len];
    let mut tot_sd = vec![0.0f64; g_len];
    let mut tot_sd2 = vec![0.0f64; g_len];
    let mut tot_cnt = vec![0u64; g_len];
    for (anc_b, sd_b, sd2_b, c_b) in partials {
        for g in 0..g_len {
            let cb = c_b[g];
            if cb == 0 {
                continue;
            }
            if tot_cnt[g] == 0 {
                tot_anc[g] = anc_b[g];
                tot_sd[g] = sd_b[g];
                tot_sd2[g] = sd2_b[g];
                tot_cnt[g] = cb;
            } else {
                let shift = anc_b[g] - tot_anc[g];
                let cbf = cb as f64;
                tot_sd[g] += sd_b[g] + cbf * shift;
                tot_sd2[g] += sd2_b[g] + 2.0 * shift * sd_b[g] + cbf * shift * shift;
                tot_cnt[g] += cb;
            }
        }
    }

    let mut means = vec![f64::NAN; g_len];
    let mut stds = vec![f64::NAN; g_len];
    for g in 0..g_len {
        let dst = if is_sorted { g } else { order[g] };
        let c = tot_cnt[g];
        if c == 0 {
            continue;
        }
        let mean_d = tot_sd[g] / (c as f64);
        let m = tot_anc[g] + mean_d;
        let var = (tot_sd2[g] / (c as f64) - mean_d * mean_d).max(0.0);
        let s = var.sqrt();
        if back_transform_mode == 2 {
            means[dst] = m.exp_m1().max(0.0);
            stds[dst] = m.exp() * s;
        } else {
            means[dst] = m;
            stds[dst] = s;
        }
    }
    Ok((means, stds))
}

/// Fast `rayon`-parallel flat-tree batch prediction on `(n_rows, n_features)`.
pub fn batch_tree_predict(
    ens: &TreeEnsemble<'_>,
    x_data: &[f64],
    n_rows: usize,
) -> Result<Vec<f64>, String> {
    ens.validate()?;
    let nf = ens.n_features;
    if x_data.len() != n_rows * nf {
        return Err("x_data shape mismatch".to_string());
    }
    let mut out = vec![0.0f64; n_rows];
    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let row = &x_data[i * nf..(i + 1) * nf];
        let mut acc = ens.base_offset;
        for &r in ens.tree_roots {
            acc += ens.eval_tree(r, row);
        }
        *slot = acc;
    });
    Ok(out)
}

/// Fast `rayon`-parallel flat-tree Monte Carlo / kNN-conditional resampled prediction.
///
/// `sample_indices` has shape `(n_rows, n_draws)` row-major: for each row `i` and
/// draw `d`, resampled columns are taken from `w_pool[sample_indices[i * n_draws + d]]`.
///
/// `back_transform_mode`:
///   0 = identity, 1 = arithmetic expm1, 2 = geometric (average in log space, expm1 at end),
///   3 = Duan smearing.
///
/// Returns `(mean[n_rows], std[n_rows])` (population std across draws, used for MC SE).
pub fn batch_tree_predict_resampled(
    ens: &TreeEnsemble<'_>,
    x_fixed: &[f64],
    n_rows: usize,
    w_pool: &[f64],
    n_pool: usize,
    is_res: &[u8],
    sample_indices: &[usize],
    n_draws: usize,
    back_transform_mode: u8,
    smearing_factor: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    ens.validate()?;
    let nf = ens.n_features;
    if is_res.len() != nf
        || x_fixed.len() != n_rows * nf
        || w_pool.len() != n_pool * nf
        || sample_indices.len() != n_rows * n_draws
    {
        return Err("resampled prediction shape mismatch".to_string());
    }
    if n_draws == 0 {
        return Err("n_draws must be >= 1".to_string());
    }
    for &idx in sample_indices {
        if idx >= n_pool {
            return Err(format!("sample index {idx} out of bounds for pool {n_pool}"));
        }
    }

    // Partition out pure-fixed trees (constant across all draws for a given row!).
    let mut fixed_only_roots: Vec<usize> = Vec::new();
    let mut mixed_roots: Vec<usize> = Vec::new();
    for (&r, &e) in ens.tree_roots.iter().zip(ens.tree_ends.iter()) {
        let mut uses_res = false;
        for u in r..e {
            if ens.left[u] >= 0 && is_res[ens.feature[u] as usize] != 0 {
                uses_res = true;
                break;
            }
        }
        if uses_res {
            mixed_roots.push(r);
        } else {
            fixed_only_roots.push(r);
        }
    }

    let mut means = vec![0.0f64; n_rows];
    let mut stds = vec![0.0f64; n_rows];

    means
        .par_iter_mut()
        .zip(stds.par_iter_mut())
        .enumerate()
        .for_each(|(i, (m_slot, s_slot))| {
            let x_row = &x_fixed[i * nf..(i + 1) * nf];
            let mut fixed_base = ens.base_offset;
            for &r in &fixed_only_roots {
                fixed_base += ens.eval_tree(r, x_row);
            }
            let draws = &sample_indices[i * n_draws..(i + 1) * n_draws];
            let mut mean = 0.0f64;
            let mut m2 = 0.0f64;
            for (d, &pool_idx) in draws.iter().enumerate() {
                let w_row = &w_pool[pool_idx * nf..(pool_idx + 1) * nf];
                let mut raw = fixed_base;
                for &r in &mixed_roots {
                    raw += ens.eval_tree_mixed(r, x_row, w_row, is_res);
                }
                let val = match back_transform_mode {
                    1 => raw.exp_m1().max(0.0),
                    3 => (raw.exp() * smearing_factor - 1.0).max(0.0),
                    _ => raw,
                };
                let delta = val - mean;
                mean += delta / ((d + 1) as f64);
                m2 += delta * (val - mean);
            }
            let std = if n_draws > 1 {
                (m2 / ((n_draws - 1) as f64)).max(0.0).sqrt()
            } else {
                0.0
            };
            if back_transform_mode == 2 {
                *m_slot = mean.exp_m1().max(0.0);
                *s_slot = if mean < 0.0 { 0.0 } else { mean.exp() * std };
            } else {
                *m_slot = mean;
                *s_slot = std;
            }
        });

    Ok((means, stds))
}

/// Parallel resampled draw matrix evaluation for `aggregate=False` wide tables and uncertainty decomposition.
///
/// `sample_indices` has shape `(n_rows, n_draws)` row-major (`sample_indices[i * n_draws + d]`).
/// Pure-fixed trees (not splitting on any resampled feature) are evaluated once per row instead of `n_draws` times.
///
/// `back_transform_mode`:
/// - `0`: raw model-scale prediction
/// - `1` or `2`: `expm1(z).max(0.0)`
/// - `3`: `(exp(z) * smearing_factor - 1.0).max(0.0)`
///
/// Returns row-major `(n_rows, n_draws)` flattened `Vec<f64>`.
pub fn batch_tree_predict_resampled_matrix(
    ens: &TreeEnsemble<'_>,
    x_fixed: &[f64],
    n_rows: usize,
    w_pool: &[f64],
    n_pool: usize,
    is_res: &[u8],
    sample_indices: &[usize],
    n_draws: usize,
    back_transform_mode: u8,
    smearing_factor: f64,
) -> Result<Vec<f64>, String> {
    ens.validate()?;
    let nf = ens.n_features;
    if is_res.len() != nf
        || x_fixed.len() != n_rows * nf
        || w_pool.len() != n_pool * nf
        || sample_indices.len() != n_rows * n_draws
    {
        return Err("resampled matrix prediction shape mismatch".to_string());
    }
    if n_draws == 0 {
        return Err("n_draws must be >= 1".to_string());
    }
    for &idx in sample_indices {
        if idx >= n_pool {
            return Err(format!("sample index {idx} out of bounds for pool {n_pool}"));
        }
    }

    let mut fixed_only_roots: Vec<usize> = Vec::new();
    let mut mixed_roots: Vec<usize> = Vec::new();
    for (&r, &e) in ens.tree_roots.iter().zip(ens.tree_ends.iter()) {
        let mut uses_res = false;
        for u in r..e {
            if ens.left[u] >= 0 && is_res[ens.feature[u] as usize] != 0 {
                uses_res = true;
                break;
            }
        }
        if uses_res {
            mixed_roots.push(r);
        } else {
            fixed_only_roots.push(r);
        }
    }

    let mut out = vec![0.0f64; n_rows * n_draws];
    if n_rows == 0 {
        return Ok(out);
    }
    out.par_chunks_mut(n_draws).enumerate().for_each(|(i, row_out)| {
        let x_row = &x_fixed[i * nf..(i + 1) * nf];
        let mut fixed_base = ens.base_offset;
        for &r in &fixed_only_roots {
            fixed_base += ens.eval_tree(r, x_row);
        }
        let draws = &sample_indices[i * n_draws..(i + 1) * n_draws];
        for (slot, &pool_idx) in row_out.iter_mut().zip(draws.iter()) {
            let w_row = &w_pool[pool_idx * nf..(pool_idx + 1) * nf];
            let mut raw = fixed_base;
            for &r in &mixed_roots {
                raw += ens.eval_tree_mixed(r, x_row, w_row, is_res);
            }
            *slot = match back_transform_mode {
                1 | 2 => raw.exp_m1().max(0.0),
                3 => (raw.exp() * smearing_factor - 1.0).max(0.0),
                _ => raw,
            };
        }
    });

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    type SampleEnsemble = (
        Vec<i32>,
        Vec<i32>,
        Vec<i32>,
        Vec<f64>,
        Vec<u8>,
        Vec<f64>,
        Vec<usize>,
        Vec<usize>,
    );

    fn sample_ensemble() -> SampleEnsemble {
        // Tree 0: splits on fixed feat 0 (thresh 0.5), then resampled feat 1 (thresh 2.0 / 3.0)
        // Tree 1: pure resampled feat 1 (thresh 1.5)
        // Tree 2: pure fixed feat 0 (thresh 0.2)
        let left = vec![1, 3, 5, -1, -1, -1, -1, 8, -1, -1, 11, -1, -1];
        let right = vec![2, 4, 6, -1, -1, -1, -1, 9, -1, -1, 12, -1, -1];
        let feature = vec![0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0];
        let threshold = vec![0.5, 2.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.5, 0.0, 0.0, 0.2, 0.0, 0.0];
        let default_left = vec![1, 1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0];
        let value = vec![0.0, 0.0, 0.0, 1.0, 3.0, 5.0, 7.0, 0.0, 2.0, 4.0, 0.0, 10.0, 20.0];
        let roots = vec![0, 7, 10];
        let ends = vec![7, 10, 13];
        (left, right, feature, threshold, default_left, value, roots, ends)
    }

    #[test]
    fn exact_normalise_matches_brute_force_pool_average() {
        let (l, r, f, t, dl, v, roots, ends) = sample_ensemble();
        let ens = TreeEnsemble {
            left: &l,
            right: &r,
            feature: &f,
            threshold: &t,
            default_left: &dl,
            cat_mask: &[0u64; 13],
            value: &v,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 0.5,
            n_features: 2,
        };
        let x = vec![0.1, 9.9, 0.4, 0.0, 0.8, 1.0, f64::NAN, 5.0];
        let w = vec![0.0, 1.0, 0.0, 2.5, 0.0, 4.0, 0.0, f64::NAN];
        let is_res = vec![0u8, 1u8];

        for weights in [[0.0; 4], [-0.5, 0.5, 0.5, 0.5], [f64::NAN; 4]] {
            assert!(exact_tree_normalise(&ens, &x, 4, &w, 4, &is_res, Some(&weights)).is_err());
        }
        let exact = exact_tree_normalise(&ens, &x, 4, &w, 4, &is_res, None).unwrap();
        for i in 0..4 {
            let mut brute = 0.0;
            for j in 0..4 {
                let mut pred = ens.base_offset;
                for &rt in ens.tree_roots {
                    pred += ens.eval_tree_mixed(rt, &x[2 * i..2 * i + 2], &w[2 * j..2 * j + 2], &is_res);
                }
                brute += pred / 4.0;
            }
            assert!((exact[i] - brute).abs() < 1e-12, "row {i}: {} vs {}", exact[i], brute);
        }
    }

    #[test]
    fn exact_multi_is_bit_identical_to_single_mask_calls() {
        let (l, r, f, t, dl, v, roots, ends) = sample_ensemble();
        let ens = TreeEnsemble {
            left: &l,
            right: &r,
            feature: &f,
            threshold: &t,
            default_left: &dl,
            cat_mask: &[0u64; 13],
            value: &v,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 0.25,
            n_features: 2,
        };
        let x = vec![0.1, 9.9, 0.4, 0.0, 0.8, 1.0, f64::NAN, 5.0, 0.3, 2.2];
        let w = vec![0.0, 1.0, 0.7, 2.5, 0.1, 4.0, 0.9, f64::NAN, 0.2, 1.7, 0.6, 3.1];
        // All four masks over two features, with repeats.
        let masks = vec![0u8, 0, 1, 0, 0, 1, 1, 1, 0, 1, 1, 1];
        let n_masks = masks.len() / 2;
        let multi = exact_tree_normalise_multi(&ens, &x, 5, &w, 6, &masks, n_masks).unwrap();
        for m in 0..n_masks {
            let single =
                exact_tree_normalise(&ens, &x, 5, &w, 6, &masks[2 * m..2 * m + 2], None).unwrap();
            for i in 0..5 {
                assert_eq!(multi[m * 5 + i].to_bits(), single[i].to_bits(), "mask {m} row {i}");
            }
        }
        assert!(exact_tree_normalise_multi(&ens, &x, 5, &w, 6, &[], 0).unwrap().is_empty());
    }

    #[test]
    fn exact_rolling_matches_individual_window_normalises() {
        let (l, r, f, t, dl, v, roots, ends) = sample_ensemble();
        let ens = TreeEnsemble {
            left: &l,
            right: &r,
            feature: &f,
            threshold: &t,
            default_left: &dl,
            cat_mask: &[0u64; 13],
            value: &v,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 0.5,
            n_features: 2,
        };
        let x = vec![0.1, 0.0, 0.4, 0.0, 0.8, 0.0];
        let w = vec![
            0.0, 1.0, 0.0, 1.8, 0.0, 2.5, 0.0, 3.5, 0.0, 0.5, 0.0, 4.5,
        ];
        let is_res = vec![0u8, 1u8];
        let ws = vec![0usize, 2, 3];
        let we = vec![4usize, 5, 6];
        let roll = exact_tree_rolling(&ens, &x, 3, &w, 6, &is_res, &ws, &we).unwrap();
        for win in 0..3 {
            let sub_w = &w[ws[win] * 2..we[win] * 2];
            let ref_w =
                exact_tree_normalise(&ens, &x, 3, sub_w, we[win] - ws[win], &is_res, None).unwrap();
            for i in 0..3 {
                let got = roll[i * 3 + win];
                assert!((got - ref_w[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn exact_pdp_matches_brute_force() {
        let (l, r, f, t, dl, v, roots, ends) = sample_ensemble();
        let ens = TreeEnsemble {
            left: &l,
            right: &r,
            feature: &f,
            threshold: &t,
            default_left: &dl,
            cat_mask: &[0u64; 13],
            value: &v,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 0.5,
            n_features: 2,
        };
        let x = vec![0.1, 1.0, 0.4, 2.5, 0.8, 4.0];
        let grid = vec![0.5, 1.7, 2.5, 3.5];
        let (means, stds) = exact_tree_pdp_one(&ens, &x, 3, 1, &grid, 0, 1.0).unwrap();
        for (g, &gv) in grid.iter().enumerate() {
            let mut vals = Vec::new();
            for i in 0..3 {
                let row = [x[2 * i], gv];
                let mut pred = ens.base_offset;
                for &rt in ens.tree_roots {
                    pred += ens.eval_tree(rt, &row);
                }
                vals.push(pred);
            }
            let m = vals.iter().sum::<f64>() / 3.0;
            let s = (vals.iter().map(|z| (z - m) * (z - m)).sum::<f64>() / 3.0).sqrt();
            assert!((means[g] - m).abs() < 1e-12);
            assert!((stds[g] - s).abs() < 1e-12);
        }
    }

    #[test]
    fn exact_pdp_high_offset_and_unsorted_grid_are_exact() {
        let (l, r, f, t, dl, mut v, roots, ends) = sample_ensemble();
        // Scale leaf values to small ~1e-2 variations atop a 1e9 base_offset
        // where naive E[Y^2] - E[Y]^2 suffers complete catastrophic cancellation.
        for slot in &mut v {
            *slot *= 1e-2;
        }
        let ens = TreeEnsemble {
            left: &l,
            right: &r,
            feature: &f,
            threshold: &t,
            default_left: &dl,
            cat_mask: &[0u64; 13],
            value: &v,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 1.0e9,
            n_features: 2,
        };
        // 150 rows spanning multiple Rayon chunks
        let mut x = Vec::with_capacity(300);
        for i in 0..150 {
            x.push((i as f64) / 150.0);
            x.push(((i * 7) % 5) as f64);
        }
        // Descending / unsorted grid
        let grid = vec![3.5, 0.5, 2.5, 1.7];
        let (means, stds) = exact_tree_pdp_one(&ens, &x, 150, 1, &grid, 0, 1.0).unwrap();
        for (g, &gv) in grid.iter().enumerate() {
            let mut vals = Vec::with_capacity(150);
            for i in 0..150 {
                let row = [x[2 * i], gv];
                let mut pred = ens.base_offset;
                for &rt in ens.tree_roots {
                    pred += ens.eval_tree(rt, &row);
                }
                vals.push(pred);
            }
            let anc = vals[0];
            let mean_d = vals.iter().map(|&z| z - anc).sum::<f64>() / 150.0;
            let m = anc + mean_d;
            let s = (vals
                .iter()
                .map(|&z| {
                    let d = (z - anc) - mean_d;
                    d * d
                })
                .sum::<f64>()
                / 150.0)
                .sqrt();
            assert!((means[g] - m).abs() <= 2e-7, "mean g={g}: {} vs {m}", means[g]);
            assert!((stds[g] - s).abs() < 1e-12, "std g={g}: {} vs {s}", stds[g]);
        }
    }

    #[test]
    fn deep_degenerate_tree_exceeding_128_levels_is_exact_and_panic_free() {
        // Depth-300 chain alternating fixed (feat 0) and resampled (feat 1) splits so
        // both pool traversal and collapsed-tree evaluation push >128 nodes simultaneously.
        let depth = 300usize;
        let n_nodes = 2 * depth + 1;
        let mut left = vec![-1i32; n_nodes];
        let mut right = vec![-1i32; n_nodes];
        let mut feature = vec![0i32; n_nodes];
        let mut threshold = vec![0.0f64; n_nodes];
        let default_left = vec![1u8; n_nodes];
        let cat_mask = vec![0u64; n_nodes];
        let mut value = vec![0.0f64; n_nodes];

        for d in 0..depth {
            let u = 2 * d;
            left[u] = (2 * d + 1) as i32;
            right[u] = (2 * d + 2) as i32;
            feature[u] = (d % 2) as i32;
            threshold[u] = d as f64;
            value[2 * d + 1] = (d as f64) + 1.0;
        }
        value[2 * depth] = 999.0;

        let roots = [0usize];
        let ends = [n_nodes];
        let ens = TreeEnsemble {
            left: &left,
            right: &right,
            feature: &feature,
            threshold: &threshold,
            default_left: &default_left,
            cat_mask: &cat_mask,
            value: &value,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 0.25,
            n_features: 2,
        };

        let x = vec![50.0, 0.0, 180.0, 0.0, 350.0, 0.0];
        let w = vec![0.0, 25.0, 0.0, 140.0, 0.0, 260.0, 0.0, 400.0];
        let is_res = vec![0u8, 1u8];

        let exact = exact_tree_normalise(&ens, &x, 3, &w, 4, &is_res, None).unwrap();
        for i in 0..3 {
            let mut brute = 0.0;
            for j in 0..4 {
                brute += (ens.base_offset
                    + ens.eval_tree_mixed(0, &x[2 * i..2 * i + 2], &w[2 * j..2 * j + 2], &is_res))
                    / 4.0;
            }
            assert!((exact[i] - brute).abs() < 1e-12, "row {i}: {} vs {brute}", exact[i]);
        }

        let masks = vec![0u8, 1, 1, 0, 1, 1];
        let multi = exact_tree_normalise_multi(&ens, &x, 3, &w, 4, &masks, 3).unwrap();
        for i in 0..3 {
            assert_eq!(multi[i].to_bits(), exact[i].to_bits());
        }

        let ws = vec![0usize, 1];
        let we = vec![3usize, 4];
        let roll = exact_tree_rolling(&ens, &x, 3, &w, 4, &is_res, &ws, &we).unwrap();
        for win in 0..2 {
            let sub_w = &w[ws[win] * 2..we[win] * 2];
            let ref_w =
                exact_tree_normalise(&ens, &x, 3, sub_w, we[win] - ws[win], &is_res, None).unwrap();
            for i in 0..3 {
                assert!((roll[i * 2 + win] - ref_w[i]).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn exact_stratified_matches_per_stratum_and_fallback_normalises() {
        let (l, r, f, t, dl, v, roots, ends) = sample_ensemble();
        let ens = TreeEnsemble {
            left: &l,
            right: &r,
            feature: &f,
            threshold: &t,
            default_left: &dl,
            cat_mask: &[0u64; 13],
            value: &v,
            tree_roots: &roots,
            tree_ends: &ends,
            base_offset: 0.5,
            n_features: 2,
        };
        let x = vec![0.1, 0.0, 0.4, 0.0, 0.8, 0.0, 0.25, 0.0];
        let w = vec![
            0.0, 1.0, // s=0
            0.0, 2.5, // s=0
            0.0, 1.2, // s=1
            0.0, 4.0, // s=1
            0.0, 3.3, // s=1
        ];
        let is_res = vec![0u8, 1u8];
        let pool_strata = vec![0i32, 0, 1, 1, 1];
        // Row 0 -> stratum 0; Row 1 -> stratum 1; Row 2 -> empty stratum 2 (fallback); Row 3 -> -1 (fallback)
        let row_strata = vec![0i32, 1, 2, -1];
        let got = exact_tree_normalise_stratified(
            &ens,
            &x,
            4,
            &w,
            5,
            &is_res,
            &row_strata,
            &pool_strata,
            3,
        )
        .unwrap();

        let ref_s0 = exact_tree_normalise(&ens, &x[0..2], 1, &w[0..4], 2, &is_res, None).unwrap()[0];
        let ref_s1 = exact_tree_normalise(&ens, &x[2..4], 1, &w[4..10], 3, &is_res, None).unwrap()[0];
        let ref_full_2 =
            exact_tree_normalise(&ens, &x[4..6], 1, &w, 5, &is_res, None).unwrap()[0];
        let ref_full_3 =
            exact_tree_normalise(&ens, &x[6..8], 1, &w, 5, &is_res, None).unwrap()[0];

        assert!((got[0] - ref_s0).abs() < 1e-12);
        assert!((got[1] - ref_s1).abs() < 1e-12);
        assert!((got[2] - ref_full_2).abs() < 1e-12);
        assert!((got[3] - ref_full_3).abs() < 1e-12);
    }
}
