//! Batched ridge and non-negative ridge regressions on row subsets.
//!
//! Each task takes a list of rows of `(F, y)` (a bootstrap resample, a CV
//! training fold, a rolling window), optionally centres them, and solves
//!
//! `min_b ||Fc b - yc||^2 + reg ||b||^2 + b^T S b`, with `b >= 0` if requested,
//!
//! through the `p x p` normal equations: the Gram matrix comes from one DGEMM
//! (Accelerate/AMX on Apple Silicon), the non-negative problem is solved by
//! the Lawson-Hanson active-set method on that Gram matrix, and two steps of
//! iterative refinement against the original rows recover the accuracy the
//! normal equations give up. With `reg > 0` the problem is strictly convex, so
//! the solution is the one `scipy.optimize.nnls` finds on the stacked system
//! `[Fc; sqrt(reg) I; S^(1/2)]`. Tasks run in parallel; a task that cannot be
//! solved reliably (not positive definite, condition number past `1e10`, no
//! active-set convergence) is flagged so the caller can solve it another way.

use rayon::prelude::*;

use crate::blas::{dgemm, dgemv, symmetrize};

/// Condition-number proxy above which a task is declined.
const MAX_COND: f64 = 1e10;

/// Results of [`ridge_batch`], one entry (or row of `p`) per task.
#[derive(Clone, Debug)]
pub struct RidgeBatch {
    /// `K x p` row-major coefficients (zeros where `ok` is false).
    pub betas: Vec<f64>,
    /// `y_mean - f_mean . beta` for centred tasks, else `0`.
    pub intercepts: Vec<f64>,
    pub ok: Vec<bool>,
}

/// Lower Cholesky factor of a symmetric positive definite `n x n` matrix.
fn cholesky(a: &[f64], n: usize) -> Option<Vec<f64>> {
    let mut l = vec![0.0f64; n * n];
    for j in 0..n {
        let mut d = a[j * n + j];
        for k in 0..j {
            d -= l[j * n + k] * l[j * n + k];
        }
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        let djj = d.sqrt();
        l[j * n + j] = djj;
        for i in (j + 1)..n {
            let mut s = a[i * n + j];
            for k in 0..j {
                s -= l[i * n + k] * l[j * n + k];
            }
            l[i * n + j] = s / djj;
        }
    }
    Some(l)
}

/// Solve `L L^T x = b` in place.
fn chol_solve(l: &[f64], n: usize, b: &mut [f64]) {
    for i in 0..n {
        let mut s = b[i];
        for k in 0..i {
            s -= l[i * n + k] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
    for i in (0..n).rev() {
        let mut s = b[i];
        for k in (i + 1)..n {
            s -= l[k * n + i] * b[k];
        }
        b[i] = s / l[i * n + i];
    }
}

/// Cholesky factor of `G[idx, idx]`, declined past the condition proxy.
fn factor_subset(g: &[f64], p: usize, idx: &[usize]) -> Option<Vec<f64>> {
    let k = idx.len();
    let mut sub = vec![0.0f64; k * k];
    for (a, &i) in idx.iter().enumerate() {
        for (b, &j) in idx.iter().enumerate() {
            sub[a * k + b] = g[i * p + j];
        }
    }
    let l = cholesky(&sub, k)?;
    let (mut lo, mut hi) = (f64::INFINITY, 0.0f64);
    for a in 0..k {
        lo = lo.min(l[a * k + a]);
        hi = hi.max(l[a * k + a]);
    }
    // (max L_ii / min L_ii)^2 is a lower bound on cond(G[idx, idx]).
    if k > 0 && (hi / lo).powi(2) > MAX_COND {
        return None;
    }
    Some(l)
}

/// Lawson-Hanson active set for `min 1/2 b^T G b - h^T b` subject to `b >= 0`.
///
/// Returns the solution and its passive (free) set, or `None` when a subset
/// is not reliably factorable or the iteration cap is reached.
fn nnqp(g: &[f64], h: &[f64], p: usize, tol: f64) -> Option<(Vec<f64>, Vec<bool>)> {
    let mut b = vec![0.0f64; p];
    let mut passive = vec![false; p];
    let mut skip = vec![false; p];
    let mut w = h.to_vec();
    let cap = 3 * p + 10;
    for _ in 0..=cap {
        let mut pick = None;
        let mut best = tol;
        for j in 0..p {
            if !passive[j] && !skip[j] && w[j] > best {
                best = w[j];
                pick = Some(j);
            }
        }
        let Some(j) = pick else {
            return Some((b, passive));
        };
        passive[j] = true;
        let mut moved = false;
        for inner in 0..=cap {
            if inner == cap {
                return None;
            }
            let idx: Vec<usize> = (0..p).filter(|&i| passive[i]).collect();
            let l = factor_subset(g, p, &idx)?;
            let mut s: Vec<f64> = idx.iter().map(|&i| h[i]).collect();
            chol_solve(&l, idx.len(), &mut s);
            if s.iter().all(|&v| v > 0.0) {
                b.fill(0.0);
                for (a, &i) in idx.iter().enumerate() {
                    b[i] = s[a];
                }
                moved = true;
                break;
            }
            // Step towards s until the first passive coordinate reaches zero.
            let mut step = f64::INFINITY;
            let mut block = idx[0];
            for (a, &i) in idx.iter().enumerate() {
                if s[a] <= 0.0 {
                    let t = b[i] / (b[i] - s[a]);
                    if t < step {
                        step = t;
                        block = i;
                    }
                }
            }
            let scale = idx.iter().fold(0.0f64, |m, &i| m.max(b[i].abs()));
            for (a, &i) in idx.iter().enumerate() {
                b[i] += step * (s[a] - b[i]);
            }
            if step > 0.0 {
                moved = true;
            }
            let tiny = 64.0 * f64::EPSILON * scale;
            for &i in &idx {
                if i == block || b[i] <= tiny {
                    b[i] = 0.0;
                    passive[i] = false;
                }
            }
        }
        if moved {
            skip.fill(false);
        } else {
            // j re-entered and left at once without moving b: rounding put w_j
            // just above tol. Leave it out until b changes.
            skip[j] = true;
        }
        for i in 0..p {
            let gi = &g[i * p..(i + 1) * p];
            w[i] = h[i] - gi.iter().zip(&b).map(|(a, c)| a * c).sum::<f64>();
        }
    }
    None
}

/// One task: centre, form the normal equations, solve, refine.
#[allow(clippy::too_many_arguments)]
fn solve_task(
    f: &[f64],
    p: usize,
    y: &[f64],
    rows: &[usize],
    alpha: f64,
    nonneg: bool,
    center: bool,
    sgram: Option<&[f64]>,
) -> Option<(f64, Vec<f64>)> {
    let m = rows.len();
    if m == 0 || p == 0 {
        return None;
    }
    let mut fmean = vec![0.0f64; p];
    let mut ymean = 0.0f64;
    if center {
        for &r in rows {
            for (acc, &v) in fmean.iter_mut().zip(&f[r * p..(r + 1) * p]) {
                *acc += v;
            }
            ymean += y[r];
        }
        let inv = 1.0 / m as f64;
        fmean.iter_mut().for_each(|v| *v *= inv);
        ymean *= inv;
    }
    let mut fc = vec![0.0f64; m * p];
    let mut yc = vec![0.0f64; m];
    for (k, &r) in rows.iter().enumerate() {
        for j in 0..p {
            fc[k * p + j] = f[r * p + j] - fmean[j];
        }
        yc[k] = y[r] - ymean;
    }
    let mut g = vec![0.0f64; p * p];
    dgemm(true, false, p, p, m, 1.0, &fc, &fc, 0.0, &mut g);
    symmetrize(&mut g, p);
    let gmax = (0..p).fold(0.0f64, |acc, j| acc.max(g[j * p + j]));
    let mut h = vec![0.0f64; p];
    dgemv(true, m, p, 1.0, &fc, &yc, 0.0, &mut h);

    // Same regularisation as the numpy paths: nnls stacks sqrt(alpha) I only
    // when alpha > 0; the dense solve adds alpha + 1e-12.
    let reg = if nonneg {
        alpha.max(0.0)
    } else {
        alpha + 1e-12
    };
    for j in 0..p {
        g[j * p + j] += reg;
    }
    if let Some(s) = sgram {
        for (a, &b) in g.iter_mut().zip(s) {
            *a += b;
        }
    }

    let (mut beta, passive) = if nonneg {
        let ynorm = yc.iter().map(|v| v * v).sum::<f64>().sqrt();
        let tol = 64.0 * f64::EPSILON * p as f64 * gmax.sqrt() * ynorm;
        nnqp(&g, &h, p, tol)?
    } else {
        let all: Vec<usize> = (0..p).collect();
        let l = factor_subset(&g, p, &all)?;
        let mut b = h.clone();
        chol_solve(&l, p, &mut b);
        (b, vec![true; p])
    };

    // Iterative refinement on the free set with residuals from the rows.
    let idx: Vec<usize> = (0..p).filter(|&i| passive[i]).collect();
    if !idx.is_empty() {
        let l = factor_subset(&g, p, &idx)?;
        let mut r = vec![0.0f64; m];
        let mut t = vec![0.0f64; p];
        for _ in 0..2 {
            r.copy_from_slice(&yc);
            dgemv(false, m, p, -1.0, &fc, &beta, 1.0, &mut r);
            dgemv(true, m, p, 1.0, &fc, &r, 0.0, &mut t);
            let mut corr: Vec<f64> = idx
                .iter()
                .map(|&i| {
                    let mut gi = t[i] - reg * beta[i];
                    if let Some(s) = sgram {
                        gi -= s[i * p..(i + 1) * p]
                            .iter()
                            .zip(&beta)
                            .map(|(a, b)| a * b)
                            .sum::<f64>();
                    }
                    gi
                })
                .collect();
            chol_solve(&l, idx.len(), &mut corr);
            for (a, &i) in idx.iter().enumerate() {
                beta[i] += corr[a];
            }
        }
    }
    if nonneg {
        beta.iter_mut().for_each(|v| *v = v.max(0.0));
    }
    if beta.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let b0 = if center {
        ymean - fmean.iter().zip(&beta).map(|(a, b)| a * b).sum::<f64>()
    } else {
        0.0
    };
    Some((b0, beta))
}

/// Solve `K` ridge (or non-negative ridge) problems on row subsets in parallel.
///
/// `f` is `n x p` row-major and `y` has `n` entries. Task `k` uses rows
/// `rows[offsets[k]..offsets[k + 1]]` (repeats allowed) with penalty
/// `alphas[k]`. `center` subtracts the task's column and response means (and
/// reports the intercept); `sgram` adds a fixed `p x p` penalty `S`.
#[allow(clippy::too_many_arguments)]
pub fn ridge_batch(
    f: &[f64],
    n: usize,
    p: usize,
    y: &[f64],
    rows: &[usize],
    offsets: &[usize],
    alphas: &[f64],
    nonneg: bool,
    center: bool,
    sgram: Option<&[f64]>,
) -> Result<RidgeBatch, String> {
    let k = alphas.len();
    if f.len() != n * p || y.len() != n {
        return Err("ridge_batch: F must be n x p and y length n".to_string());
    }
    if offsets.len() != k + 1 || offsets[0] != 0 || offsets[k] != rows.len() {
        return Err(
            "ridge_batch: offsets must start at 0, end at len(rows), one per task".to_string(),
        );
    }
    if offsets.windows(2).any(|w| w[0] > w[1]) {
        return Err("ridge_batch: offsets must be non-decreasing".to_string());
    }
    if rows.iter().any(|&r| r >= n) {
        return Err("ridge_batch: row index out of range".to_string());
    }
    if alphas.iter().any(|a| !(a.is_finite() && *a >= 0.0)) {
        return Err("ridge_batch: alphas must be finite and >= 0".to_string());
    }
    if let Some(s) = sgram {
        if s.len() != p * p {
            return Err("ridge_batch: spatial Gram must be p x p".to_string());
        }
    }
    if f.iter().chain(y).any(|v| !v.is_finite()) {
        return Err("ridge_batch: F and y must be finite".to_string());
    }
    let solved: Vec<Option<(f64, Vec<f64>)>> = (0..k)
        .into_par_iter()
        .map(|t| {
            let task_rows = &rows[offsets[t]..offsets[t + 1]];
            solve_task(f, p, y, task_rows, alphas[t], nonneg, center, sgram)
        })
        .collect();
    let mut out = RidgeBatch {
        betas: vec![0.0; k * p],
        intercepts: vec![0.0; k],
        ok: vec![false; k],
    };
    for (t, res) in solved.into_iter().enumerate() {
        if let Some((b0, beta)) = res {
            out.betas[t * p..(t + 1) * p].copy_from_slice(&beta);
            out.intercepts[t] = b0;
            out.ok[t] = true;
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream(seed: u64, len: usize) -> Vec<f64> {
        let mut st = seed;
        (0..len)
            .map(|_| {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (z >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect()
    }

    /// Exhaustive KKT reference: the unique non-negative ridge solution is the
    /// unconstrained solution on the free set that is positive with a
    /// non-positive gradient off it.
    fn brute_nnqp(g: &[f64], h: &[f64], p: usize) -> Vec<f64> {
        let mut best = (f64::INFINITY, vec![0.0; p]);
        for mask in 0u32..(1 << p) {
            let idx: Vec<usize> = (0..p).filter(|i| mask >> i & 1 == 1).collect();
            let mut b = vec![0.0; p];
            if !idx.is_empty() {
                let Some(l) = factor_subset(g, p, &idx) else {
                    continue;
                };
                let mut s: Vec<f64> = idx.iter().map(|&i| h[i]).collect();
                chol_solve(&l, idx.len(), &mut s);
                if s.iter().any(|&v| v < 0.0) {
                    continue;
                }
                for (a, &i) in idx.iter().enumerate() {
                    b[i] = s[a];
                }
            }
            let obj: f64 = 0.5
                * (0..p)
                    .map(|i| b[i] * (0..p).map(|j| g[i * p + j] * b[j]).sum::<f64>())
                    .sum::<f64>()
                - (0..p).map(|i| h[i] * b[i]).sum::<f64>();
            if obj < best.0 {
                best = (obj, b);
            }
        }
        best.1
    }

    fn problem(n: usize, p: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let f = stream(seed, n * p);
        let noise = stream(seed + 1, n);
        // Mixed-sign truth so several coefficients sit on the bound.
        let truth: Vec<f64> = (0..p)
            .map(|j| if j % 3 == 0 { -1.0 } else { 0.5 + j as f64 })
            .collect();
        let y = (0..n)
            .map(|i| 3.0 + (0..p).map(|j| f[i * p + j] * truth[j]).sum::<f64>() + 0.1 * noise[i])
            .collect();
        (f, y)
    }

    #[test]
    fn nonneg_tasks_match_exhaustive_kkt() {
        let (n, p) = (300usize, 7usize);
        let (f, y) = problem(n, p, 5);
        let rows: Vec<usize> = (0..n).collect();
        let alphas = [0.0, 0.5, 20.0];
        let mut all_rows = Vec::new();
        let mut offsets = vec![0];
        for _ in alphas {
            all_rows.extend_from_slice(&rows);
            offsets.push(all_rows.len());
        }
        let res =
            ridge_batch(&f, n, p, &y, &all_rows, &offsets, &alphas, true, true, None).unwrap();
        // Reference: centred normal equations, brute-force active set.
        let mean: Vec<f64> = (0..p)
            .map(|j| (0..n).map(|i| f[i * p + j]).sum::<f64>() / n as f64)
            .collect();
        let ym = y.iter().sum::<f64>() / n as f64;
        for (t, &a) in alphas.iter().enumerate() {
            assert!(res.ok[t]);
            let mut g = vec![0.0; p * p];
            let mut h = vec![0.0; p];
            for i in 0..n {
                for j in 0..p {
                    h[j] += (f[i * p + j] - mean[j]) * (y[i] - ym);
                    for k in 0..p {
                        g[j * p + k] += (f[i * p + j] - mean[j]) * (f[i * p + k] - mean[k]);
                    }
                }
            }
            for j in 0..p {
                g[j * p + j] += a;
            }
            let want = brute_nnqp(&g, &h, p);
            let got = &res.betas[t * p..(t + 1) * p];
            for j in 0..p {
                assert!(
                    (got[j] - want[j]).abs() < 1e-9 * (1.0 + want[j].abs()),
                    "alpha {a} j {j}: {} vs {}",
                    got[j],
                    want[j]
                );
            }
            assert!(
                got.contains(&0.0),
                "some coefficients should sit on the bound"
            );
            let b0 = ym - (0..p).map(|j| mean[j] * got[j]).sum::<f64>();
            assert!((res.intercepts[t] - b0).abs() < 1e-9);
        }
    }

    #[test]
    fn dense_tasks_match_normal_equations_and_repeated_rows() {
        let (n, p) = (200usize, 5usize);
        let (f, y) = problem(n, p, 9);
        // A bootstrap-like task with repeated rows equals the task on the expanded data.
        let rows: Vec<usize> = (0..n).map(|i| (i * 7) % n / 2).collect();
        let res = ridge_batch(
            &f,
            n,
            p,
            &y,
            &rows,
            &[0, rows.len()],
            &[1.0],
            false,
            true,
            None,
        )
        .unwrap();
        assert!(res.ok[0]);
        let fx: Vec<f64> = rows
            .iter()
            .flat_map(|&r| f[r * p..(r + 1) * p].to_vec())
            .collect();
        let yx: Vec<f64> = rows.iter().map(|&r| y[r]).collect();
        let m = rows.len();
        let ids: Vec<usize> = (0..m).collect();
        let res2 = ridge_batch(&fx, m, p, &yx, &ids, &[0, m], &[1.0], false, true, None).unwrap();
        for j in 0..p {
            assert!((res.betas[j] - res2.betas[j]).abs() < 1e-12);
        }
        // Normal-equation residual vanishes: Fc^T (yc - Fc b) = (alpha + 1e-12) b.
        let mean: Vec<f64> = (0..p)
            .map(|j| fx.iter().skip(j).step_by(p).sum::<f64>() / m as f64)
            .collect();
        let ym = yx.iter().sum::<f64>() / m as f64;
        for j in 0..p {
            let mut gj = 0.0;
            for i in 0..m {
                let pred: f64 = (0..p)
                    .map(|k| (fx[i * p + k] - mean[k]) * res.betas[k])
                    .sum();
                gj += (fx[i * p + j] - mean[j]) * ((yx[i] - ym) - pred);
            }
            assert!((gj - (1.0 + 1e-12) * res.betas[j]).abs() < 1e-9);
        }
    }

    #[test]
    fn spatial_gram_and_uncentred_tasks() {
        let (n, p) = (120usize, 4usize);
        let (f, y) = problem(n, p, 13);
        let rows: Vec<usize> = (0..n).collect();
        // S = c * I is the same as raising alpha by c.
        let c = 2.5;
        let mut s = vec![0.0; p * p];
        for j in 0..p {
            s[j * p + j] = c;
        }
        let a = ridge_batch(&f, n, p, &y, &rows, &[0, n], &[0.5], true, false, Some(&s)).unwrap();
        let b = ridge_batch(&f, n, p, &y, &rows, &[0, n], &[0.5 + c], true, false, None).unwrap();
        assert!(a.ok[0] && b.ok[0]);
        assert_eq!(a.intercepts[0], 0.0);
        for j in 0..p {
            assert!((a.betas[j] - b.betas[j]).abs() < 1e-10);
        }
    }

    #[test]
    fn degenerate_tasks_are_flagged_not_fatal() {
        let (n, p) = (50usize, 3usize);
        let mut f = stream(3, n * p);
        // Column 2 is a copy of column 0: singular without a penalty.
        for i in 0..n {
            f[i * p + 2] = f[i * p];
        }
        let y = stream(4, n);
        let rows: Vec<usize> = (0..n).collect();
        let mut all = rows.clone();
        all.extend_from_slice(&rows);
        let res = ridge_batch(
            &f,
            n,
            p,
            &y,
            &all,
            &[0, n, 2 * n],
            &[0.0, 1.0],
            false,
            true,
            None,
        )
        .unwrap();
        assert!(
            !res.ok[0],
            "alpha = 1e-12 on a singular Gram must be declined"
        );
        assert!(res.ok[1]);
        assert!(ridge_batch(&f, n, p, &y, &rows, &[0, n], &[-1.0], false, true, None).is_err());
        assert!(ridge_batch(&f, n, p, &y, &[n], &[0, 1], &[1.0], false, true, None).is_err());
    }
}
