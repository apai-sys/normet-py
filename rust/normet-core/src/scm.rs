//! Synthetic-control kernels built on Accelerate/AMX DGEMM ([`crate::blas`]).
//!
//! Each kernel mirrors a numpy routine in `normet.causal` step for step, so the
//! Python layer can swap one for the other; the products move to [`dgemm`]
//! (AMX on Apple Silicon) and the per-element passes fuse into single loops.
//!
//! - [`soft_threshold_gram`] / [`mcnnm_core`]: singular-value soft-thresholding
//!   of a tall-skinny `T x N` panel through its `N x N` Gram matrix
//!   (`variants._soft_threshold_svd`, `variants._mcnnm_core`).
//! - [`ridge_loo_augment`]: exact leave-one-out alpha selection and augmented
//!   ridge predictions for every timestamp at once (`scm._ridge_augment`).
//! - [`simplex_weights_fista`]: FISTA with adaptive restart on the probability
//!   simplex (`_common.solve_simplex_weights_fast`).

use rayon::prelude::*;

use crate::blas::{dgemm, dgemv, gram_cols, gram_rows, TALL_BLOCK_ROWS};
use crate::symeig::sym_eigh;

/// Rows per parallel block for the element-wise passes over a `T x N` panel.
const ROW_BLOCK: usize = 512;

/// Summary of one soft-thresholding step.
#[derive(Clone, Copy, Debug)]
pub struct SvtInfo {
    /// Largest singular value of the input.
    pub sigma_max: f64,
    /// Number of singular values above the threshold.
    pub rank: usize,
}

/// `out = U diag(max(s - lam, 0)) V^T` for `m = U diag(s) V^T` (`rows x cols`, row-major).
///
/// Works on the Gram matrix of the shorter side: `G = M^T M` (or `M M^T`) is
/// formed by DGEMM, diagonalised by [`sym_eigh`], and the shrinkage is applied
/// as `M V_k diag(f) V_k^T` with `f = (s - lam) / s` over the `k` kept vectors.
/// Forming `G` squares the condition number, so the result carries a relative
/// error of order `eps * (sigma_max / lam)^2`; callers keep `lam / sigma_max`
/// above a floor (see [`mcnnm_core`]).
pub fn soft_threshold_gram(
    m: &[f64],
    rows: usize,
    cols: usize,
    lam: f64,
    out: &mut [f64],
) -> Result<SvtInfo, String> {
    if m.len() != rows * cols || out.len() != rows * cols {
        return Err("soft_threshold_gram: buffer length does not match rows x cols".to_string());
    }
    if !(lam.is_finite() && lam >= 0.0) {
        return Err(format!(
            "soft_threshold_gram: lam must be finite and >= 0, got {lam}"
        ));
    }
    let p = rows.min(cols);
    if p == 0 {
        out.fill(0.0);
        return Ok(SvtInfo {
            sigma_max: 0.0,
            rank: 0,
        });
    }
    let tall = cols <= rows;
    let mut g = vec![0.0f64; p * p];
    if tall {
        gram_cols(m, rows, cols, &mut g);
    } else {
        gram_rows(m, rows, cols, &mut g);
    }
    let (w, v) = sym_eigh(&g, p)?;
    let sigma_max = w[p - 1].max(0.0).sqrt();

    // Kept eigenvectors, largest first, with their shrinkage factors.
    let kept: Vec<(usize, f64)> = (0..p)
        .rev()
        .filter_map(|k| {
            let s = w[k].max(0.0).sqrt();
            (s > lam).then(|| (k, (s - lam) / s))
        })
        .collect();
    let rank = kept.len();
    if rank == 0 {
        out.fill(0.0);
        return Ok(SvtInfo { sigma_max, rank });
    }
    // vk: p x rank (kept eigenvectors), vkf: the same columns scaled by f.
    let mut vk = vec![0.0f64; p * rank];
    let mut vkf = vec![0.0f64; p * rank];
    for i in 0..p {
        for (c, &(k, f)) in kept.iter().enumerate() {
            let x = v[i * p + k];
            vk[i * rank + c] = x;
            vkf[i * rank + c] = x * f;
        }
    }
    if tall {
        // out = (M V_k) (V_k diag f)^T, one independent pair of DGEMMs per row
        // block so the blocks spread over the AMX units of every CPU cluster.
        out.par_chunks_mut(TALL_BLOCK_ROWS * cols)
            .zip(m.par_chunks(TALL_BLOCK_ROWS * cols))
            .for_each(|(ob, mb)| {
                let r = mb.len() / cols;
                let mut mv = vec![0.0f64; r * rank];
                dgemm(false, false, r, rank, cols, 1.0, mb, &vk, 0.0, &mut mv);
                dgemm(false, true, r, cols, rank, 1.0, &mv, &vkf, 0.0, ob);
            });
    } else {
        // out = (U_k diag f) (U_k^T M) : (rows x rank)(rank x rows)(rows x cols).
        let mut um = vec![0.0f64; rank * cols];
        dgemm(true, false, rank, cols, rows, 1.0, &vk, m, 0.0, &mut um);
        dgemm(false, false, rows, cols, rank, 1.0, &vkf, &um, 0.0, out);
    }
    Ok(SvtInfo { sigma_max, rank })
}

/// Outcome of [`mcnnm_core`].
#[derive(Clone, Debug)]
pub struct McnnmResult {
    /// Completed panel `L + fixed effects`, `T x N` row-major.
    pub fitted: Vec<f64>,
    /// Zero-based index of the last iteration run.
    pub last_iter: usize,
    pub converged: bool,
    /// Relative change of `L` at the last iteration.
    pub last_diff: f64,
}

/// Soft-Impute MC-NNM with optional two-way fixed effects (Athey et al. 2021).
///
/// Step-for-step port of `normet.causal.variants._mcnnm_core` for the dense
/// path: `y` is `T x N` row-major (any value where `mask` is false), `mask`
/// marks the observed cells. Returns an error, so the caller can fall back
/// to the LAPACK path, when an observed value is non-finite or when `lam`
/// drops below `min_lam_ratio * sigma_max` at some iteration (the Gram
/// route's accuracy floor, see [`soft_threshold_gram`]).
pub fn mcnnm_core(
    y: &[f64],
    mask: &[bool],
    t_len: usize,
    n_units: usize,
    lam: f64,
    max_iter: usize,
    tol: f64,
    with_unit_fe: bool,
    with_time_fe: bool,
    min_lam_ratio: f64,
) -> Result<McnnmResult, String> {
    let tn = t_len * n_units;
    if y.len() != tn || mask.len() != tn {
        return Err("mcnnm_core: y and mask must both be T x N".to_string());
    }
    if !(lam.is_finite() && lam >= 0.0) {
        return Err(format!(
            "mcnnm_core: lam must be finite and >= 0, got {lam}"
        ));
    }
    if y.iter().zip(mask).any(|(v, &m)| m && !v.is_finite()) {
        return Err("mcnnm_core: observed cells must be finite".to_string());
    }
    let n = n_units;

    let mut col_cnt = vec![0.0f64; n];
    let mut row_cnt = vec![0.0f64; t_len];
    for t in 0..t_len {
        for j in 0..n {
            if mask[t * n + j] {
                col_cnt[j] += 1.0;
                row_cnt[t] += 1.0;
            }
        }
    }

    let mut unit_fe = vec![0.0f64; n];
    let mut time_fe = vec![0.0f64; t_len];
    let mut time_next = vec![0.0f64; t_len];
    let mut l = vec![0.0f64; tn];
    let mut l_new = vec![0.0f64; tn];
    let mut fitted_prev = vec![0.0f64; tn];
    let mut target = vec![0.0f64; tn];
    let mut last_diff = f64::INFINITY;
    let mut converged = false;
    let mut last_iter = 0usize;
    let mut r0_norm = 0.0f64;

    let y_scale = y
        .iter()
        .zip(mask)
        .filter(|(_, &m)| m)
        .fold(0.0f64, |acc, (&v, _)| acc.max(v.abs()))
        .max(1.0);
    let fe_tol = 1e-11 * y_scale;
    let fe_sweeps = if with_unit_fe && with_time_fe { 64usize } else { 1usize };

    for it in 0..max_iter {
        last_iter = it;
        for _fe_it in 0..fe_sweeps {
            let mut max_fe_delta = 0.0f64;
            if with_unit_fe {
                // unit_fe[j] = masked column mean of (y - L) - time_fe[t].
                let col_sum = y
                    .par_chunks(ROW_BLOCK * n)
                    .zip(mask.par_chunks(ROW_BLOCK * n))
                    .zip(l.par_chunks(ROW_BLOCK * n))
                    .enumerate()
                    .map(|(b, ((yb, mb), lb))| {
                        let mut acc = vec![0.0f64; n];
                        for (r, ((yr, mr), lr)) in
                            yb.chunks(n).zip(mb.chunks(n)).zip(lb.chunks(n)).enumerate()
                        {
                            let tf = time_fe[b * ROW_BLOCK + r];
                            for j in 0..n {
                                if mr[j] {
                                    acc[j] += (yr[j] - lr[j]) - tf;
                                }
                            }
                        }
                        acc
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .fold(vec![0.0f64; n], |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    });
                for j in 0..n {
                    let next_u = if col_cnt[j] > 0.0 {
                        col_sum[j] / col_cnt[j].max(1.0)
                    } else {
                        0.0
                    };
                    max_fe_delta = max_fe_delta.max((next_u - unit_fe[j]).abs());
                    unit_fe[j] = next_u;
                }
            }
            if with_time_fe {
                for t in 0..t_len {
                    let row = t * n;
                    let (yr, mr, lr) = (&y[row..row + n], &mask[row..row + n], &l[row..row + n]);
                    let mut s = 0.0f64;
                    for j in 0..n {
                        if mr[j] {
                            let mut res = yr[j] - lr[j];
                            if with_unit_fe {
                                res -= unit_fe[j];
                            }
                            s += res;
                        }
                    }
                    let next_t = if row_cnt[t] > 0.0 {
                        s / row_cnt[t].max(1.0)
                    } else {
                        0.0
                    };
                    max_fe_delta = max_fe_delta.max((next_t - time_fe[t]).abs());
                    time_next[t] = next_t;
                }
                std::mem::swap(&mut time_fe, &mut time_next);
            }
            if max_fe_delta <= fe_tol {
                break;
            }
        }

        // Assemble target = where(mask, y - fe, L).
        {
            let uf = &unit_fe;
            let tf = &time_fe;
            target
                .par_chunks_mut(ROW_BLOCK * n)
                .enumerate()
                .for_each(|(b, tb)| {
                    for (r, tr) in tb.chunks_mut(n).enumerate() {
                        let t = b * ROW_BLOCK + r;
                        let row = t * n;
                        let (yr, mr, lr) =
                            (&y[row..row + n], &mask[row..row + n], &l[row..row + n]);
                        let tf_t = if with_time_fe { tf[t] } else { 0.0 };
                        for j in 0..n {
                            tr[j] = if mr[j] {
                                let mut fe = tf_t;
                                if with_unit_fe {
                                    fe += uf[j];
                                }
                                yr[j] - fe
                            } else {
                                lr[j]
                            };
                        }
                    }
                });
        }

        if it == 0 {
            r0_norm = target
                .iter()
                .zip(mask)
                .filter(|(_, &m)| m)
                .map(|(&v, _)| v * v)
                .sum::<f64>()
                .sqrt();
        }

        let info = soft_threshold_gram(&target, t_len, n, lam, &mut l_new)?;
        if lam > 0.0 && lam < min_lam_ratio * info.sigma_max {
            return Err(format!(
                "mcnnm_core: lam/sigma_max = {:.3e} is below the Gram-path floor {:.1e}",
                lam / info.sigma_max,
                min_lam_ratio
            ));
        }

        let uf = &unit_fe;
        let tf = &time_fe;
        let (num, l_prev_n2) = l_new
            .par_chunks(ROW_BLOCK * n)
            .zip(l.par_chunks(ROW_BLOCK * n))
            .zip(fitted_prev.par_chunks_mut(ROW_BLOCK * n))
            .enumerate()
            .map(|(b, ((ln_b, lp_b), fp_b))| {
                let mut d2 = 0.0f64;
                let mut ln2 = 0.0f64;
                for (r, ((ln_r, lp_r), fp_r)) in ln_b
                    .chunks(n)
                    .zip(lp_b.chunks(n))
                    .zip(fp_b.chunks_mut(n))
                    .enumerate()
                {
                    let t = b * ROW_BLOCK + r;
                    let tf_t = if with_time_fe { tf[t] } else { 0.0 };
                    for j in 0..n {
                        let mut fit_cur = ln_r[j] + tf_t;
                        if with_unit_fe {
                            fit_cur += uf[j];
                        }
                        let prev = fp_r[j];
                        let d = fit_cur - prev;
                        d2 += d * d;
                        ln2 += lp_r[j] * lp_r[j];
                        fp_r[j] = fit_cur;
                    }
                }
                (d2, ln2)
            })
            .collect::<Vec<_>>()
            .into_iter()
            .fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        let scale_den = l_prev_n2.sqrt().max(r0_norm).max(1e-12);
        let diff = num.sqrt() / scale_den;
        std::mem::swap(&mut l, &mut l_new);
        last_diff = diff;
        if it >= 1 && diff < tol {
            converged = true;
            break;
        }
    }

    // fitted = L + fe.
    let uf = &unit_fe;
    let tf = &time_fe;
    l.par_chunks_mut(n).enumerate().for_each(|(t, lr)| {
        for j in 0..n {
            let mut fe = 0.0f64;
            if with_unit_fe {
                fe += uf[j];
            }
            if with_time_fe {
                fe += tf[t];
            }
            lr[j] += fe;
        }
    });
    Ok(McnnmResult {
        fitted: l,
        last_iter,
        converged,
        last_diff,
    })
}

/// Outcome of [`ridge_loo_augment`], each indexed by timestamp.
#[derive(Clone, Debug)]
pub struct RidgeAugment {
    pub alpha_sel: Vec<f64>,
    pub m_treated: Vec<f64>,
    /// `T x J` row-major.
    pub m_donors: Vec<f64>,
}

/// Batched augmented-ridge predictions with exact LOO alpha selection per timestamp.
///
/// Port of `normet.causal.scm._ridge_augment` after its SVD: `y` is the
/// `T x J` donor panel, `u` (`J x r`) and `s` (`r`) come from the SVD of the
/// donor-centred pre-period design, and `g = (x_treated - x_mean) V` (`r`).
/// For each timestamp `t` and alpha `a` the LOO score is
/// `mean_j ((yc_tj - [U diag(d_a) U^T yc_t]_j) / den_aj)^2` with
/// `d_a = s^2 / (s^2 + a)` and `den_aj = max(1 - 1/J - sum_k U_jk^2 d_ak, eps)`.
/// The fits for every alpha come from one `(A * rows) x r x J` DGEMM per
/// block of timestamps.
pub fn ridge_loo_augment(
    y: &[f64],
    t_len: usize,
    n_donors: usize,
    u: &[f64],
    rank: usize,
    s: &[f64],
    g: &[f64],
    alphas: &[f64],
) -> Result<RidgeAugment, String> {
    let j_n = n_donors;
    let n_alpha = alphas.len();
    if y.len() != t_len * j_n || u.len() != j_n * rank || s.len() != rank || g.len() != rank {
        return Err("ridge_loo_augment: input shapes do not agree".to_string());
    }
    if n_alpha == 0 {
        return Err("ridge_loo_augment: alphas must be non-empty".to_string());
    }
    if j_n == 0 {
        return Err("ridge_loo_augment: need at least one donor".to_string());
    }
    let eps = f64::EPSILON;
    let s2: Vec<f64> = s.iter().map(|v| v * v).collect();
    // d[a * r + k] and den[a * J + j].
    let mut d = vec![0.0f64; n_alpha * rank];
    let mut den = vec![0.0f64; n_alpha * j_n];
    let base = 1.0 - 1.0 / (j_n as f64);
    for (a, &alpha) in alphas.iter().enumerate() {
        for k in 0..rank {
            d[a * rank + k] = s2[k] / (s2[k] + alpha);
        }
        for j in 0..j_n {
            let mut lev = 0.0f64;
            for k in 0..rank {
                let ujk = u[j * rank + k];
                lev += ujk * ujk * d[a * rank + k];
            }
            den[a * j_n + j] = (base - lev).max(eps);
        }
    }

    let mut alpha_sel = vec![0.0f64; t_len];
    let mut m_treated = vec![0.0f64; t_len];
    let mut m_donors = vec![0.0f64; t_len * j_n];
    if t_len == 0 {
        return Ok(RidgeAugment {
            alpha_sel,
            m_treated,
            m_donors,
        });
    }
    // About 4096 stacked (alpha, t) rows per DGEMM keeps each block's buffers in L2.
    let block = (4096 / n_alpha).clamp(8, 512);
    let inv_j = 1.0 / (j_n as f64);

    alpha_sel
        .par_chunks_mut(block)
        .zip(m_treated.par_chunks_mut(block))
        .zip(m_donors.par_chunks_mut(block * j_n))
        .enumerate()
        .for_each(|(bi, ((a_out, mt_out), md_out))| {
            let t0 = bi * block;
            let rows = a_out.len();
            let yb = &y[t0 * j_n..(t0 + rows) * j_n];
            let mut ymean = vec![0.0f64; rows];
            let mut yc = vec![0.0f64; rows * j_n];
            for i in 0..rows {
                let yr = &yb[i * j_n..(i + 1) * j_n];
                let mu = yr.iter().sum::<f64>() * inv_j;
                ymean[i] = mu;
                for j in 0..j_n {
                    yc[i * j_n + j] = yr[j] - mu;
                }
            }
            // C = Yc U : rows x r  (C^T is numpy's U^T Bc for this block).
            let mut c = vec![0.0f64; rows * rank];
            dgemm(false, false, rows, rank, j_n, 1.0, &yc, u, 0.0, &mut c);
            // E[a, i, k] = C[i, k] d[a, k]; F = E U^T : (A rows) x J.
            let mut e = vec![0.0f64; n_alpha * rows * rank];
            for a in 0..n_alpha {
                let da = &d[a * rank..(a + 1) * rank];
                for i in 0..rows {
                    let dst = &mut e[(a * rows + i) * rank..(a * rows + i + 1) * rank];
                    let src = &c[i * rank..(i + 1) * rank];
                    for k in 0..rank {
                        dst[k] = src[k] * da[k];
                    }
                }
            }
            let mut f = vec![0.0f64; n_alpha * rows * j_n];
            dgemm(
                false,
                true,
                n_alpha * rows,
                j_n,
                rank,
                1.0,
                &e,
                u,
                0.0,
                &mut f,
            );

            for i in 0..rows {
                let yci = &yc[i * j_n..(i + 1) * j_n];
                // numpy argmin: first minimum, and the first NaN wins outright.
                let mut best_a = 0usize;
                let mut best = f64::INFINITY;
                for a in 0..n_alpha {
                    let fi = &f[(a * rows + i) * j_n..(a * rows + i + 1) * j_n];
                    let dn = &den[a * j_n..(a + 1) * j_n];
                    let mut acc = 0.0f64;
                    for j in 0..j_n {
                        let q = (yci[j] - fi[j]) / dn[j];
                        acc += q * q;
                    }
                    let score = acc * inv_j;
                    if score.is_nan() {
                        best_a = a;
                        break;
                    }
                    if a == 0 || score < best {
                        best = score;
                        best_a = a;
                    }
                }
                let alpha = alphas[best_a];
                a_out[i] = alpha;
                let fi = &f[(best_a * rows + i) * j_n..(best_a * rows + i + 1) * j_n];
                for j in 0..j_n {
                    md_out[i * j_n + j] = fi[j] + ymean[i];
                }
                let ci = &c[i * rank..(i + 1) * rank];
                let mut acc = 0.0f64;
                for k in 0..rank {
                    acc += g[k] * (s[k] / (s2[k] + alpha)) * ci[k];
                }
                mt_out[i] = ymean[i] + acc;
            }
        });
    Ok(RidgeAugment {
        alpha_sel,
        m_treated,
        m_donors,
    })
}

/// Euclidean projection onto the probability simplex.
///
/// Same projection as `normet.causal._common.project_simplex` (Duchi et al.
/// 2008), found without sorting by Michelot's (1986) support search: drop the
/// entries at or below `theta = (sum(support) - 1) / |support|` until the
/// support stops shrinking. `theta` only grows, so a dropped entry never
/// returns, and the largest entry always stays because `theta < max`. The
/// passes shrink fast, so the cost is close to linear where the sort was
/// `O(n log n)`; `theta` differs from the sorted running sum only in rounding.
fn project_simplex(v: &[f64], scratch: &mut Vec<f64>, out: &mut [f64]) -> Result<(), String> {
    let n = v.len();
    if n == 0 {
        return Err("Cannot project an empty vector onto the simplex.".to_string());
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err("Input vector contains non-finite values.".to_string());
    }
    if n == 1 {
        out[0] = 1.0;
        return Ok(());
    }
    scratch.clear();
    scratch.extend_from_slice(v);
    let mut theta = (scratch.iter().sum::<f64>() - 1.0) / (n as f64);
    loop {
        let mut kept = 0usize;
        let mut kept_sum = 0.0f64;
        for i in 0..scratch.len() {
            let x = scratch[i];
            if x > theta {
                scratch[kept] = x;
                kept += 1;
                kept_sum += x;
            }
        }
        if kept == scratch.len() {
            break;
        }
        if kept == 0 {
            // Only reachable through rounding at extreme magnitudes.
            return project_simplex_sorted(v, scratch, out);
        }
        scratch.truncate(kept);
        theta = (kept_sum - 1.0) / (kept as f64);
    }
    write_projection(v, theta, out);
    Ok(())
}

/// Sort-based Duchi projection (the arithmetic of the numpy version).
fn project_simplex_sorted(v: &[f64], sorted: &mut Vec<f64>, out: &mut [f64]) -> Result<(), String> {
    sorted.clear();
    sorted.extend_from_slice(v);
    sorted.sort_unstable_by(|a, b| b.total_cmp(a));
    let mut run = 0.0f64;
    let mut rho = 0usize;
    let mut theta_num = sorted[0] - 1.0;
    for (i, &ui) in sorted.iter().enumerate() {
        run += ui;
        let cssv = run - 1.0;
        if ui - cssv / ((i + 1) as f64) > 0.0 {
            rho = i;
            theta_num = cssv;
        }
    }
    write_projection(v, theta_num / ((rho + 1) as f64), out);
    Ok(())
}

/// `out = max(v - theta, 0)`, renormalised to sum to one (uniform if all zero).
fn write_projection(v: &[f64], theta: f64, out: &mut [f64]) {
    let mut total = 0.0f64;
    for (o, &x) in out.iter_mut().zip(v) {
        *o = (x - theta).max(0.0);
        total += *o;
    }
    if total > 0.0 {
        for o in out.iter_mut() {
            *o /= total;
        }
    } else {
        out.fill(1.0 / (v.len() as f64));
    }
}

/// Largest Gram dimension [`simplex_weights_fista`] diagonalises for its step size.
pub const FISTA_MAX_GRAM_DIM: usize = 1024;

/// FISTA with adaptive restart for `min ||y - X w||^2 + l2 ||w||^2` on the simplex.
///
/// Port of `normet.causal._common.solve_simplex_weights_fast` (`X: n x J`,
/// row-major). The Lipschitz constant comes from the largest eigenvalue of
/// the smaller Gram matrix, and when `n >= J` the iterations run on
/// `X^T X` / `X^T y` formed once by DGEMM, as the numpy version does. Errors
/// when the input is non-finite or both sides exceed [`FISTA_MAX_GRAM_DIM`].
pub fn simplex_weights_fista(
    x: &[f64],
    n: usize,
    j_n: usize,
    y: &[f64],
    l2: f64,
    max_iter: usize,
    tol: f64,
) -> Result<Vec<f64>, String> {
    if x.len() != n * j_n || y.len() != n {
        return Err("simplex_weights_fista: X must be n x J and y length n".to_string());
    }
    if l2 < 0.0 || !l2.is_finite() {
        return Err(format!("l2_penalty must be non-negative, got {l2}"));
    }
    if j_n == 0 {
        return Err("Design matrix X has zero columns.".to_string());
    }
    if j_n == 1 {
        return Ok(vec![1.0]);
    }
    if x.iter().chain(y).any(|v| !v.is_finite()) {
        return Err("simplex_weights_fista: X and y must be finite".to_string());
    }
    let use_gram = n >= j_n;
    let p = n.min(j_n);
    if p > FISTA_MAX_GRAM_DIM {
        return Err(format!(
            "simplex_weights_fista: Gram dimension {p} is too large"
        ));
    }
    let uniform = vec![1.0 / (j_n as f64); j_n];

    // Project out the row-mean common mode across donors: for every w on the
    // simplex (sum_j w_j = 1), X w - y == (X - xbar 1^T) w - (y - xbar).
    // Removing xbar 1^T eliminates Lipschitz inflation from regional/seasonal
    // common modes orthogonal to the simplex tangent space {1^T d = 0}.
    let inv_j = 1.0 / (j_n as f64);
    let mut xc = vec![0.0f64; n * j_n];
    let mut yc = vec![0.0f64; n];
    for r in 0..n {
        let row = &x[r * j_n..(r + 1) * j_n];
        let mu = row.iter().sum::<f64>() * inv_j;
        let dst = &mut xc[r * j_n..(r + 1) * j_n];
        for c in 0..j_n {
            dst[c] = row[c] - mu;
        }
        yc[r] = y[r] - mu;
    }
    let x = xc.as_slice();
    let y = yc.as_slice();

    let mut gram = Vec::new();
    let lam_max = if p == 0 {
        0.0
    } else if use_gram {
        gram = vec![0.0f64; j_n * j_n];
        gram_cols(x, n, j_n, &mut gram);
        *sym_eigh(&gram, j_n)?.0.last().unwrap_or(&0.0)
    } else {
        let mut h = vec![0.0f64; n * n];
        gram_rows(x, n, j_n, &mut h);
        *sym_eigh(&h, n)?.0.last().unwrap_or(&0.0)
    };
    let lip = 2.0 * (lam_max.max(0.0) + l2);
    if lip <= 1e-12 {
        return Ok(uniform);
    }
    let step = 1.0 / lip;

    let mut xty = vec![0.0f64; j_n];
    let mut yty = 0.0f64;
    if use_gram {
        dgemv(true, n, j_n, 1.0, x, y, 0.0, &mut xty);
        yty = y.iter().map(|v| v * v).sum();
    }
    let mut resid = vec![0.0f64; n];
    // out <- X^T (X z - y), leaving the residual in `resid` (no-Gram path).
    let mut apply_normal = |z: &[f64], out: &mut [f64]| {
        resid.copy_from_slice(y);
        dgemv(false, n, j_n, 1.0, x, z, -1.0, &mut resid);
        dgemv(true, n, j_n, 1.0, x, &resid, 0.0, out);
    };
    let gram_mv = |z: &[f64], out: &mut [f64]| {
        dgemv(false, j_n, j_n, 1.0, &gram, z, 0.0, out);
    };
    let mut obj_resid = vec![0.0f64; n];
    let mut objective_resid = |w: &[f64]| -> f64 {
        obj_resid.copy_from_slice(y);
        dgemv(false, n, j_n, 1.0, x, w, -1.0, &mut obj_resid);
        obj_resid.iter().map(|r| r * r).sum()
    };
    let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();

    let mut w = uniform.clone();
    let mut z = w.clone();
    let mut t = 1.0f64;
    let mut f_prev = f64::INFINITY;
    let mut grad = vec![0.0f64; j_n];
    let mut tmp = vec![0.0f64; j_n];
    let mut w_next = vec![0.0f64; j_n];
    let mut sorted = Vec::with_capacity(j_n);

    for it in 0..max_iter {
        if use_gram {
            gram_mv(&z, &mut grad);
            for k in 0..j_n {
                grad[k] = 2.0 * ((grad[k] - xty[k]) + l2 * z[k]);
            }
        } else {
            apply_normal(&z, &mut grad);
            for k in 0..j_n {
                grad[k] = 2.0 * (grad[k] + l2 * z[k]);
            }
        }
        for k in 0..j_n {
            tmp[k] = z[k] - step * grad[k];
        }
        project_simplex(&tmp, &mut sorted, &mut w_next)?;
        let diff = w_next
            .iter()
            .zip(&w)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        let pg_diff = w_next
            .iter()
            .zip(&z)
            .fold(0.0f64, |m, (a, b)| m.max((a - b).abs()));
        if diff <= tol * 0.1 || (diff <= tol && it % 5 == 0) {
            let f_cur = if use_gram {
                gram_mv(&w_next, &mut tmp);
                yty - 2.0 * dot(&w_next, &xty) + dot(&w_next, &tmp) + l2 * dot(&w_next, &w_next)
            } else {
                objective_resid(&w_next) + l2 * dot(&w_next, &w_next)
            };
            if (f_prev - f_cur).abs() <= tol * f_cur.abs().max(1.0)
                && diff <= 1e-7
                && pg_diff <= tol.sqrt().min(1e-7)
            {
                w.copy_from_slice(&w_next);
                break;
            }
            f_prev = f_cur;
        }
        let restart = z
            .iter()
            .zip(&w_next)
            .zip(&w)
            .map(|((zk, wn), wk)| (zk - wn) * (wn - wk))
            .sum::<f64>()
            > 0.0;
        if restart {
            z.copy_from_slice(&w_next);
            t = 1.0;
        } else {
            let t_next = 0.5 * (1.0 + (1.0 + 4.0 * t * t).sqrt());
            let mom = (t - 1.0) / t_next;
            for k in 0..j_n {
                z[k] = w_next[k] + mom * (w_next[k] - w[k]);
            }
            t = t_next;
        }
        w.copy_from_slice(&w_next);
    }

    let mut total = 0.0f64;
    for v in w.iter_mut() {
        *v = v.max(0.0);
        total += *v;
    }
    if total > 0.0 {
        for v in w.iter_mut() {
            *v /= total;
        }
        Ok(w)
    } else {
        Ok(uniform)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random stream (splitmix64 -> uniform(-1, 1)).
    fn stream(seed: u64, len: usize) -> Vec<f64> {
        let mut st = seed;
        (0..len)
            .map(|_| {
                st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = st;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                z ^= z >> 31;
                (z >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
            })
            .collect()
    }

    /// Low-rank-plus-noise `rows x cols` matrix.
    fn low_rank(rows: usize, cols: usize, rank: usize, seed: u64) -> Vec<f64> {
        let a = stream(seed, rows * rank);
        let b = stream(seed + 1, rank * cols);
        let noise = stream(seed + 2, rows * cols);
        let mut m = vec![0.0; rows * cols];
        dgemm(false, false, rows, cols, rank, 1.0, &a, &b, 0.0, &mut m);
        for (x, e) in m.iter_mut().zip(noise) {
            *x += 0.05 * e;
        }
        m
    }

    #[test]
    fn svt_with_zero_lambda_reproduces_input() {
        for &(r, c) in &[(60usize, 9usize), (9, 60)] {
            let m = low_rank(r, c, 9, 3);
            let mut out = vec![0.0; r * c];
            let info = soft_threshold_gram(&m, r, c, 0.0, &mut out).unwrap();
            assert_eq!(info.rank, 9);
            for (x, y) in out.iter().zip(&m) {
                assert!((x - y).abs() < 1e-10, "{x} vs {y}");
            }
        }
    }

    #[test]
    fn svt_shrinks_singular_values_by_lambda() {
        // Construct M = sum_k s_k u_k v_k^T with known orthonormal factors.
        let (r, c) = (40usize, 4usize);
        let svals = [10.0, 5.0, 2.0, 0.5];
        let lam = 1.0;
        // Orthonormal u_k: sparse disjoint supports; v_k: unit basis vectors.
        let mut m = vec![0.0; r * c];
        for k in 0..c {
            for i in (k * 10)..(k * 10 + 10) {
                m[i * c + k] = svals[k] / 10f64.sqrt();
            }
        }
        let mut out = vec![0.0; r * c];
        let info = soft_threshold_gram(&m, r, c, lam, &mut out).unwrap();
        assert_eq!(info.rank, 3);
        assert!((info.sigma_max - 10.0).abs() < 1e-12);
        for k in 0..c {
            let want = (svals[k] - lam).max(0.0) / 10f64.sqrt();
            for i in (k * 10)..(k * 10 + 10) {
                assert!((out[i * c + k] - want).abs() < 1e-12);
            }
        }
    }

    #[test]
    fn mcnnm_without_missing_cells_converges_and_matches_fe_identity() {
        let (t, n) = (80usize, 6usize);
        let y = low_rank(t, n, 2, 11);
        let mask = vec![true; t * n];
        let res = mcnnm_core(&y, &mask, t, n, 0.5, 3000, 1e-7, true, true, 1e-3).unwrap();
        assert!(res.converged);
        assert!(res.fitted.iter().all(|v| v.is_finite()));
        // Rank-reduced plus fixed effects stays close to the observed panel.
        let mse: f64 = res
            .fitted
            .iter()
            .zip(&y)
            .map(|(a, b)| (a - b) * (a - b))
            .sum::<f64>()
            / (t * n) as f64;
        assert!(mse < 0.05, "mse {mse}");
    }

    #[test]
    fn mcnnm_rejects_tiny_lambda_and_nonfinite_observed() {
        let (t, n) = (30usize, 4usize);
        let y = low_rank(t, n, 2, 5);
        let mask = vec![true; t * n];
        assert!(mcnnm_core(&y, &mask, t, n, 1e-12, 10, 1e-6, false, false, 1e-3).is_err());
        let mut bad = y.clone();
        bad[3] = f64::NAN;
        assert!(mcnnm_core(&bad, &mask, t, n, 0.1, 10, 1e-6, true, true, 1e-3).is_err());
        let mut mask2 = mask.clone();
        mask2[3] = false;
        assert!(mcnnm_core(&bad, &mask2, t, n, 0.1, 10, 1e-6, true, true, 1e-3).is_ok());
    }

    /// Plain numpy-style reference for `ridge_loo_augment` on a tiny panel.
    #[test]
    fn ridge_loo_matches_direct_formula() {
        let (t, j, r) = (17usize, 5usize, 3usize);
        let y = stream(21, t * j);
        // Orthonormal columns: u_k = e_k (r <= J).
        let mut u = vec![0.0; j * r];
        for k in 0..r {
            u[k * r + k] = 1.0;
        }
        let s = vec![3.0, 1.5, 0.4];
        let g = vec![0.2, -0.7, 1.1];
        let alphas = vec![0.1, 1.0, 10.0];
        let out = ridge_loo_augment(&y, t, j, &u, r, &s, &g, &alphas).unwrap();
        for ti in 0..t {
            let row = &y[ti * j..(ti + 1) * j];
            let mu = row.iter().sum::<f64>() / j as f64;
            let yc: Vec<f64> = row.iter().map(|v| v - mu).collect();
            let c: Vec<f64> = (0..r)
                .map(|k| (0..j).map(|jj| u[jj * r + k] * yc[jj]).sum())
                .collect();
            let mut best = (f64::INFINITY, 0usize);
            for (ai, &a) in alphas.iter().enumerate() {
                let d: Vec<f64> = s.iter().map(|sv| sv * sv / (sv * sv + a)).collect();
                let mut loo = 0.0;
                for jj in 0..j {
                    let fit: f64 = (0..r).map(|k| u[jj * r + k] * d[k] * c[k]).sum();
                    let lev: f64 = (0..r).map(|k| u[jj * r + k].powi(2) * d[k]).sum();
                    let den = (1.0 - 1.0 / j as f64 - lev).max(f64::EPSILON);
                    loo += ((yc[jj] - fit) / den).powi(2);
                }
                loo /= j as f64;
                if loo < best.0 {
                    best = (loo, ai);
                }
            }
            let a = alphas[best.1];
            assert_eq!(out.alpha_sel[ti], a);
            let d: Vec<f64> = s.iter().map(|sv| sv * sv / (sv * sv + a)).collect();
            for jj in 0..j {
                let fit: f64 = (0..r).map(|k| u[jj * r + k] * d[k] * c[k]).sum::<f64>() + mu;
                assert!((out.m_donors[ti * j + jj] - fit).abs() < 1e-12);
            }
            let mt: f64 = mu
                + (0..r)
                    .map(|k| g[k] * s[k] / (s[k] * s[k] + a) * c[k])
                    .sum::<f64>();
            assert!((out.m_treated[ti] - mt).abs() < 1e-12);
        }
    }

    #[test]
    fn simplex_projection_matches_duchi() {
        let mut sorted = Vec::new();
        let mut out = vec![0.0; 4];
        project_simplex(&[0.5, 0.2, -0.3, 0.9], &mut sorted, &mut out).unwrap();
        // theta = (0.9 + 0.5 + 0.2 - 1) / 3 = 0.2
        let want = [0.3, 0.0, 0.0, 0.7];
        for (a, b) in out.iter().zip(want) {
            assert!((a - b).abs() < 1e-15);
        }
        assert!(project_simplex(&[1.0, f64::NAN], &mut sorted, &mut out[..2]).is_err());

        // Support search and sorted running sum give the same projection.
        for (seed, len, scale) in [
            (1u64, 9usize, 1.0),
            (2, 500, 0.01),
            (3, 8760, 3.0),
            (4, 64, 1e-9),
        ] {
            let v: Vec<f64> = stream(seed, len).iter().map(|x| x * scale).collect();
            let mut a = vec![0.0; len];
            let mut b = vec![0.0; len];
            project_simplex(&v, &mut sorted, &mut a).unwrap();
            project_simplex_sorted(&v, &mut sorted, &mut b).unwrap();
            for (x, y) in a.iter().zip(&b) {
                assert!((x - y).abs() < 1e-14, "len {len}: {x} vs {y}");
            }
        }
        // Ties at the threshold and all-equal inputs.
        project_simplex(&[0.25; 4], &mut sorted, &mut out).unwrap();
        assert!(out.iter().all(|&x| (x - 0.25).abs() < 1e-15));
        project_simplex(&[2.0, 2.0, -5.0, -5.0], &mut sorted, &mut out).unwrap();
        assert_eq!(out, [0.5, 0.5, 0.0, 0.0]);
    }

    #[test]
    fn fista_recovers_planted_simplex_weights() {
        for &(n, j) in &[(400usize, 6usize), (5, 40)] {
            let x = stream(7, n * j);
            let mut w_true = vec![0.0; j];
            w_true[1] = 0.6;
            w_true[3] = 0.4;
            let y: Vec<f64> = x
                .chunks(j)
                .map(|r| r.iter().zip(&w_true).map(|(a, b)| a * b).sum())
                .collect();
            let w = simplex_weights_fista(&x, n, j, &y, 0.0, 5000, 1e-12).unwrap();
            assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
            assert!(w.iter().all(|&v| v >= 0.0));
            // Objective at the solution is no worse than at the planted point.
            let obj = |w: &[f64]| -> f64 {
                x.chunks(j)
                    .zip(&y)
                    .map(|(r, yi)| (r.iter().zip(w).map(|(a, b)| a * b).sum::<f64>() - yi).powi(2))
                    .sum()
            };
            let uniform = vec![1.0 / j as f64; j];
            assert!(obj(&w) <= 1e-4 * obj(&uniform), "n={n} j={j}: {}", obj(&w));
                if n > j {
                    for k in 0..j {
                        assert!((w[k] - w_true[k]).abs() < 1e-6, "w[{k}]={}", w[k]);
                    }
                }
            }
        }

        #[test]
        fn mcnnm_unbalanced_block_mask_pure_2fe_has_zero_spurious_bias() {
            // Regression test for S1: pure two-way fixed effects Y_{t,j} = alpha_j + beta_t
            // with post-treatment treated block masked out (unbalanced mask).
            let (t_pre, t_post, j_donors) = (20usize, 10usize, 4usize);
            let t_tot = t_pre + t_post;
            let n = j_donors + 1;
            let mut y = vec![0.0f64; t_tot * n];
            let mut mask = vec![true; t_tot * n];
            for t in 0..t_tot {
                let beta_t = if t < t_pre { 0.0 } else { 20.0 };
                for j in 0..j_donors {
                    y[t * n + j] = beta_t;
                }
                y[t * n + j_donors] = 30.0 + beta_t;
                if t >= t_pre {
                    mask[t * n + j_donors] = false;
                }
            }
            let res =
                mcnnm_core(&y, &mask, t_tot, n, 100.0, 300, 1e-6, true, true, 1e-3).unwrap();
            assert!(res.converged);
            assert!(res.last_iter >= 1);
            for t in 0..t_tot {
                let err = (y[t * n + j_donors] - res.fitted[t * n + j_donors]).abs();
                assert!(err < 1e-10, "t={t}: err={err}");
            }
        }

        #[test]
        fn fista_recovers_weights_under_dominant_common_mode() {
            // Regression test for S3a: huge common row factor across donors must not stall FISTA.
            let (n, j) = (25usize, 85usize);
            let common = stream(101, n);
            let idiosyncratic = stream(202, n * j);
            let mut x = vec![0.0f64; n * j];
            for r in 0..n {
                for c in 0..j {
                    x[r * j + c] = 500.0 * common[r] + 0.05 * idiosyncratic[r * j + c];
                }
            }
            let y: Vec<f64> = (0..n).map(|r| x[r * j]).collect();
            let w = simplex_weights_fista(&x, n, j, &y, 0.0, 2000, 1e-9).unwrap();
            let mse: f64 = (0..n)
                .map(|r| {
                    let pred: f64 = (0..j).map(|c| x[r * j + c] * w[c]).sum();
                    (pred - y[r]).powi(2)
                })
                .sum::<f64>()
                / (n as f64);
            assert!(mse < 1e-10, "common-mode FISTA stalled with mse={mse}");
        }
    }
