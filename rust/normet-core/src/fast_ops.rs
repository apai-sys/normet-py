#![forbid(unsafe_code)]
//! Fast numerical statistical kernels for normet:
//! - Exact $O(n \log n)$ Mann-Kendall $S$ statistic and tie correction;
//! - Prefix-sum parallel moving/residual block-bootstrap OLS trend slopes;
//! - Parallel exact Euclidean kNN search;
//! - 1D Rauch-Tung-Striebel (RTS) Kalman smoother for latent BLH fusion.

use rayon::prelude::*;
use std::cmp::Ordering;

/// Exact $O(n \log n)$ Mann-Kendall $S$ statistic and tie correction term
/// $\sum_g t_g (t_g - 1) (2 t_g + 5)$ matching `normet.analysis.trend._s_statistic`
/// bit-for-bit on any finite slice.
pub fn mann_kendall_s(y: &[f64]) -> (i64, u64) {
    let n = y.len();
    if n < 2 {
        return (0, 0);
    }

    // Count ties in O(n log n) via sorted copy.
    let mut sorted = y.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mut tie_pairs: u64 = 0;
    let mut tie_var: u64 = 0;
    let mut i = 0;
    while i < n {
        let mut j = i + 1;
        while j < n && sorted[j] == sorted[i] {
            j += 1;
        }
        let g = (j - i) as u64;
        if g > 1 {
            tie_pairs += g * (g - 1) / 2;
            tie_var += g * (g - 1) * (2 * g + 5);
        }
        i = j;
    }

    // Count strict inversions (i < j with y[i] > y[j]) via iterative merge sort.
    let mut buf = y.to_vec();
    let mut tmp = vec![0.0f64; n];
    let mut inversions: u64 = 0;
    let mut width = 1usize;
    while width < n {
        let mut lo = 0;
        while lo < n {
            let mid = (lo + width).min(n);
            let hi = (lo + 2 * width).min(n);
            let (mut a, mut b, mut k) = (lo, mid, lo);
            while a < mid && b < hi {
                if buf[a] <= buf[b] {
                    tmp[k] = buf[a];
                    a += 1;
                } else {
                    tmp[k] = buf[b];
                    inversions += (mid - a) as u64;
                    b += 1;
                }
                k += 1;
            }
            while a < mid {
                tmp[k] = buf[a];
                a += 1;
                k += 1;
            }
            while b < hi {
                tmp[k] = buf[b];
                b += 1;
                k += 1;
            }
            buf[lo..hi].copy_from_slice(&tmp[lo..hi]);
            lo += 2 * width;
        }
        width *= 2;
    }

    let total_pairs = (n as u64) * ((n - 1) as u64) / 2;
    let concordant = total_pairs - tie_pairs - inversions;
    let s = (concordant as i64) - (inversions as i64);
    (s, tie_var)
}

/// Fast prefix-sum parallel moving-block bootstrap OLS trend slopes.
///
/// `starts` has shape `(n_bootstrap, n_full_blocks)` row-major, and `rem_starts`
/// has length `n_bootstrap` when `rem_len > 0` (empty otherwise). Using prefix
/// sums makes each bootstrap replicate $O(n / L)$ instead of $O(n)$, while
/// matching the naive concatenation formula to float64 rounding.
pub fn block_bootstrap_ols_moving(
    x: &[f64],
    y: &[f64],
    starts: &[usize],
    n_bootstrap: usize,
    n_full: usize,
    block_len: usize,
    rem_starts: &[usize],
    rem_len: usize,
) -> Result<Vec<f64>, String> {
    let n = x.len();
    if y.len() != n {
        return Err("x and y length mismatch".to_string());
    }
    if starts.len() != n_bootstrap * n_full {
        return Err("starts length mismatch".to_string());
    }
    if rem_len > 0 && rem_starts.len() != n_bootstrap {
        return Err("rem_starts length mismatch".to_string());
    }
    let m = (n_full * block_len + rem_len) as f64;
    if n == 0 || m < 2.0 {
        return Ok(vec![f64::NAN; n_bootstrap]);
    }

    let x_mean = x.iter().sum::<f64>() / (n as f64);
    let y_mean = y.iter().sum::<f64>() / (n as f64);
    let mut px = vec![0.0f64; n + 1];
    let mut py = vec![0.0f64; n + 1];
    let mut pxx = vec![0.0f64; n + 1];
    let mut pxy = vec![0.0f64; n + 1];
    for i in 0..n {
        let xi = x[i] - x_mean;
        let yi = y[i] - y_mean;
        px[i + 1] = px[i] + xi;
        py[i + 1] = py[i] + yi;
        pxx[i + 1] = pxx[i] + xi * xi;
        pxy[i + 1] = pxy[i] + xi * yi;
    }
    let var_x_global = pxx[n] / (n as f64);
    let denom_tol = (1e-13 * m * m * var_x_global).max(1e-30);

    let out: Vec<f64> = (0..n_bootstrap)
        .into_par_iter()
        .map(|b| {
            let mut sx = 0.0f64;
            let mut sy = 0.0f64;
            let mut sxx = 0.0f64;
            let mut sxy = 0.0f64;
            let row = &starts[b * n_full..(b + 1) * n_full];
            for &s in row {
                let e = s + block_len;
                sx += px[e] - px[s];
                sy += py[e] - py[s];
                sxx += pxx[e] - pxx[s];
                sxy += pxy[e] - pxy[s];
            }
            if rem_len > 0 {
                let s0 = rem_starts[b];
                let e0 = s0 + rem_len;
                sx += px[e0] - px[s0];
                sy += py[e0] - py[s0];
                sxx += pxx[e0] - pxx[s0];
                sxy += pxy[e0] - pxy[s0];
            }
            let denom = m * sxx - sx * sx;
            if !denom.is_finite() || denom <= denom_tol {
                f64::NAN
            } else {
                (m * sxy - sx * sy) / denom
            }
        })
        .collect();
    Ok(out)
}

/// Fast parallel residual-block bootstrap OLS slopes (`xb = x`, `yb = fit + resid[idx]`).
pub fn block_bootstrap_ols_residual(
    x: &[f64],
    fit: &[f64],
    resid: &[f64],
    starts: &[usize],
    n_bootstrap: usize,
    n_full: usize,
    block_len: usize,
    rem_starts: &[usize],
    rem_len: usize,
) -> Result<Vec<f64>, String> {
    let n = x.len();
    if fit.len() != n || resid.len() != n {
        return Err("x, fit, resid length mismatch".to_string());
    }
    if starts.len() != n_bootstrap * n_full {
        return Err("starts length mismatch".to_string());
    }
    if rem_len > 0 && rem_starts.len() != n_bootstrap {
        return Err("rem_starts length mismatch".to_string());
    }
    if n < 2 {
        return Ok(vec![f64::NAN; n_bootstrap]);
    }
    let nf = n as f64;
    let x_mean = x.iter().sum::<f64>() / nf;
    let fit_mean = fit.iter().sum::<f64>() / nf;
    let xc: Vec<f64> = x.iter().map(|&v| v - x_mean).collect();
    let sx: f64 = xc.iter().sum();
    let sxx: f64 = xc.iter().map(|&v| v * v).sum();
    let denom_tol = (1e-13 * nf * sxx).max(1e-30);
    let denom = nf * sxx - sx * sx;
    if !denom.is_finite() || denom <= denom_tol {
        return Ok(vec![f64::NAN; n_bootstrap]);
    }
    let mut s_fit = 0.0f64;
    let mut sx_fit = 0.0f64;
    for i in 0..n {
        let fc = fit[i] - fit_mean;
        s_fit += fc;
        sx_fit += xc[i] * fc;
    }
    let base_num = nf * sx_fit - sx * s_fit;

    let out: Vec<f64> = (0..n_bootstrap)
        .into_par_iter()
        .map(|b| {
            let mut sr = 0.0f64;
            let mut sxr = 0.0f64;
            let mut pos = 0usize;
            let row = &starts[b * n_full..(b + 1) * n_full];
            for &s in row {
                for j in 0..block_len {
                    let r = resid[s + j];
                    sr += r;
                    sxr += xc[pos] * r;
                    pos += 1;
                }
            }
            if rem_len > 0 {
                let s0 = rem_starts[b];
                for j in 0..rem_len {
                    let r = resid[s0 + j];
                    sr += r;
                    sxr += xc[pos] * r;
                    pos += 1;
                }
            }
            (base_num + nf * sxr - sx * sr) / denom
        })
        .collect();
    Ok(out)
}

/// Parallel exact Euclidean k-nearest neighbours (`(n_q, k)` flat row-major indices).
pub fn knn_l2_indices(
    query: &[f64],
    n_q: usize,
    pool: &[f64],
    n_p: usize,
    d: usize,
    k: usize,
) -> Result<Vec<usize>, String> {
    if query.len() != n_q * d || pool.len() != n_p * d {
        return Err("query/pool shape mismatch".to_string());
    }
    if k == 0 || k > n_p {
        return Err(format!("k={k} must satisfy 1 <= k <= n_pool ({n_p})"));
    }
    let mut out = vec![0usize; n_q * k];
    out.par_chunks_mut(k).enumerate().for_each(|(i, dst)| {
        let q = &query[i * d..(i + 1) * d];
        let mut dists: Vec<(f64, usize)> = (0..n_p)
            .map(|j| {
                let p = &pool[j * d..(j + 1) * d];
                let mut acc = 0.0f64;
                for c in 0..d {
                    let diff = q[c] - p[c];
                    acc += diff * diff;
                }
                (acc, j)
            })
            .collect();
        if k < n_p {
            dists.select_nth_unstable_by(k - 1, |a, b| {
                a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1))
            });
            dists.truncate(k);
        }
        dists.sort_unstable_by(|a, b| {
            a.0.partial_cmp(&b.0).unwrap_or(Ordering::Equal).then(a.1.cmp(&b.1))
        });
        for (slot, &(_, idx)) in dst.iter_mut().zip(dists.iter()) {
            *slot = idx;
        }
    });
    Ok(out)
}

/// Exact 1D Rauch-Tung-Striebel (RTS) Kalman smoother with time-varying persistence `phi`,
/// innovation variance `q_var`, and observation noise variance `obs_var`.
pub fn rts_kalman_1d(
    obs: &[f64],
    obs_var: &[f64],
    phi: &[f64],
    q_var: &[f64],
    init_mean: f64,
    init_var: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let n = obs.len();
    if obs_var.len() != n || phi.len() != n || q_var.len() != n {
        return Err("RTS Kalman input arrays must have identical length".to_string());
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let mut m_pred = vec![0.0f64; n];
    let mut p_pred = vec![0.0f64; n];
    let mut m_filt = vec![0.0f64; n];
    let mut p_filt = vec![0.0f64; n];

    for t in 0..n {
        if t == 0 {
            m_pred[0] = init_mean;
            p_pred[0] = init_var.max(1e-12);
        } else {
            let ph = phi[t];
            m_pred[t] = ph * m_filt[t - 1];
            p_pred[t] = (ph * ph * p_filt[t - 1] + q_var[t]).max(1e-12);
        }
        let y = obs[t];
        let r = obs_var[t];
        if y.is_finite() && r.is_finite() && r > 0.0 {
            let s = p_pred[t] + r;
            let k = p_pred[t] / s;
            m_filt[t] = m_pred[t] + k * (y - m_pred[t]);
            p_filt[t] = ((1.0 - k) * p_pred[t]).max(1e-12);
        } else {
            m_filt[t] = m_pred[t];
            p_filt[t] = p_pred[t];
        }
    }

    let mut m_sm = m_filt.clone();
    let mut p_sm = p_filt.clone();
    for t in (0..n - 1).rev() {
        let pp = p_pred[t + 1];
        if pp > 1e-15 {
            let c = phi[t + 1] * p_filt[t] / pp;
            m_sm[t] = m_filt[t] + c * (m_sm[t + 1] - m_pred[t + 1]);
            p_sm[t] = (p_filt[t] + c * c * (p_sm[t + 1] - pp)).max(1e-12);
        }
    }
    Ok((m_sm, p_sm))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mann_kendall_matches_quadratic_definition() {
        let y = [3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0, 5.0, 3.0];
        let (s, tie_var) = mann_kendall_s(&y);
        let mut s_ref = 0i64;
        for i in 0..y.len() {
            for j in i + 1..y.len() {
                if y[j] > y[i] {
                    s_ref += 1;
                } else if y[j] < y[i] {
                    s_ref -= 1;
                }
            }
        }
        assert_eq!(s, s_ref);
        assert!(tie_var > 0);
    }

    #[test]
    fn moving_bootstrap_matches_direct_ols() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
        let y = [1.0, 2.5, 2.8, 4.2, 5.1, 6.0, 7.2, 8.1];
        let starts = [0usize, 3, 2, 1];
        let rem = [4usize, 0];
        let got = block_bootstrap_ols_moving(&x, &y, &starts, 2, 2, 3, &rem, 2).unwrap();
        // Replicate 0: indices [0,1,2, 3,4,5, 4,5]
        let idx0 = [0, 1, 2, 3, 4, 5, 4, 5];
        let sx: f64 = idx0.iter().map(|&i| x[i]).sum();
        let sy: f64 = idx0.iter().map(|&i| y[i]).sum();
        let sxx: f64 = idx0.iter().map(|&i| x[i] * x[i]).sum();
        let sxy: f64 = idx0.iter().map(|&i| x[i] * y[i]).sum();
        let ref0 = (8.0 * sxy - sx * sy) / (8.0 * sxx - sx * sx);
        assert!((got[0] - ref0).abs() < 1e-12);
    }

    #[test]
    fn bootstrap_ols_high_unix_offset_is_exact() {
        let n = 30usize;
        let x: Vec<f64> = (0..n).map(|i| 1_700_000_000.0 + i as f64).collect();
        let resid = [
            0.12, -0.08, 0.05, -0.15, 0.09, 0.03, -0.11, 0.07, -0.04, 0.14, -0.09, 0.02, 0.08,
            -0.06, 0.01, -0.13, 0.10, -0.02, 0.06, -0.07, 0.11, -0.05, 0.04, -0.10, 0.03, 0.09,
            -0.12, 0.05, -0.03, 0.02,
        ];
        let fit: Vec<f64> = (0..n).map(|i| 1e8 + 0.05 * (i as f64)).collect();
        let y: Vec<f64> = (0..n).map(|i| fit[i] + resid[i]).collect();
        let starts = [0usize, 6, 12, 18, 24];
        let got_mov = block_bootstrap_ols_moving(&x, &y, &starts, 1, 5, 6, &[], 0).unwrap();
        let got_res =
            block_bootstrap_ols_residual(&x, &fit, &resid, &starts, 1, 5, 6, &[], 0).unwrap();

        let xm = x.iter().sum::<f64>() / (n as f64);
        let ym = y.iter().sum::<f64>() / (n as f64);
        let num: f64 = (0..n).map(|i| (x[i] - xm) * (y[i] - ym)).sum();
        let den: f64 = (0..n).map(|i| (x[i] - xm).powi(2)).sum();
        let oracle = num / den;

        assert!(
            (got_mov[0] - oracle).abs() < 1e-8,
            "moving got {} vs oracle {}",
            got_mov[0],
            oracle
        );
        assert!(
            (got_res[0] - oracle).abs() < 1e-8,
            "residual got {} vs oracle {}",
            got_res[0],
            oracle
        );
    }
}
