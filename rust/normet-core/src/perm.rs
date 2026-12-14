//! Permutation statistics for refitting conformal inference.
//!
//! `normet.causal.inference.conformal_inference` scores every null effect
//! `tau_0` against the distribution of a post-period statistic over all
//! circular shifts (or i.i.d. permutations) of the null residuals. numpy built
//! a `(shifts x n_post)` gather per block; here each shift reads its window in
//! place and the shifts are spread over the cores.
//!
//! The statistic is the row-wise rule of `_stat_values_2d`: over the finite
//! entries of a row, `|mean|` (`lp = false`) or `mean(|v|^q)^(1/q)`, and NaN
//! when the row has no finite entry. As in numpy, `q = 1` and `q = 2` use the
//! identity and the square, and the `1/q = 1/2` root is `sqrt`.

use rayon::prelude::*;

/// Accumulates one row's finite entries.
#[derive(Clone, Copy)]
struct RowAcc {
    sum: f64,
    count: usize,
}

#[inline]
fn power(v: f64, q: f64) -> f64 {
    if q == 1.0 {
        v
    } else if q == 2.0 {
        v * v
    } else {
        v.powf(q)
    }
}

#[inline]
fn finish(acc: RowAcc, lp: bool, q: f64) -> f64 {
    if acc.count == 0 {
        return f64::NAN;
    }
    let m = acc.sum / acc.count as f64;
    if !lp {
        m.abs()
    } else if q == 1.0 {
        m
    } else if q == 2.0 {
        m.sqrt()
    } else {
        m.powf(1.0 / q)
    }
}

#[inline]
fn push(acc: &mut RowAcc, v: f64, lp: bool, q: f64) {
    if v.is_finite() {
        acc.sum += if lp { power(v.abs(), q) } else { v };
        acc.count += 1;
    }
}

fn check_q(lp: bool, q: f64) -> Result<(), String> {
    if lp && !(q.is_finite() && q > 0.0) {
        return Err(format!("q_norm must be positive and finite, got {q}"));
    }
    Ok(())
}

/// Statistic of `u[(post_pos[i] + s) mod T]` for every shift `s` in `shifts`.
///
/// Matches indexing `concatenate([u, u])[post_pos + s]` for `s < T`. A
/// contiguous `post_pos` (the usual post-period block) is read as at most
/// two slices per shift.
pub fn circular_perm_stats(
    u: &[f64],
    post_pos: &[usize],
    shifts: &[usize],
    lp: bool,
    q: f64,
) -> Result<Vec<f64>, String> {
    check_q(lp, q)?;
    let t = u.len();
    if post_pos.iter().any(|&p| p >= t) || shifts.iter().any(|&s| s >= t) {
        return Err("circular_perm_stats: post_pos and shifts must lie in [0, len(u))".to_string());
    }
    let n = post_pos.len();
    let contiguous = n > 0 && post_pos.windows(2).all(|w| w[1] == w[0] + 1);
    let start = post_pos.first().copied().unwrap_or(0);
    let out = shifts
        .par_iter()
        .map(|&s| {
            let mut acc = RowAcc { sum: 0.0, count: 0 };
            if contiguous {
                let a = (start + s) % t;
                let first = n.min(t - a);
                for &v in &u[a..a + first] {
                    push(&mut acc, v, lp, q);
                }
                for &v in &u[..n - first] {
                    push(&mut acc, v, lp, q);
                }
            } else {
                for &p in post_pos {
                    push(&mut acc, u[(p + s) % t], lp, q);
                }
            }
            finish(acc, lp, q)
        })
        .collect();
    Ok(out)
}

/// Statistic of `u[idx[r, :]]` for every row `r` of the `rows x n_cols` index matrix.
pub fn gathered_perm_stats(
    u: &[f64],
    idx: &[usize],
    n_cols: usize,
    lp: bool,
    q: f64,
) -> Result<Vec<f64>, String> {
    check_q(lp, q)?;
    if n_cols == 0 {
        return Err("gathered_perm_stats: n_cols must be positive".to_string());
    }
    if idx.len() % n_cols != 0 {
        return Err("gathered_perm_stats: idx length must be a multiple of n_cols".to_string());
    }
    if idx.iter().any(|&i| i >= u.len()) {
        return Err("gathered_perm_stats: index out of range".to_string());
    }
    let out = idx
        .par_chunks(n_cols)
        .map(|row| {
            let mut acc = RowAcc { sum: 0.0, count: 0 };
            for &i in row {
                push(&mut acc, u[i], lp, q);
            }
            finish(acc, lp, q)
        })
        .collect();
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference(vals: &[f64], lp: bool, q: f64) -> f64 {
        let fin: Vec<f64> = vals.iter().copied().filter(|v| v.is_finite()).collect();
        if fin.is_empty() {
            return f64::NAN;
        }
        let n = fin.len() as f64;
        if lp {
            (fin.iter().map(|v| v.abs().powf(q)).sum::<f64>() / n).powf(1.0 / q)
        } else {
            (fin.iter().sum::<f64>() / n).abs()
        }
    }

    #[test]
    fn circular_matches_doubled_array_indexing() {
        let t = 37;
        let u: Vec<f64> = (0..t).map(|i| ((i * 7 % 11) as f64 - 5.0) / 3.0).collect();
        let u2: Vec<f64> = u.iter().chain(&u).copied().collect();
        let shifts: Vec<usize> = (0..t).collect();
        for post in [(25..37).collect::<Vec<_>>(), vec![3, 9, 10, 30]] {
            for &(lp, q) in &[(false, 1.0), (true, 1.0), (true, 2.0), (true, 1.5)] {
                let got = circular_perm_stats(&u, &post, &shifts, lp, q).unwrap();
                for (k, &s) in shifts.iter().enumerate() {
                    let vals: Vec<f64> = post.iter().map(|&p| u2[p + s]).collect();
                    let want = reference(&vals, lp, q);
                    assert!((got[k] - want).abs() < 1e-13, "s={s} lp={lp} q={q}");
                }
            }
        }
    }

    #[test]
    fn non_finite_entries_are_skipped_and_empty_rows_are_nan() {
        let u = vec![1.0, f64::NAN, 3.0, f64::INFINITY, f64::NAN];
        let got = circular_perm_stats(&u, &[1, 2], &[0, 3], false, 1.0).unwrap();
        assert_eq!(got[0], 3.0); // {NaN, 3}
        assert_eq!(got[1], 1.0); // shift 3 wraps to u[4] = NaN, u[0] = 1
        let got2 = circular_perm_stats(&u, &[3, 4], &[0], false, 1.0).unwrap();
        assert!(got2[0].is_nan());
        let g = gathered_perm_stats(&u, &[0, 2, 1, 4], 2, true, 2.0).unwrap();
        assert!((g[0] - (5.0f64).sqrt()).abs() < 1e-15);
        assert!(g[1].is_nan());
    }

    #[test]
    fn rejects_bad_arguments() {
        let u = vec![0.0; 4];
        assert!(circular_perm_stats(&u, &[4], &[0], false, 1.0).is_err());
        assert!(circular_perm_stats(&u, &[0], &[4], false, 1.0).is_err());
        assert!(circular_perm_stats(&u, &[0], &[0], true, 0.0).is_err());
        assert!(gathered_perm_stats(&u, &[0, 1, 2], 2, false, 1.0).is_err());
        assert!(gathered_perm_stats(&u, &[9], 1, false, 1.0).is_err());
    }
}
