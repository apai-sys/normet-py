//! Dense symmetric eigendecomposition in safe Rust.
//!
//! Householder tridiagonalisation followed by the implicit QL algorithm
//! (`tred2` + `tql2`, after the public-domain JAMA translation of EISPACK).
//! Both steps are backward stable: eigenvalues carry an absolute error of
//! about `eps * ||A||`. The kernels only call it on the small `p x p` Gram
//! matrices that a tall-skinny problem reduces to, so its `O(p^3)` cost is
//! negligible next to the `O(n p^2)` products that run on Accelerate.

/// Eigen-decomposition `A = V diag(w) V^T` of a symmetric row-major `n x n` matrix.
///
/// Returns `(w, v)`: eigenvalues ascending, and `v` row-major with eigenvector
/// `k` in column `k` (`v[i * n + k]`). Only the lower triangle of `a` is read.
/// Errors when `a` holds a non-finite value or has the wrong length.
pub fn sym_eigh(a: &[f64], n: usize) -> Result<(Vec<f64>, Vec<f64>), String> {
    if a.len() != n * n {
        return Err(format!(
            "sym_eigh: expected {} entries, got {}",
            n * n,
            a.len()
        ));
    }
    if a.iter().any(|v| !v.is_finite()) {
        return Err("sym_eigh: matrix contains non-finite values".to_string());
    }
    if n == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    if n == 1 {
        return Ok((vec![a[0]], vec![1.0]));
    }
    let mut amax = 0.0f64;
    for i in 0..n {
        for j in 0..=i {
            amax = amax.max(a[i * n + j].abs());
        }
    }
    if amax == 0.0 {
        let mut eye = vec![0.0f64; n * n];
        for i in 0..n {
            eye[i * n + i] = 1.0;
        }
        return Ok((vec![0.0f64; n], eye));
    }
    // Exact power-of-two equilibration prevents overflow/underflow with 0-ULP mantissa loss.
    let scale = if !(1.0e-120..=1.0e120).contains(&amax) {
        2.0f64.powi(amax.log2().floor() as i32)
    } else {
        1.0
    };
    let inv_scale = 1.0 / scale;
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let val = a[i * n + j] * inv_scale;
            v[i * n + j] = val;
            v[j * n + i] = val;
        }
    }
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    tred2(n, &mut v, &mut d, &mut e);
    tql2(n, &mut v, &mut d, &mut e)?;
    if scale != 1.0 {
        for di in &mut d {
            *di *= scale;
        }
    }
    Ok((d, v))
}

/// Householder reduction to tridiagonal form, accumulating the transformation in `v`.
fn tred2(n: usize, v: &mut [f64], d: &mut [f64], e: &mut [f64]) {
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
    }
    for i in (1..n).rev() {
        let mut scale = 0.0f64;
        let mut h = 0.0f64;
        for dk in d.iter().take(i) {
            scale += dk.abs();
        }
        if scale == 0.0 {
            e[i] = d[i - 1];
            for j in 0..i {
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
                v[j * n + i] = 0.0;
            }
        } else {
            for dk in d.iter_mut().take(i) {
                *dk /= scale;
                h += *dk * *dk;
            }
            let mut f = d[i - 1];
            let mut g = h.sqrt();
            if f > 0.0 {
                g = -g;
            }
            e[i] = scale * g;
            h -= f * g;
            d[i - 1] = f - g;
            for ej in e.iter_mut().take(i) {
                *ej = 0.0;
            }
            for j in 0..i {
                f = d[j];
                v[j * n + i] = f;
                g = e[j] + v[j * n + j] * f;
                for k in (j + 1)..i {
                    g += v[k * n + j] * d[k];
                    e[k] += v[k * n + j] * f;
                }
                e[j] = g;
            }
            f = 0.0;
            for j in 0..i {
                e[j] /= h;
                f += e[j] * d[j];
            }
            let hh = f / (h + h);
            for j in 0..i {
                e[j] -= hh * d[j];
            }
            for j in 0..i {
                f = d[j];
                g = e[j];
                for k in j..i {
                    v[k * n + j] -= f * e[k] + g * d[k];
                }
                d[j] = v[(i - 1) * n + j];
                v[i * n + j] = 0.0;
            }
        }
        d[i] = h;
    }
    for i in 0..(n - 1) {
        v[(n - 1) * n + i] = v[i * n + i];
        v[i * n + i] = 1.0;
        let h = d[i + 1];
        if h != 0.0 {
            for k in 0..=i {
                d[k] = v[k * n + i + 1] / h;
            }
            for j in 0..=i {
                let mut g = 0.0f64;
                for k in 0..=i {
                    g += v[k * n + i + 1] * v[k * n + j];
                }
                for k in 0..=i {
                    v[k * n + j] -= g * d[k];
                }
            }
        }
        for k in 0..=i {
            v[k * n + i + 1] = 0.0;
        }
    }
    for j in 0..n {
        d[j] = v[(n - 1) * n + j];
        v[(n - 1) * n + j] = 0.0;
    }
    v[(n - 1) * n + (n - 1)] = 1.0;
    e[0] = 0.0;
}

/// LAPACK `dsteqr`-style implicit-shift QL iterations on tridiagonal `(d, e)`, sorted ascending.
///
/// Uses local scale-invariant Wilkinson deflation `|e[m]| <= eps * (|d[m]| + |d[m+1]|)`
/// and avoids global shift subtraction `d[k] -= h` so graded matrices spanning `1..1e18`
/// retain full precision across all decoupled subblocks.
fn tql2(n: usize, v: &mut [f64], d: &mut [f64], e: &mut [f64]) -> Result<(), String> {
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let eps = f64::EPSILON;
    let safemin = f64::MIN_POSITIVE;
    let max_total_iter = 64 * n.max(8);
    let mut total_iter = 0usize;

    let mut l = 0usize;
    while l < n {
        loop {
            let mut m = l;
            while m < n - 1 {
                let dd = d[m].abs() + d[m + 1].abs();
                if e[m].abs() <= eps * dd + safemin {
                    e[m] = 0.0;
                    break;
                }
                m += 1;
            }
            if m == l {
                break;
            }
            total_iter += 1;
            if total_iter > max_total_iter {
                return Err("sym_eigh: QL iteration did not converge".to_string());
            }

            // Wilkinson shift from leading 2x2 block (d[l], e[l]; e[l], d[l+1])
            let p = (d[l + 1] - d[l]) / (2.0 * e[l]);
            let r = if p >= 0.0 {
                p.hypot(1.0)
            } else {
                -p.hypot(1.0)
            };
            let mut g = d[m] - d[l] + e[l] / (p + r);
            let mut s = 1.0f64;
            let mut c = 1.0f64;
            let mut p_shift = 0.0f64;
            let mut underflowed = false;

            for i in (l..m).rev() {
                let f_b = s * e[i];
                let b = c * e[i];
                let r_rot = g.hypot(f_b);
                e[i + 1] = r_rot;
                if r_rot == 0.0 {
                    d[i + 1] -= p_shift;
                    e[m] = 0.0;
                    underflowed = true;
                    break;
                }
                s = f_b / r_rot;
                c = g / r_rot;
                g = d[i + 1] - p_shift;
                let r_diag = (d[i] - g) * s + 2.0 * c * b;
                p_shift = s * r_diag;
                d[i + 1] = g + p_shift;
                g = c * r_diag - b;

                for k in 0..n {
                    let row = k * n;
                    let f_v = v[row + i + 1];
                    v[row + i + 1] = s * v[row + i] + c * f_v;
                    v[row + i] = c * v[row + i] - s * f_v;
                }
            }
            if !underflowed {
                d[l] -= p_shift;
                e[l] = g;
                e[m] = 0.0;
            }
        }
        l += 1;
    }

    for i in 0..(n - 1) {
        let mut k = i;
        let mut p = d[i];
        for (j, &dj) in d.iter().enumerate().skip(i + 1) {
            if dj < p {
                k = j;
                p = dj;
            }
        }
        if k != i {
            d[k] = d[i];
            d[i] = p;
            for j in 0..n {
                v.swap(j * n + i, j * n + k);
            }
        }
    }
    Ok(())
}

/// Eigendecomposition of the Gram matrix of the shorter side of `x` (`rows x cols`).
///
/// Returns `(w, v, rows_side)`: with `rows_side` the matrix is `X X^T`
/// (`rows <= cols`), otherwise `X^T X`; `w` ascending and `v` as in
/// [`sym_eigh`]. The Gram matrix is one DGEMM (Accelerate/AMX on macOS).
pub fn gram_eigh(
    x: &[f64],
    rows: usize,
    cols: usize,
) -> Result<(Vec<f64>, Vec<f64>, bool), String> {
    if Some(x.len()) != rows.checked_mul(cols) {
        return Err("gram_eigh: x must be rows x cols".to_string());
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("gram_eigh: x contains non-finite values".to_string());
    }
    let rows_side = rows <= cols;
    let p = rows.min(cols);
    if p == 0 {
        return Ok((Vec::new(), Vec::new(), rows_side));
    }
    let xmax = x.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    if xmax == 0.0 {
        let mut eye = vec![0.0f64; p * p];
        for i in 0..p {
            eye[i * p + i] = 1.0;
        }
        return Ok((vec![0.0f64; p], eye, rows_side));
    }
    let x_scale = if !(1.0e-120..=1.0e120).contains(&xmax) {
        2.0f64.powi(xmax.log2().floor() as i32)
    } else {
        1.0
    };
    let mut g = vec![0.0f64; p * p];
    if x_scale != 1.0 {
        let inv = 1.0 / x_scale;
        let xs: Vec<f64> = x.iter().map(|&v| v * inv).collect();
        if rows_side {
            crate::blas::gram_rows(&xs, rows, cols, &mut g);
        } else {
            crate::blas::gram_cols(&xs, rows, cols, &mut g);
        }
    } else if rows_side {
        crate::blas::gram_rows(x, rows, cols, &mut g);
    } else {
        crate::blas::gram_cols(x, rows, cols, &mut g);
    }
    let (mut w, v) = sym_eigh(&g, p)?;
    if x_scale != 1.0 {
        let s2 = x_scale * x_scale;
        for wi in &mut w {
            *wi *= s2;
        }
    }
    Ok((w, v, rows_side))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check_decomposition(a: &[f64], n: usize, tol: f64) {
        let (w, v) = sym_eigh(a, n).unwrap();
        for k in 1..n {
            assert!(w[k - 1] <= w[k], "eigenvalues not ascending");
        }
        let scale = a.iter().fold(1.0f64, |m, x| m.max(x.abs()));
        for i in 0..n {
            for j in 0..n {
                // Reconstruction V diag(w) V^T == A.
                let rec: f64 = (0..n).map(|k| v[i * n + k] * w[k] * v[j * n + k]).sum();
                assert!((rec - a[i * n + j]).abs() < tol * scale, "A[{i},{j}]");
                // Orthonormality V^T V == I.
                let dot: f64 = (0..n).map(|k| v[k * n + i] * v[k * n + j]).sum();
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((dot - want).abs() < tol, "V^T V[{i},{j}] = {dot}");
            }
        }
    }

    #[test]
    fn random_symmetric_matrices_reconstruct() {
        for &n in &[1usize, 2, 3, 7, 31, 64] {
            let mut a = vec![0.0; n * n];
            for i in 0..n {
                for j in 0..=i {
                    let x = (((i * 131 + j * 71) % 97) as f64 / 97.0 - 0.5) * 3.0;
                    a[i * n + j] = x;
                    a[j * n + i] = x;
                }
            }
            check_decomposition(&a, n, 1e-12);
        }
    }

    #[test]
    fn rank_deficient_and_repeated_eigenvalues() {
        // Rank-1 Gram plus an identity block: repeated zero and repeated one eigenvalues.
        let n = 6;
        let u = [1.0, 2.0, -1.0, 0.0, 0.0, 0.0];
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = u[i] * u[j];
            }
        }
        a[4 * n + 4] += 1.0;
        a[5 * n + 5] += 1.0;
        check_decomposition(&a, n, 1e-12);
        let (w, _) = sym_eigh(&a, n).unwrap();
        assert!((w[n - 1] - 6.0).abs() < 1e-12);
        assert!(w[0].abs() < 1e-12);
    }

    #[test]
    fn diagonal_and_zero_matrices() {
        let a = vec![3.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 2.0];
        let (w, _) = sym_eigh(&a, 3).unwrap();
        assert_eq!(w, vec![-1.0, 2.0, 3.0]);
        let z = vec![0.0; 16];
        check_decomposition(&z, 4, 1e-14);
    }

    #[test]
    fn gram_eigh_uses_the_shorter_side() {
        let (r, c) = (5usize, 40usize);
        let x: Vec<f64> = (0..r * c)
            .map(|i| ((i * 17 % 13) as f64 - 6.0) / 5.0)
            .collect();
        let (w, v, rows_side) = gram_eigh(&x, r, c).unwrap();
        assert!(rows_side && w.len() == r);
        // V diag(w) V^T reproduces X X^T.
        for i in 0..r {
            for j in 0..r {
                let xx: f64 = (0..c).map(|k| x[i * c + k] * x[j * c + k]).sum();
                let rec: f64 = (0..r).map(|k| v[i * r + k] * w[k] * v[j * r + k]).sum();
                assert!((xx - rec).abs() < 1e-10 * xx.abs().max(1.0));
            }
        }
        // The transpose takes the other side and has the same spectrum.
        let mut xt = vec![0.0; r * c];
        for i in 0..r {
            for k in 0..c {
                xt[k * r + i] = x[i * c + k];
            }
        }
        let (w2, _, rows_side2) = gram_eigh(&xt, c, r).unwrap();
        assert!(!rows_side2);
        for (a, b) in w.iter().zip(&w2) {
            assert!((a - b).abs() < 1e-10 * b.abs().max(1.0));
        }
        assert!(gram_eigh(&[f64::NAN], 1, 1).is_err());
    }

    #[test]
    fn graded_multiscale_and_extreme_exponent_matrices_converge_accurately() {
        // Coupled 4x4 graded matrix spanning 1e18 and O(1) blocks:
        // Block 0..2 has eigenvalues [0.5e18, 1.5e18]; Block 2..4 has eigenvalues [1.0, 3.0].
        let a = vec![
            1.0e18, 0.5e18, 0.0, 0.0,
            0.5e18, 1.0e18, 0.0, 0.0,
            0.0, 0.0, 2.0, 1.0,
            0.0, 0.0, 1.0, 2.0,
        ];
        let (w, v) = sym_eigh(&a, 4).unwrap();
        assert!((w[0] - 1.0).abs() < 1e-12, "w[0]={}", w[0]);
        assert!((w[1] - 3.0).abs() < 1e-12, "w[1]={}", w[1]);
        assert!((w[2] - 0.5e18).abs() < 1e4, "w[2]={}", w[2]);
        assert!((w[3] - 1.5e18).abs() < 1e4, "w[3]={}", w[3]);
        // Eigenvector 0 must solve A v_0 = 1.0 * v_0 to machine precision
        for i in 0..4 {
            let av_i: f64 = (0..4).map(|j| a[i * 4 + j] * v[j * 4]).sum();
            assert!((av_i - w[0] * v[i * 4]).abs() < 1e-12);
        }

        // Subnormal-Gram scale (1e-155) and huge scale (1e150) via gram_eigh
        let x_tiny = vec![1.0e-155, 2.0e-155, 2.0e-155, 1.0e-155];
        let (wt, vt, _) = gram_eigh(&x_tiny, 2, 2).unwrap();
        assert!(wt.iter().all(|z| z.is_finite()) && vt.iter().all(|z| z.is_finite()));
        assert!((wt[0] - 1.0e-310).abs() < 1e-322);
        assert!((wt[1] - 9.0e-310).abs() < 1e-321);

        let x_huge = vec![1.0e150, 2.0e150, 2.0e150, 1.0e150];
        let (wh, _, _) = gram_eigh(&x_huge, 2, 2).unwrap();
        assert!((wh[0] - 1.0e300).abs() / 1.0e300 < 1e-12);
        assert!((wh[1] - 9.0e300).abs() / 9.0e300 < 1e-12);
    }

    #[test]
    fn rejects_non_finite_input() {
        assert!(sym_eigh(&[1.0, f64::NAN, f64::NAN, 1.0], 2).is_err());
        assert!(sym_eigh(&[1.0, 2.0, 3.0], 2).is_err());
    }
}
