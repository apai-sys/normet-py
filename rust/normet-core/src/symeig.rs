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
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            v[i * n + j] = a[i * n + j];
            v[j * n + i] = a[i * n + j];
        }
    }
    let mut d = vec![0.0f64; n];
    let mut e = vec![0.0f64; n];
    if n == 1 {
        d[0] = v[0];
        v[0] = 1.0;
        return Ok((d, v));
    }
    tred2(n, &mut v, &mut d, &mut e);
    tql2(n, &mut v, &mut d, &mut e)?;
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

/// Implicit QL iterations on the tridiagonal `(d, e)`, then sort ascending.
fn tql2(n: usize, v: &mut [f64], d: &mut [f64], e: &mut [f64]) -> Result<(), String> {
    for i in 1..n {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;
    let mut f = 0.0f64;
    let mut tst1 = 0.0f64;
    let eps = f64::EPSILON;
    for l in 0..n {
        tst1 = tst1.max(d[l].abs() + e[l].abs());
        let mut m = l;
        while m < n - 1 {
            if e[m].abs() <= eps * tst1 {
                break;
            }
            m += 1;
        }
        if m > l {
            let mut iter = 0usize;
            loop {
                iter += 1;
                if iter > 64 * n.max(8) {
                    return Err("sym_eigh: QL iteration did not converge".to_string());
                }
                let mut g = d[l];
                let mut p = (d[l + 1] - g) / (2.0 * e[l]);
                let mut r = p.hypot(1.0);
                if p < 0.0 {
                    r = -r;
                }
                d[l] = e[l] / (p + r);
                d[l + 1] = e[l] * (p + r);
                let dl1 = d[l + 1];
                let mut h = g - d[l];
                for di in d.iter_mut().take(n).skip(l + 2) {
                    *di -= h;
                }
                f += h;

                p = d[m];
                let mut c = 1.0f64;
                let mut c2 = c;
                let mut c3 = c;
                let el1 = e[l + 1];
                let mut s = 0.0f64;
                let mut s2 = 0.0f64;
                for i in (l..m).rev() {
                    c3 = c2;
                    c2 = c;
                    s2 = s;
                    g = c * e[i];
                    h = c * p;
                    r = p.hypot(e[i]);
                    e[i + 1] = s * r;
                    s = e[i] / r;
                    c = p / r;
                    p = c * d[i] - s * g;
                    d[i + 1] = h + s * (c * g + s * d[i]);
                    for k in 0..n {
                        let row = k * n;
                        h = v[row + i + 1];
                        v[row + i + 1] = s * v[row + i] + c * h;
                        v[row + i] = c * v[row + i] - s * h;
                    }
                }
                p = -s * s2 * c3 * el1 * e[l] / dl1;
                e[l] = s * p;
                d[l] = c * p;
                if e[l].abs() <= eps * tst1 {
                    break;
                }
            }
        }
        d[l] += f;
        e[l] = 0.0;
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
    if x.len() != rows * cols {
        return Err("gram_eigh: x must be rows x cols".to_string());
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err("gram_eigh: x contains non-finite values".to_string());
    }
    let rows_side = rows <= cols;
    let p = rows.min(cols);
    let mut g = vec![0.0f64; p * p];
    if rows_side {
        crate::blas::gram_rows(x, rows, cols, &mut g);
    } else {
        crate::blas::gram_cols(x, rows, cols, &mut g);
    }
    let (w, v) = sym_eigh(&g, p)?;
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
    fn rejects_non_finite_input() {
        assert!(sym_eigh(&[1.0, f64::NAN, f64::NAN, 1.0], 2).is_err());
        assert!(sym_eigh(&[1.0, 2.0, 3.0], 2).is_err());
    }
}
