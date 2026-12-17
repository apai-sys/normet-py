//! Safe row-major DGEMM over [`ndarray::linalg::general_mat_mul`].
//!
//! On macOS the `ndarray/blas` feature plus `accelerate-src` send every product
//! whose side exceeds ndarray's BLAS cutoff (7) to Apple Accelerate's
//! `cblas_dgemm`, which executes on the AMX matrix coprocessor on Apple Silicon.
//! Every other target uses `matrixmultiply`'s blocked kernels. The `unsafe`
//! FFI call lives inside ndarray; this module and its callers contain none.
//!
//! ```
//! use normet_core::blas::dgemm;
//!
//! let a = [1.0, 2.0, 3.0, 4.0]; // 2x2
//! let b = [5.0, 6.0, 7.0, 8.0]; // 2x2
//! let mut c = [0.0; 4];
//! dgemm(false, false, 2, 2, 2, 1.0, &a, &b, 0.0, &mut c);
//! assert_eq!(c, [19.0, 22.0, 43.0, 50.0]);
//! ```

#[cfg(target_os = "macos")]
extern crate accelerate_src;

use ndarray::linalg::{general_mat_mul, general_mat_vec_mul};
use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2};
use rayon::prelude::*;

/// Matrix-multiply backend compiled into this build.
pub const fn blas_backend() -> &'static str {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        "apple-accelerate-amx"
    }
    #[cfg(all(target_os = "macos", not(target_arch = "aarch64")))]
    {
        "apple-accelerate"
    }
    #[cfg(not(target_os = "macos"))]
    {
        "matrixmultiply"
    }
}

/// Row-major `C = alpha * op(A) * op(B) + beta * C` with `op(A): m x k`, `op(B): k x n`.
///
/// `trans_a` means `A` is stored `k x m`; `trans_b` means `B` is stored `n x k`.
/// `C` is `m x n`. Panics if a slice is shorter than its shape (callers validate).
#[allow(clippy::too_many_arguments)]
pub fn dgemm(
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    b: &[f64],
    beta: f64,
    c: &mut [f64],
) {
    let mut cv = ArrayViewMut2::from_shape((m, n), &mut c[..m * n]).expect("dgemm: C shape");
    if k == 0 {
        // op(A) op(B) is the zero matrix: scale C only (BLAS semantics).
        if beta == 0.0 {
            cv.fill(0.0);
        } else if beta != 1.0 {
            cv.mapv_inplace(|v| v * beta);
        }
        return;
    }
    let av = if trans_a {
        ArrayView2::from_shape((k, m), &a[..k * m]).expect("dgemm: A shape")
    } else {
        ArrayView2::from_shape((m, k), &a[..m * k]).expect("dgemm: A shape")
    };
    let bv = if trans_b {
        ArrayView2::from_shape((n, k), &b[..n * k]).expect("dgemm: B shape")
    } else {
        ArrayView2::from_shape((k, n), &b[..k * n]).expect("dgemm: B shape")
    };
    match (trans_a, trans_b) {
        (false, false) => general_mat_mul(alpha, &av, &bv, beta, &mut cv),
        (false, true) => general_mat_mul(alpha, &av, &bv.t(), beta, &mut cv),
        (true, false) => general_mat_mul(alpha, &av.t(), &bv, beta, &mut cv),
        (true, true) => general_mat_mul(alpha, &av.t(), &bv.t(), beta, &mut cv),
    }
}

/// Row-major `y = alpha * op(A) x + beta * y` for `A: rows x cols` (`cblas_dgemv`).
///
/// `op(A)` is `A^T` when `trans`, so `x` has `rows` entries and `y` `cols`;
/// otherwise `x` has `cols` and `y` `rows`. BLAS keeps several accumulators
/// per dot product, where a plain Rust `sum()` is one serial dependency chain.
#[allow(clippy::too_many_arguments)]
pub fn dgemv(
    trans: bool,
    rows: usize,
    cols: usize,
    alpha: f64,
    a: &[f64],
    x: &[f64],
    beta: f64,
    y: &mut [f64],
) {
    let (nx, ny) = if trans { (rows, cols) } else { (cols, rows) };
    if rows == 0 || cols == 0 {
        // BLAS returns early on an empty A without applying beta to y.
        for v in y[..ny].iter_mut() {
            *v = if beta == 0.0 { 0.0 } else { *v * beta };
        }
        return;
    }
    let av = ArrayView2::from_shape((rows, cols), &a[..rows * cols]).expect("dgemv: A shape");
    let xv = ArrayView1::from(&x[..nx]);
    let mut yv = ArrayViewMut1::from(&mut y[..ny]);
    if trans {
        general_mat_vec_mul(alpha, &av.t(), &xv, beta, &mut yv);
    } else {
        general_mat_vec_mul(alpha, &av, &xv, beta, &mut yv);
    }
}

/// Rows per block when a tall product is split across cores.
///
/// A single DGEMM call runs on one AMX unit; Apple Silicon has one per CPU
/// cluster, so independent row blocks let the clusters work in parallel.
/// Block edges are fixed, so results do not depend on the thread count.
pub const TALL_BLOCK_ROWS: usize = 2048;

/// Smallest `m * n * k` worth splitting into row blocks.
const PAR_MIN_WORK: usize = 1 << 22;

fn split_tall(rows: usize, work: usize) -> bool {
    rows >= 2 * TALL_BLOCK_ROWS && work >= PAR_MIN_WORK
}

/// Gram matrix of the columns, `G = A^T A` (`A: rows x cols` -> `G: cols x cols`).
///
/// Tall inputs are reduced block by block in parallel; the block Gram
/// matrices are then summed in block order, so the result is deterministic.
pub fn gram_cols(a: &[f64], rows: usize, cols: usize, g: &mut [f64]) {
    let work = rows.saturating_mul(cols).saturating_mul(cols);
    if split_tall(rows, work) {
        let parts: Vec<Vec<f64>> = a[..rows * cols]
            .par_chunks(TALL_BLOCK_ROWS * cols)
            .map(|blk| {
                let r = blk.len() / cols;
                let mut gp = vec![0.0f64; cols * cols];
                dgemm(true, false, cols, cols, r, 1.0, blk, blk, 0.0, &mut gp);
                gp
            })
            .collect();
        let g = &mut g[..cols * cols];
        g.copy_from_slice(&parts[0]);
        for p in &parts[1..] {
            for (x, y) in g.iter_mut().zip(p) {
                *x += y;
            }
        }
    } else {
        dgemm(true, false, cols, cols, rows, 1.0, a, a, 0.0, g);
    }
    symmetrize(g, cols);
}

/// Gram matrix of the rows, `H = A A^T` (`A: rows x cols` -> `H: rows x rows`).
pub fn gram_rows(a: &[f64], rows: usize, cols: usize, h: &mut [f64]) {
    dgemm(false, true, rows, rows, cols, 1.0, a, a, 0.0, h);
    symmetrize(h, rows);
}

/// Average the two triangles so a BLAS Gram matrix is exactly symmetric.
pub(crate) fn symmetrize(g: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            let v = 0.5 * (g[i * n + j] + g[j * n + i]);
            g[i * n + j] = v;
            g[j * n + i] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive(ta: bool, tb: bool, m: usize, n: usize, k: usize, a: &[f64], b: &[f64]) -> Vec<f64> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut s = 0.0;
                for p in 0..k {
                    let av = if ta { a[p * m + i] } else { a[i * k + p] };
                    let bv = if tb { b[j * k + p] } else { b[p * n + j] };
                    s += av * bv;
                }
                c[i * n + j] = s;
            }
        }
        c
    }

    #[test]
    fn all_transpose_combinations_match_naive_product() {
        // Sizes above ndarray's BLAS cutoff so the Accelerate path is exercised on macOS.
        let (m, n, k) = (19, 13, 11);
        let a: Vec<f64> = (0..m * k)
            .map(|i| ((i * 7 % 23) as f64 - 11.0) / 7.0)
            .collect();
        let b: Vec<f64> = (0..k * n)
            .map(|i| ((i * 5 % 17) as f64 - 8.0) / 3.0)
            .collect();
        for &(ta, tb) in &[(false, false), (false, true), (true, false), (true, true)] {
            let mut c = vec![1.0; m * n];
            dgemm(ta, tb, m, n, k, 1.0, &a, &b, 0.0, &mut c);
            let want = naive(ta, tb, m, n, k, &a, &b);
            for (x, y) in c.iter().zip(want.iter()) {
                assert!((x - y).abs() < 1e-12, "({ta},{tb}) {x} vs {y}");
            }
        }
    }

    #[test]
    fn dgemv_matches_naive_in_both_orientations() {
        let (r, c) = (23, 41);
        let a: Vec<f64> = (0..r * c)
            .map(|i| (((i * 11) % 19) as f64 - 9.0) / 4.0)
            .collect();
        let xr: Vec<f64> = (0..r).map(|i| (i as f64 * 0.37).sin()).collect();
        let xc: Vec<f64> = (0..c).map(|i| (i as f64 * 0.21).cos()).collect();
        let mut y = vec![1.0; r];
        dgemv(false, r, c, 2.0, &a, &xc, 0.5, &mut y);
        for i in 0..r {
            let want = 2.0 * (0..c).map(|j| a[i * c + j] * xc[j]).sum::<f64>() + 0.5;
            assert!((y[i] - want).abs() < 1e-12);
        }
        let mut yt = vec![0.0; c];
        dgemv(true, r, c, 1.0, &a, &xr, 0.0, &mut yt);
        for j in 0..c {
            let want: f64 = (0..r).map(|i| a[i * c + j] * xr[i]).sum();
            assert!((yt[j] - want).abs() < 1e-12);
        }
        // Empty A: y = beta * y, also when beta == 0 and y holds garbage.
        let mut ye = vec![7.0; 3];
        dgemv(true, 0, 3, 1.0, &[], &[], 0.0, &mut ye);
        assert_eq!(ye, vec![0.0; 3]);
        dgemv(false, 3, 0, 1.0, &[], &[], 2.0, &mut ye[..]);
        assert_eq!(ye, vec![0.0; 3]);
    }

    #[test]
    fn beta_accumulates_and_zero_k_scales() {
        let a = vec![1.0; 9 * 9];
        let b = vec![2.0; 9 * 9];
        let mut c = vec![1.0; 81];
        dgemm(false, false, 9, 9, 9, 0.5, &a, &b, 2.0, &mut c);
        assert!(c.iter().all(|&v| (v - (2.0 + 9.0)).abs() < 1e-12));
        let mut c2 = vec![3.0; 4];
        dgemm(false, false, 2, 2, 0, 1.0, &[], &[], 2.0, &mut c2);
        assert_eq!(c2, vec![6.0; 4]);
    }

    #[test]
    fn split_gram_matches_unsplit_and_is_deterministic() {
        // Tall enough to take the parallel row-block path.
        let (r, c) = (3 * TALL_BLOCK_ROWS + 77, 33);
        let a: Vec<f64> = (0..r * c)
            .map(|i| (((i * 37) % 101) as f64 - 50.0) / 25.0)
            .collect();
        assert!(split_tall(r, r * c * c));
        let mut g = vec![0.0; c * c];
        gram_cols(&a, r, c, &mut g);
        let mut g_ref = vec![0.0; c * c];
        dgemm(true, false, c, c, r, 1.0, &a, &a, 0.0, &mut g_ref);
        for (x, y) in g.iter().zip(&g_ref) {
            assert!((x - y).abs() <= 1e-10 * y.abs().max(1.0));
        }
        let mut g2 = vec![0.0; c * c];
        gram_cols(&a, r, c, &mut g2);
        assert_eq!(g, g2, "row-block Gram must be bitwise reproducible");
    }

    #[test]
    fn gram_is_exactly_symmetric() {
        let (r, c) = (40, 9);
        let a: Vec<f64> = (0..r * c).map(|i| ((i * 13 % 29) as f64).sin()).collect();
        let mut g = vec![0.0; c * c];
        gram_cols(&a, r, c, &mut g);
        for i in 0..c {
            for j in 0..c {
                assert_eq!(g[i * c + j], g[j * c + i]);
            }
        }
        let mut h = vec![0.0; r * r];
        gram_rows(&a, r, c, &mut h);
        assert!((h[0] - a[..c].iter().map(|v| v * v).sum::<f64>()).abs() < 1e-12);
    }
}
