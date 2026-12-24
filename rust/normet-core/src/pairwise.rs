//! numpy's pairwise summation, for kernels whose sums must match the host's bits.

/// numpy's summation block size (`PW_BLOCKSIZE` in numpy's loops).
const PW_BLOCKSIZE: usize = 128;

/// numpy's pairwise summation, reproduced exactly.
///
/// `np.sum` on a contiguous float64 array is not a sequential sum: for
/// fewer than eight values it adds in order; for up to 128 it keeps eight
/// independent accumulators and folds them in a fixed tree; above that it
/// splits at half, rounded down to a multiple of eight. The score is a mean
/// of such sums, so a sequential sum in Rust would differ in the last few
/// ulps. This mirrors the host's algorithm so the two backends return the
/// same bits.
#[cfg(test)]
pub(crate) fn pairwise_sum(a: &[f64]) -> f64 {
    // numpy 1.x reduces a contiguous array through its ufunc buffer, so
    // arrays longer than NPY_BUFSIZE (8192 elements) are summed in
    // consecutive chunks and the chunk totals are added sequentially; the
    // tree alone differs in the last ulp above that length (measured: 16/40
    // random arrays). Both paths are identical at or below 8192 terms.
    pairwise_sum_chunked(a, NUMPY1_REDUCE_CHUNK)
}

/// numpy's pairwise summation with an explicit reduction chunk.
///
/// `chunk` is the host's reduction buffer in elements: arrays longer than
/// it are summed chunk by chunk and the chunk totals added in order.
/// `0` means one tree over the whole array, which is what numpy 2.4 does
/// for a contiguous float64 array (measured on 9 002-70 000 terms: every
/// sum matched the single tree, against 1-5 of 20 for 8192-term chunks).
/// The host probes its numpy once and passes the matching value.
pub(crate) fn pairwise_sum_chunked(a: &[f64], chunk: usize) -> f64 {
    if chunk > 0 && a.len() > chunk {
        return a.chunks(chunk).map(pairwise_sum_tree).sum();
    }
    pairwise_sum_tree(a)
}

/// numpy 1.x's `NPY_BUFSIZE`, in elements: the ufunc reduction buffer its
/// reductions are chunked by. The default of every kernel that sums.
pub const NUMPY1_REDUCE_CHUNK: usize = 8192;

/// One buffer's worth of numpy's pairwise summation tree.
fn pairwise_sum_tree(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut res = 0.0;
        for &v in a {
            res += v;
        }
        return res;
    }
    if n <= PW_BLOCKSIZE {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        let end = n - (n % 8);
        while i < end {
            r[0] += a[i];
            r[1] += a[i + 1];
            r[2] += a[i + 2];
            r[3] += a[i + 3];
            r[4] += a[i + 4];
            r[5] += a[i + 5];
            r[6] += a[i + 6];
            r[7] += a[i + 7];
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum_tree(&a[..n2]) + pairwise_sum_tree(&a[n2..])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pairwise_sum_matches_the_block_rule() {
        // Below eight values: sequential.
        let a = [1.0e16, 1.0, -1.0e16];
        assert_eq!(pairwise_sum(&a), 0.0);
        // Eight or more: the fixed eight-accumulator tree.
        let b: Vec<f64> = (0..200).map(|i| (i as f64) + 0.5).collect();
        let expected: f64 = b.iter().copied().sum();
        assert_eq!(pairwise_sum(&b), expected); // exact in binary for this set
    }

    #[test]
    fn pairwise_sum_matches_numpy_above_the_ufunc_buffer() {
        // numpy 1.26.4 reduces in 8192-element ufunc-buffer chunks; without
        // the chunk loop this array's sum differs in the last bit.
        let mut state: u64 = 7;
        let a: Vec<f64> = (0..20_000)
            .map(|_| {
                state = (16807 * state) % 2_147_483_647;
                state as f64 / 2_147_483_647.0
            })
            .collect();
        assert_eq!(pairwise_sum(&a), 9989.011415038265);
        assert_eq!(
            pairwise_sum_chunked(&a, NUMPY1_REDUCE_CHUNK),
            9989.011415038265
        );
        // numpy 2.4.6 sums the same contiguous array as one tree.
        assert_eq!(pairwise_sum_chunked(&a, 0), 9989.011415038263);
        // A chunk at least as long as the array is the single tree too.
        assert_eq!(pairwise_sum_chunked(&a, 20_000), 9989.011415038263);
    }
}
