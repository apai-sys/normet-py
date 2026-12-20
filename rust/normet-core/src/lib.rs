//! Pure-Rust numerical kernels shared by the normet Python and R packages.
//!
//! The crate deliberately knows nothing about pandas, numpy, R or strings:
//! kernels take `&[f64]`/`&[i64]` plus shape arguments and write plain
//! numbers, so the Python binding (PyO3) and the R binding (extendr) share
//! one implementation. Random streams stay in the host language, where the
//! package's seeds and provenance live; kernels receive index matrices.
//!
//! Started with the highest-ROI call of the 2026-11-26 audit: Theil-Sen
//! order statistics (Python ~4-5x, R >100x). Above 4.19 M pairs its peak
//! memory is no longer O(pairs): a deterministic pilot window plus an exact
//! radix fallback keep three-year hourly records at ~90 MB instead of the
//! old 2.76 GB key array, with bit-identical results (2026-11-27).
//! The second is the exact CRPS of quantile/ensemble rows, where the Python
//! scorer's per-row loop dominates a normalise run's scoring pass.
//! The third is the Sirois-Bottenheim pair loop behind
//! `cluster_trajectories(metric="angle")`.
//!
//! The synthetic-control kernels ([`scm`]) reduce tall-skinny panel algebra to
//! dense products through [`blas::dgemm`], which runs on Apple Accelerate (the
//! AMX matrix coprocessor on Apple Silicon) on macOS and on `matrixmultiply`
//! elsewhere; [`symeig`] diagonalises the small Gram matrices in safe Rust.
//! [`ridge`] batches the (non-negative) ridge solves behind the footprint
//! inversions' cross-validation, bootstrap and rolling windows, and [`perm`]
//! scores conformal inference's circular-shift and permutation statistics.

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

pub mod angles;
pub mod blas;
pub mod crps;
pub mod fast_ops;
pub mod perm;
pub mod ridge;
pub mod scm;
pub mod symeig;
pub mod tree_marginal;
pub mod trend;

pub use angles::{angle_distance_matrix, angle_distance_matrix_chunked, AngleError};
pub use blas::{blas_backend, dgemm};
pub use crps::{
    crps_rows, crps_rows_chunked, crps_rows_vec_chunked, CrpsError, CrpsScratch,
    NUMPY1_REDUCE_CHUNK,
};
pub use fast_ops::{
    block_bootstrap_ols_moving, block_bootstrap_ols_residual, knn_l2_indices, mann_kendall_s,
    rts_kalman_1d,
};
pub use perm::{circular_perm_stats, gathered_perm_stats};
pub use ridge::{ridge_batch, RidgeBatch};
pub use scm::{
    mcnnm_core, ridge_loo_augment, simplex_weights_fista, soft_threshold_gram, McnnmResult,
    RidgeAugment, SvtInfo,
};
pub use symeig::{gram_eigh, sym_eigh};
pub use tree_marginal::{
    batch_tree_predict, batch_tree_predict_resampled, batch_tree_predict_resampled_matrix,
    exact_tree_normalise, exact_tree_normalise_multi, exact_tree_normalise_stratified,
    exact_tree_pdp_one, exact_tree_rolling, TreeEnsemble,
};
pub use trend::{theil_sen_interval, TheilSenError, TheilSenInterval};

#[doc(hidden)]
pub use trend::{theil_sen_interval_with_config, TheilSenConfig, THEIL_SEN_DEFAULT_CONFIG};
