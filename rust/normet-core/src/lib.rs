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

#![forbid(unsafe_code)]
#![allow(clippy::too_many_arguments)]

pub mod angles;
pub mod crps;
pub mod fast_ops;
pub mod tree_marginal;
pub mod trend;

pub use angles::{angle_distance_matrix, angle_distance_matrix_chunked, AngleError};
pub use crps::{crps_rows, crps_rows_chunked, CrpsError, CrpsScratch, NUMPY1_REDUCE_CHUNK};
pub use fast_ops::{
    block_bootstrap_ols_moving, block_bootstrap_ols_residual, knn_l2_indices, mann_kendall_s,
    rts_kalman_1d,
};
pub use tree_marginal::{
    batch_tree_predict, batch_tree_predict_resampled, exact_tree_normalise,
    exact_tree_normalise_multi, exact_tree_pdp_one, exact_tree_rolling, TreeEnsemble,
};
pub use trend::{theil_sen_interval, TheilSenError, TheilSenInterval};

#[doc(hidden)]
pub use trend::{theil_sen_interval_with_config, TheilSenConfig, THEIL_SEN_DEFAULT_CONFIG};
