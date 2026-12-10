//! PyO3 bindings for `normet-core`, imported by Python as `normet_rust`.
//!
//! The module is optional and opt-in: `import normet` never imports it, and
//! `theil_sen(..., backend="rust")` / `crps_from_*(..., backend="rust")`
//! ask for it explicitly. Arrays must be contiguous float64; the Python
//! wrapper does the conversion and keeps the scipy quantile constant in the
//! host, where the package's other constants live.

use numpy::{PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use normet_core::angle_distance_matrix_chunked as core_angle_matrix;
use normet_core::crps_rows_chunked as core_crps_rows;
use normet_core::theil_sen_interval as core_theil_sen;
use normet_core::theil_sen_interval_with_config as core_theil_sen_cfg;
use normet_core::{
    batch_tree_predict as core_batch_tree_predict,
    batch_tree_predict_resampled as core_batch_tree_predict_resampled,
    block_bootstrap_ols_moving as core_boot_moving,
    block_bootstrap_ols_residual as core_boot_residual,
    exact_tree_normalise as core_exact_tree_normalise,
    exact_tree_normalise_multi as core_exact_tree_normalise_multi,
    exact_tree_pdp_one as core_exact_tree_pdp_one,
    exact_tree_rolling as core_exact_tree_rolling, knn_l2_indices as core_knn_l2_indices,
    mann_kendall_s as core_mann_kendall_s, rts_kalman_1d as core_rts_kalman_1d, TheilSenConfig,
    TreeEnsemble, NUMPY1_REDUCE_CHUNK,
};

/// Theil-Sen slope and Sen (1968) interval from `(x, y, z_alpha)`.
///
/// Returns `(slope, low, high, n_pairs, degenerate)`; `z_alpha` is the
/// lower standard-normal quantile (scipy `norm.ppf(0.025)`). `degenerate`
/// is true when every `x` is identical, in which case the three numbers
/// are NaN (the Python layer warns, as scipy does).
#[pyfunction]
#[pyo3(signature = (x, y, z_alpha))]
fn theil_sen_interval(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    z_alpha: f64,
) -> PyResult<(f64, f64, f64, u64, bool)> {
    let xs = x
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("x must be a contiguous float64 array: {e}")))?;
    let ys = y
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("y must be a contiguous float64 array: {e}")))?;
    let res = py
        .detach(|| core_theil_sen(xs, ys, z_alpha))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((res.slope, res.low, res.high, res.n_pairs, res.degenerate))
}

/// Theil-Sen interval with explicit selection knobs (hidden; test use).
///
/// The public binding is the three-argument function above; this entry lets
/// the parity tests force the window and radix-fallback branches on records
/// too short to reach them with the production configuration. Every
/// configuration must return the same bits.
#[pyfunction]
#[pyo3(signature = (x, y, z_alpha, full_below_pairs, pilot_pairs, window_cap))]
fn theil_sen_interval_cfg(
    py: Python<'_>,
    x: PyReadonlyArray1<'_, f64>,
    y: PyReadonlyArray1<'_, f64>,
    z_alpha: f64,
    full_below_pairs: u64,
    pilot_pairs: usize,
    window_cap: usize,
) -> PyResult<(f64, f64, f64, u64, bool)> {
    let xs = x
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("x must be a contiguous float64 array: {e}")))?;
    let ys = y
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("y must be a contiguous float64 array: {e}")))?;
    let cfg = TheilSenConfig {
        full_below_pairs,
        pilot_pairs,
        window_cap,
    };
    let res = py
        .detach(|| core_theil_sen_cfg(xs, ys, z_alpha, cfg))
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok((res.slope, res.low, res.high, res.n_pairs, res.degenerate))
}

/// Mean exact CRPS over a `(rows, levels)` block of quantile or ensemble
/// forecasts, one observation per row.
///
/// The Python wrapper masks non-finite rows and converts to contiguous
/// float64 before calling; `levels` are the host's own floats, so the
/// interval weights match the pure-Python scorer bit for bit. `reduce_chunk`
/// is the host numpy's reduction chunk for each row's segment sum (8192 on
/// numpy 1.x, `0` for numpy 2.4's single tree); the wrapper probes it.
#[pyfunction]
#[pyo3(signature = (values, levels, obs, reduce_chunk = NUMPY1_REDUCE_CHUNK))]
fn crps_rows(
    py: Python<'_>,
    values: PyReadonlyArray2<'_, f64>,
    levels: PyReadonlyArray1<'_, f64>,
    obs: PyReadonlyArray1<'_, f64>,
    reduce_chunk: usize,
) -> PyResult<f64> {
    let shape = values.shape();
    let (n_rows, n_levels) = (shape[0], shape[1]);
    let vals = values
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("values must be contiguous: {e}")))?;
    let lev = levels
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("levels must be contiguous: {e}")))?;
    let ob = obs
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("obs must be contiguous: {e}")))?;
    py.detach(|| core_crps_rows(vals, n_rows, n_levels, lev, ob, reduce_chunk))
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// Sirois-Bottenheim mean directional-angle distances for trajectory pairs.
///
/// `vx`, `vy` and `norms` are `(n_traj, n_steps)` contiguous float64
/// blocks; the host computes the norms with `np.hypot`, so both backends
/// share the same bits. Returns the flat row-major `(n_traj, n_traj)`
/// symmetric matrix with a zero diagonal; the Python wrapper reshapes it.
/// `reduce_chunk` is the host numpy's reduction chunk for each pair's mean,
/// as for `crps_rows`.
#[pyfunction]
#[pyo3(signature = (vx, vy, norms, reduce_chunk = NUMPY1_REDUCE_CHUNK))]
fn angle_distances<'py>(
    py: Python<'py>,
    vx: PyReadonlyArray2<'py, f64>,
    vy: PyReadonlyArray2<'py, f64>,
    norms: PyReadonlyArray2<'py, f64>,
    reduce_chunk: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let shape = vx.shape();
    let (n_traj, n_steps) = (shape[0], shape[1]);
    if vy.shape() != shape || norms.shape() != shape {
        return Err(PyValueError::new_err(
            "vx, vy and norms must have the same (n_traj, n_steps) shape",
        ));
    }
    let vx_s = vx
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("vx must be contiguous: {e}")))?;
    let vy_s = vy
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("vy must be contiguous: {e}")))?;
    let norms_s = norms
        .as_slice()
        .map_err(|e| PyValueError::new_err(format!("norms must be contiguous: {e}")))?;
    let flat = py
        .detach(|| {
            let mut out = vec![0.0_f64; n_traj * n_traj];
            core_angle_matrix(vx_s, vy_s, norms_s, n_traj, n_steps, reduce_chunk, &mut out)
                .map(|()| out)
        })
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyArray1::from_vec(py, flat))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, feature, threshold, default_left, cat_mask, value, tree_roots, tree_ends, base_offset, x_fixed, w_pool, is_resampled, pool_weights = None))]
fn exact_tree_normalise<'py>(
    py: Python<'py>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    default_left: PyReadonlyArray1<'py, u8>,
    cat_mask: PyReadonlyArray1<'py, u64>,
    value: PyReadonlyArray1<'py, f64>,
    tree_roots: PyReadonlyArray1<'py, i64>,
    tree_ends: PyReadonlyArray1<'py, i64>,
    base_offset: f64,
    x_fixed: PyReadonlyArray2<'py, f64>,
    w_pool: PyReadonlyArray2<'py, f64>,
    is_resampled: PyReadonlyArray1<'py, u8>,
    pool_weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_rows = x_fixed.shape()[0];
    let n_features = x_fixed.shape()[1];
    let n_pool = w_pool.shape()[0];
    if w_pool.shape()[1] != n_features {
        return Err(PyValueError::new_err("x_fixed and w_pool feature counts differ"));
    }
    let l = left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = right.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let f = feature.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t = threshold.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dl = default_left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cm = cat_mask.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v = value.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let roots: Vec<usize> = tree_roots
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ends: Vec<usize> = tree_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let xs = x_fixed.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ws = w_pool.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let res_mask = is_resampled.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let pw = match &pool_weights {
        Some(a) => Some(a.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?),
        None => None,
    };
    let ens = TreeEnsemble {
        left: l,
        right: r,
        feature: f,
        threshold: t,
        default_left: dl,
        cat_mask: cm,
        value: v,
        tree_roots: &roots,
        tree_ends: &ends,
        base_offset,
        n_features,
    };
    let out = py
        .detach(|| core_exact_tree_normalise(&ens, xs, n_rows, ws, n_pool, res_mask, pw))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, feature, threshold, default_left, cat_mask, value, tree_roots, tree_ends, base_offset, x_fixed, w_pool, masks))]
fn exact_tree_normalise_multi<'py>(
    py: Python<'py>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    default_left: PyReadonlyArray1<'py, u8>,
    cat_mask: PyReadonlyArray1<'py, u64>,
    value: PyReadonlyArray1<'py, f64>,
    tree_roots: PyReadonlyArray1<'py, i64>,
    tree_ends: PyReadonlyArray1<'py, i64>,
    base_offset: f64,
    x_fixed: PyReadonlyArray2<'py, f64>,
    w_pool: PyReadonlyArray2<'py, f64>,
    masks: PyReadonlyArray2<'py, u8>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_rows = x_fixed.shape()[0];
    let n_features = x_fixed.shape()[1];
    let n_pool = w_pool.shape()[0];
    let n_masks = masks.shape()[0];
    if w_pool.shape()[1] != n_features || masks.shape()[1] != n_features {
        return Err(PyValueError::new_err("feature dimension mismatch"));
    }
    let l = left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = right.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let f = feature.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t = threshold.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dl = default_left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cm = cat_mask.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v = value.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let roots: Vec<usize> = tree_roots
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ends: Vec<usize> = tree_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let xs = x_fixed.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ws = w_pool.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ms = masks.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ens = TreeEnsemble {
        left: l,
        right: r,
        feature: f,
        threshold: t,
        default_left: dl,
        cat_mask: cm,
        value: v,
        tree_roots: &roots,
        tree_ends: &ends,
        base_offset,
        n_features,
    };
    let out = py
        .detach(|| core_exact_tree_normalise_multi(&ens, xs, n_rows, ws, n_pool, ms, n_masks))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, feature, threshold, default_left, cat_mask, value, tree_roots, tree_ends, base_offset, x_fixed, w_pool, is_resampled, win_starts, win_ends))]
fn exact_tree_rolling<'py>(
    py: Python<'py>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    default_left: PyReadonlyArray1<'py, u8>,
    cat_mask: PyReadonlyArray1<'py, u64>,
    value: PyReadonlyArray1<'py, f64>,
    tree_roots: PyReadonlyArray1<'py, i64>,
    tree_ends: PyReadonlyArray1<'py, i64>,
    base_offset: f64,
    x_fixed: PyReadonlyArray2<'py, f64>,
    w_pool: PyReadonlyArray2<'py, f64>,
    is_resampled: PyReadonlyArray1<'py, u8>,
    win_starts: PyReadonlyArray1<'py, i64>,
    win_ends: PyReadonlyArray1<'py, i64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_rows = x_fixed.shape()[0];
    let n_features = x_fixed.shape()[1];
    let n_pool = w_pool.shape()[0];
    let l = left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = right.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let f = feature.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t = threshold.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dl = default_left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cm = cat_mask.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v = value.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let roots: Vec<usize> = tree_roots
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ends: Vec<usize> = tree_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let xs = x_fixed.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ws = w_pool.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let res_mask = is_resampled.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let wst: Vec<usize> = win_starts
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let wen: Vec<usize> = win_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ens = TreeEnsemble {
        left: l,
        right: r,
        feature: f,
        threshold: t,
        default_left: dl,
        cat_mask: cm,
        value: v,
        tree_roots: &roots,
        tree_ends: &ends,
        base_offset,
        n_features,
    };
    let out = py
        .detach(|| core_exact_tree_rolling(&ens, xs, n_rows, ws, n_pool, res_mask, &wst, &wen))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, feature, threshold, default_left, cat_mask, value, tree_roots, tree_ends, base_offset, x_data, var_idx, grid, back_transform_mode = 0, smearing_factor = 1.0))]
fn exact_tree_pdp_one<'py>(
    py: Python<'py>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    default_left: PyReadonlyArray1<'py, u8>,
    cat_mask: PyReadonlyArray1<'py, u64>,
    value: PyReadonlyArray1<'py, f64>,
    tree_roots: PyReadonlyArray1<'py, i64>,
    tree_ends: PyReadonlyArray1<'py, i64>,
    base_offset: f64,
    x_data: PyReadonlyArray2<'py, f64>,
    var_idx: usize,
    grid: PyReadonlyArray1<'py, f64>,
    back_transform_mode: u8,
    smearing_factor: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let n_rows = x_data.shape()[0];
    let n_features = x_data.shape()[1];
    let l = left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = right.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let f = feature.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t = threshold.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dl = default_left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cm = cat_mask.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v = value.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let roots: Vec<usize> = tree_roots
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ends: Vec<usize> = tree_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let xs = x_data.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let gs = grid.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ens = TreeEnsemble {
        left: l,
        right: r,
        feature: f,
        threshold: t,
        default_left: dl,
        cat_mask: cm,
        value: v,
        tree_roots: &roots,
        tree_ends: &ends,
        base_offset,
        n_features,
    };
    let (m, s) = py
        .detach(|| {
            core_exact_tree_pdp_one(&ens, xs, n_rows, var_idx, gs, back_transform_mode, smearing_factor)
        })
        .map_err(PyValueError::new_err)?;
    Ok((PyArray1::from_vec(py, m), PyArray1::from_vec(py, s)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, feature, threshold, default_left, cat_mask, value, tree_roots, tree_ends, base_offset, x_data))]
fn batch_tree_predict<'py>(
    py: Python<'py>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    default_left: PyReadonlyArray1<'py, u8>,
    cat_mask: PyReadonlyArray1<'py, u64>,
    value: PyReadonlyArray1<'py, f64>,
    tree_roots: PyReadonlyArray1<'py, i64>,
    tree_ends: PyReadonlyArray1<'py, i64>,
    base_offset: f64,
    x_data: PyReadonlyArray2<'py, f64>,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_rows = x_data.shape()[0];
    let n_features = x_data.shape()[1];
    let l = left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = right.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let f = feature.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t = threshold.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dl = default_left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cm = cat_mask.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v = value.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let roots: Vec<usize> = tree_roots
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ends: Vec<usize> = tree_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let xs = x_data.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ens = TreeEnsemble {
        left: l,
        right: r,
        feature: f,
        threshold: t,
        default_left: dl,
        cat_mask: cm,
        value: v,
        tree_roots: &roots,
        tree_ends: &ends,
        base_offset,
        n_features,
    };
    let out = py
        .detach(|| core_batch_tree_predict(&ens, xs, n_rows))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (left, right, feature, threshold, default_left, cat_mask, value, tree_roots, tree_ends, base_offset, x_fixed, w_pool, is_resampled, sample_indices, back_transform_mode = 0, smearing_factor = 1.0))]
fn batch_tree_predict_resampled<'py>(
    py: Python<'py>,
    left: PyReadonlyArray1<'py, i32>,
    right: PyReadonlyArray1<'py, i32>,
    feature: PyReadonlyArray1<'py, i32>,
    threshold: PyReadonlyArray1<'py, f64>,
    default_left: PyReadonlyArray1<'py, u8>,
    cat_mask: PyReadonlyArray1<'py, u64>,
    value: PyReadonlyArray1<'py, f64>,
    tree_roots: PyReadonlyArray1<'py, i64>,
    tree_ends: PyReadonlyArray1<'py, i64>,
    base_offset: f64,
    x_fixed: PyReadonlyArray2<'py, f64>,
    w_pool: PyReadonlyArray2<'py, f64>,
    is_resampled: PyReadonlyArray1<'py, u8>,
    sample_indices: PyReadonlyArray2<'py, i64>,
    back_transform_mode: u8,
    smearing_factor: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let n_rows = x_fixed.shape()[0];
    let n_features = x_fixed.shape()[1];
    let n_pool = w_pool.shape()[0];
    let n_draws = sample_indices.shape()[1];
    if sample_indices.shape()[0] != n_rows {
        return Err(PyValueError::new_err("sample_indices row count mismatch"));
    }
    let l = left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let r = right.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let f = feature.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let t = threshold.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let dl = default_left.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let cm = cat_mask.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let v = value.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let roots: Vec<usize> = tree_roots
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ends: Vec<usize> = tree_ends
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let xs = x_fixed.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ws = w_pool.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let res_mask = is_resampled.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let idx: Vec<usize> = sample_indices
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&x| x as usize)
        .collect();
    let ens = TreeEnsemble {
        left: l,
        right: r,
        feature: f,
        threshold: t,
        default_left: dl,
        cat_mask: cm,
        value: v,
        tree_roots: &roots,
        tree_ends: &ends,
        base_offset,
        n_features,
    };
    let (m, s) = py
        .detach(|| {
            core_batch_tree_predict_resampled(
                &ens,
                xs,
                n_rows,
                ws,
                n_pool,
                res_mask,
                &idx,
                n_draws,
                back_transform_mode,
                smearing_factor,
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((PyArray1::from_vec(py, m), PyArray1::from_vec(py, s)))
}

#[pyfunction]
#[pyo3(signature = (y))]
fn mann_kendall_s(py: Python<'_>, y: PyReadonlyArray1<'_, f64>) -> PyResult<(i64, u64)> {
    let ys = y.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(py.detach(|| core_mann_kendall_s(ys)))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x, y, starts, block_len, rem_starts, rem_len))]
fn block_bootstrap_ols_moving<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    y: PyReadonlyArray1<'py, f64>,
    starts: PyReadonlyArray2<'py, i64>,
    block_len: usize,
    rem_starts: PyReadonlyArray1<'py, i64>,
    rem_len: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_boot = starts.shape()[0];
    let n_full = starts.shape()[1];
    let xs = x.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ys = y.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let st: Vec<usize> = starts
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let rs: Vec<usize> = rem_starts
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let out = py
        .detach(|| core_boot_moving(xs, ys, &st, n_boot, n_full, block_len, &rs, rem_len))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (x, fit, resid, starts, block_len, rem_starts, rem_len))]
fn block_bootstrap_ols_residual<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    fit: PyReadonlyArray1<'py, f64>,
    resid: PyReadonlyArray1<'py, f64>,
    starts: PyReadonlyArray2<'py, i64>,
    block_len: usize,
    rem_starts: PyReadonlyArray1<'py, i64>,
    rem_len: usize,
) -> PyResult<Bound<'py, PyArray1<f64>>> {
    let n_boot = starts.shape()[0];
    let n_full = starts.shape()[1];
    let xs = x.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let fs = fit.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let res = resid.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let st: Vec<usize> = starts
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let rs: Vec<usize> = rem_starts
        .as_slice()
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .iter()
        .map(|&v| v as usize)
        .collect();
    let out = py
        .detach(|| core_boot_residual(xs, fs, res, &st, n_boot, n_full, block_len, &rs, rem_len))
        .map_err(PyValueError::new_err)?;
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (query, pool, k))]
fn knn_l2_indices<'py>(
    py: Python<'py>,
    query: PyReadonlyArray2<'py, f64>,
    pool: PyReadonlyArray2<'py, f64>,
    k: usize,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let n_q = query.shape()[0];
    let d = query.shape()[1];
    let n_p = pool.shape()[0];
    if pool.shape()[1] != d {
        return Err(PyValueError::new_err("query and pool feature counts differ"));
    }
    let qs = query.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ps = pool.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let idx = py
        .detach(|| core_knn_l2_indices(qs, n_q, ps, n_p, d, k))
        .map_err(PyValueError::new_err)?;
    let out: Vec<i64> = idx.into_iter().map(|v| v as i64).collect();
    Ok(PyArray1::from_vec(py, out))
}

#[pyfunction]
#[pyo3(signature = (obs, obs_var, phi, q_var, init_mean, init_var))]
fn rts_kalman_1d<'py>(
    py: Python<'py>,
    obs: PyReadonlyArray1<'py, f64>,
    obs_var: PyReadonlyArray1<'py, f64>,
    phi: PyReadonlyArray1<'py, f64>,
    q_var: PyReadonlyArray1<'py, f64>,
    init_mean: f64,
    init_var: f64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    let o = obs.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ov = obs_var.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let ph = phi.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let qv = q_var.as_slice().map_err(|e| PyValueError::new_err(e.to_string()))?;
    let (m, p) = py
        .detach(|| core_rts_kalman_1d(o, ov, ph, qv, init_mean, init_var))
        .map_err(PyValueError::new_err)?;
    Ok((PyArray1::from_vec(py, m), PyArray1::from_vec(py, p)))
}

#[pymodule]
fn normet_rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(theil_sen_interval, m)?)?;
    m.add_function(wrap_pyfunction!(theil_sen_interval_cfg, m)?)?;
    m.add_function(wrap_pyfunction!(crps_rows, m)?)?;
    m.add_function(wrap_pyfunction!(angle_distances, m)?)?;
    m.add_function(wrap_pyfunction!(exact_tree_normalise, m)?)?;
    m.add_function(wrap_pyfunction!(exact_tree_normalise_multi, m)?)?;
    m.add_function(wrap_pyfunction!(exact_tree_rolling, m)?)?;
    m.add_function(wrap_pyfunction!(exact_tree_pdp_one, m)?)?;
    m.add_function(wrap_pyfunction!(batch_tree_predict, m)?)?;
    m.add_function(wrap_pyfunction!(batch_tree_predict_resampled, m)?)?;
    m.add_function(wrap_pyfunction!(mann_kendall_s, m)?)?;
    m.add_function(wrap_pyfunction!(block_bootstrap_ols_moving, m)?)?;
    m.add_function(wrap_pyfunction!(block_bootstrap_ols_residual, m)?)?;
    m.add_function(wrap_pyfunction!(knn_l2_indices, m)?)?;
    m.add_function(wrap_pyfunction!(rts_kalman_1d, m)?)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}
