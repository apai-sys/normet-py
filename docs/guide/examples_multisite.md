# Multi-site batch pipelines

When you have one long-format DataFrame with many stations, use the multisite
drivers:

```python
df_norm = nm.do_all_multisite(
    df, site_col="station_id", target="PM2.5",
    covariates=feats, backend="flaml",
    n_samples=300, n_cores=8,
)

df_decomp = nm.decompose_multisite(
    df, site_col="station_id", target="PM2.5",
    method="emission", covariates=feats, n_cores=8,
)
```

Both return long-format DataFrames keyed by the original site column, so you
can plot/group like any other tidy table. Failed sites are warned and skipped,
not raised.

For other per-site operations, the generic helper `nm.multisite_apply`
parallelises any callable that takes a per-site DataFrame and returns a
DataFrame.


## Check site completeness

For `multisite_apply` and `do_all_multisite`, use `on_error="raise"` when
every station is required. The default `"warn"` can return partial results.
Inspect `out.attrs["expected_sites"]`, `successful_sites`, `empty_sites` and
`failed_sites` (a mapping from ID to error message) before aggregating.
Save that information separately when exporting CSV. A joint ICN run that
fails as a whole cannot be recovered by silently changing the station set.

## Resume independent station fits

Use a private, trusted local directory. Give the same directory to a retry.

```python
out = nm.do_all_multisite(
    df, "station_id", "PM2.5", covariates=feats,
    checkpoint_dir="runs/stations", on_error="raise", seed=42,
)
print(out.attrs["reused_sites"], out.attrs["attempt_log"])
```

The driver saves each nonempty station result as it completes. A retry checks
both the archive and its manifest before loading. Changes to station data,
settings, the shared weather pool, Python, the package source or recorded
numeric dependencies invalidate the corresponding keys. Changing a pooled
reference can invalidate every station. Keep external inputs immutable or
start a fresh directory if their contents change outside the supplied data.

Each completed attempt writes an `attempt-*.json` file with a status, row
count and any exception message per site, including attempts that then raise.
A killed process may leave only the completed station archives. The driver
does not reuse empty results or failures. Joint Chronos fits depend on the
whole cohort and reject per-station checkpoints. Use access controls on the
directory because the files can contain observations, models and error details.
