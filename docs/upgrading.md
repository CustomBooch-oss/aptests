# Upgrading

## To 2.1

Most code runs unchanged, but many p-values differ: they are corrected for short samples by default. Estimates, standard errors and statistics are the same, except the statistics of `csrt`, `pesaran_cd` and `fan_liao_yao`, the standard errors of `feng_giglio_xiu`, some results with `lags="auto"`, and the faults fixed. To get the 2.0 p-value:

| Call | Pass |
| :--- | :--- |
| `grs`, `csrt`, `huberman_kandel` with `robust=True`; `sdf_gmm`, `premia_test`, `premia_interval`, `premia_confidence_set`, `traded_premia_test`, `sharpe_test`, `sharpe_model_test`, `rsquared_test`, `hj_distance_test` | `fixed_b=False` |
| `rank_test`, `beta_test(robust=True)`, `hj_distance` | `bootstrap=0` |
| `pesaran_cd` | `robust=False` |
| `pesaran_yamagata`, `feng_giglio_xiu` | `small_sample=False` |
| `fan_liao_yao` | `small_sample=False, threshold_c=1` |

A few calls that gave meaningless results are now refused: `hj_distance` with fewer than about two periods for each test asset (unless `bootstrap=0`), and `sdf_gmm` with no more periods than test assets. `evaluate` and `aptests report` use the new p-values; for the old ones call the tests themselves.

For the same bootstrap p-value each time, pass `rng=0`. `advise` now asks for `traded=True` or `False`, and `premia_test` with `"jfm"` or `"clr"` for `factor_means="fixed"`; both only warn. The [full changelog of 2.1.0](https://github.com/CustomBooch-oss/aptests/blob/v2.1.0/CHANGELOG.md) has the reasons and the rates.

## To 2.0

Most code runs unchanged. These changes can alter a result or stop a call; the [full changelog](https://github.com/CustomBooch-oss/aptests/blob/v2.1.0/CHANGELOG.md) lists everything, with the bugs fixed.

### Numbers that change

| Call | What changes | To get the 1.x result |
| :--- | :--- | :--- |
| `premia_test`, `premia_confidence_set`, `premia_interval` with `method="grs_far"`, `"gls_lm"` or `"fm_lm"` | the sampling error of the factor means now counts, without which a true premium of a traded factor was rejected up to 25% of the time at 5% | `factor_means="fixed"` |
| `rsquared_test` with nested models (already in 1.5.4) | tests the prices of covariance risk of the extra factors, not their premia; the old test was wrong with correlated factors | none: do not use it |
| `feng_giglio_xiu` with a priced factor | standard errors are smaller, most of all with `lags`; the test of a zero loading is unaffected | none |
| `lags="auto"` and `"andrews"` in `sharpe_ratio`, `sharpe_test`, `sdf_gmm` and `huberman_kandel(robust=True)`, among others (already in 1.5.4) | the number of lags no longer depends on the units of the returns | pass the number of lags |

### Calls that need a change

- `result.conf_int("robust", 0.9)` is now `result.conf_int("robust", confidence_level=0.9)`.
- Arrays in results cannot be written to. Copy one first: `premia = result.risk_premia.copy()`.
- Frames with a date index must be in order of time, without repeated dates. `align` sorts them. For a resample of the periods, call `reset_index(drop=True)` first.
- More data that cannot be returns is refused, such as codes for missing values like -9999 or -99 in decimals (already in 1.5.4).
- `huberman_kandel`, `kempf_memmel`, `kan_zhou_f1`, `kan_zhou_f2` and `step_down` refuse benchmarks and test assets in different units (one in percent, the other in decimals).
- Modules inside the package have moved. Import names from `aptests` itself, not from `aptests.two_pass` and the like, which were never public.
