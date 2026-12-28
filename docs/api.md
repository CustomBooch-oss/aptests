# API reference

All functions take inputs that `numpy.asarray` accepts (NumPy, pandas, Polars), with periods in rows. Rows are paired by position: row t of the test assets goes with row t of the factors. pandas inputs must have equal indexes, or aptests raises an error; NumPy arrays and Polars frames have no index, so they must already be in the same order. `align` matches panels by date. Date and text columns are refused, not read as returns.

## Results

Fields that mean the same in every result that has them:

- `names`: the labels of the estimates, one per row of `to_frame()`. The arrays (`params`, `risk_premia`, `std_errors()`, `tstats()`, `pvalues()`, `conf_int()`) are NumPy arrays in this order, also for pandas input. Where the estimates are not one per test asset, `asset_names` holds the test assets.
- `nobs` and `n_dropped`: the periods used, and those left out by `dropna=True`.
- `lags`: the Newey-West lags used (in `giglio_liao_xiu` the lags of an autoregression), the number chosen with `lags="auto"` or `"llsw"`.

::: aptests.TestResult

`aptests.SE_TYPES` lists the standard-error types of `fama_macbeth`: `("fama_macbeth", "shanken", "robust", "misspecification_robust")`; with `bootstrap`, `"bootstrap"` is added.

## Preparing the data

::: aptests.read_returns

::: aptests.align

::: aptests.sort_portfolios

::: aptests.characteristic_portfolios

::: aptests.check_data

::: aptests.DataCheckResult

## All at once

::: aptests.evaluate

::: aptests.advise

::: aptests.AdviceResult

::: aptests.Recommendation

::: aptests.Evaluation

## Alpha tests

::: aptests.alphas

::: aptests.AlphaResult

::: aptests.grs

::: aptests.grs_power

::: aptests.pesaran_yamagata

::: aptests.fan_liao_yao

::: aptests.pesaran_cd

## Stock characteristics

::: aptests.characteristic_premia

::: aptests.CharacteristicPremiaResult

::: aptests.monotonicity_test

## Spanning

::: aptests.huberman_kandel

::: aptests.step_down

::: aptests.kan_zhou_f1

::: aptests.kan_zhou_f2

::: aptests.kempf_memmel

## Two-pass regressions

::: aptests.fama_macbeth

::: aptests.four_split

::: aptests.leave_out

::: aptests.LeaveOutResult

::: aptests.csrt

::: aptests.rsquared_value_test

::: aptests.traded_premia_test

::: aptests.giglio_xiu

::: aptests.supervised_pca

::: aptests.omitted_factor_check

::: aptests.ThreePassResult

::: aptests.SupervisedPCAResult

::: aptests.OmittedFactorResult

::: aptests.PowerEnhancementResult

::: aptests.TwoPassResult

::: aptests.FourSplitResult

::: aptests.residual_factor_check

::: aptests.ResidualFactorResult

## Model comparison

::: aptests.compare_models

::: aptests.ModelComparisonResult

::: aptests.out_of_sample

::: aptests.OutOfSampleResult

::: aptests.model_confidence_set

::: aptests.ModelConfidenceSetResult

::: aptests.rsquared_test

::: aptests.sharpe_model_test

::: aptests.hj_distance_test

## Useless factors and identification

::: aptests.beta_test

::: aptests.BetaTests

::: aptests.rank_test

::: aptests.premia_test

::: aptests.premia_confidence_set

::: aptests.premia_interval

::: aptests.PremiaIntervalResult

## Stochastic discount factors

::: aptests.hj_distance

::: aptests.HJResult

::: aptests.hj_factor_selection

::: aptests.FactorSelectionResult

::: aptests.harvey_liu

::: aptests.HarveyLiuResult

::: aptests.feng_giglio_xiu

::: aptests.FengGiglioXiuResult

::: aptests.sdf_gmm

::: aptests.SDFResult

::: aptests.kozak_nagel_santosh

::: aptests.KozakNagelSantoshResult

::: aptests.weighted_chi2_sf

## Sharpe ratios

::: aptests.sharpe_ratio

::: aptests.deflated_sharpe

::: aptests.DeflatedSharpeResult

::: aptests.SharpeResult

::: aptests.sharpe_test

## Multiple testing

::: aptests.adjust_pvalues

::: aptests.giglio_liao_xiu

::: aptests.GiglioLiaoXiuResult

::: aptests.romano_wolf

::: aptests.RomanoWolfResult

::: aptests.tests_frame

## Bayesian

::: aptests.bayes_alpha_test

::: aptests.BayesAlphaResult

::: aptests.bryzgalova_huang_julliard

::: aptests.BryzgalovaHuangJulliardResult
