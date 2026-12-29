# Which test do I need?

Start from the question you are asking. To run the standard checks of a model at once, use `evaluate` (see [Getting started](getting-started.md#every-check-at-once)).

## "Does my factor model price these assets?"

The null, the hypothesis tested, is that every test asset's alpha (intercept on the factors) is zero. The usual choice, with traded factors and more periods than assets, is `grs`.

| Situation | Use |
|---|---|
| Each asset's alpha and t-statistic, and the Fama-French summary statistics | [`alphas`](guide/alpha-tests.md#each-assets-alpha-alphas) |
| Traded factors, more periods than assets (the usual case) | [`grs`](guide/alpha-tests.md) |
| Many assets, possibly more than periods (individual stocks) | [`pesaran_yamagata`](guide/alpha-tests.md#many-assets-pesaran-yamagata) |
| Many assets, of which only a few may be mispriced | [`fan_liao_yao`](guide/alpha-tests.md#a-few-mispriced-assets-among-many-fan_liao_yao) |
| Do the residuals still move together, as if a factor were missing? | [`pesaran_cd`](guide/alpha-tests.md#are-the-residuals-correlated-across-assets-pesaran_cd) |
| You want the strength of evidence for the model, not a p-value | [`bayes_alpha_test`](guide/bayesian.md) |
| Non-traded factors (macro, consumption), or the pricing errors of a cross-sectional regression | [`csrt`](guide/fama-macbeth.md#are-the-pricing-errors-zero-csrt) |
| The GRS statistic reached through the spanning framework | [`kan_zhou_f1`](guide/alpha-tests.md) |

## "Do these new assets (or factors) add anything to my benchmark set?"

This is a spanning question: can an investor holding the benchmarks do better by adding the test assets?

| Question | Use |
|---|---|
| Do they improve the whole mean-variance frontier? | [`huberman_kandel`](guide/spanning.md) |
| Which part fails: the tangency (means) or the minimum-variance portfolio? | [`step_down`](guide/spanning.md#which-part-fails-step_down) |
| Do they change the global minimum-variance portfolio? | [`kempf_memmel`](guide/spanning.md#minimum-variance-only-kempf_memmel) |

## "Is this factor priced, and how big is its premium?"

Use [`fama_macbeth`](guide/fama-macbeth.md).

- Report the **misspecification-robust** standard errors unless you have reason to believe the model prices the assets exactly. The guide explains the four choices.
- First check that the premia are identified, using the first rows of the table below.

!!! warning "Weak or missing factors"

    A factor with no betas, or betas collinear with the intercept, can look priced when it is not.

    **If factors may be missing from the model, use [`giglio_xiu`](guide/fama-macbeth.md#omitted-factors-giglio_xiu) instead.** The robust standard errors do not repair a premium biased by a missing factor.

| Question | Use |
|---|---|
| Does each factor have betas, or is it useless? | [`beta_test`](guide/identification.md#does-every-factor-have-betas-beta_test) |
| Are the premia identified as a whole? | [`rank_test`](guide/identification.md#are-the-premia-identified-rank_test) |
| Is the premium equal to a given value, even if the betas are weak? | [`premia_test(test_assets, factors, risk_premia)`, `premia_interval` for the whole confidence set of one premium, and `premia_confidence_set` over a grid of your own](guide/identification.md#testing-premia-when-identification-is-weak-premia_test). By default they also test that the model prices the assets |
| Are the betas all equal, so the factor cannot explain the cross-section? | [`beta_test(null="equal")`](guide/identification.md#equal-betas-nullequal) |
| Are all the premia zero? | [`TwoPassResult.wald_test`](guide/fama-macbeth.md#are-all-the-premia-zero-wald_test), or `premia_test` at zero if identification is in doubt |
| Does a traded factor's premium equal its mean return? | [`traded_premia_test`](guide/fama-macbeth.md#does-a-traded-factor-price-itself-traded_premia_test) |
| The model may omit factors, or the factor is measured with noise? | [`giglio_xiu`](guide/fama-macbeth.md#omitted-factors-giglio_xiu), with many test assets |
| The model may omit factors, and few test assets load on the factor? | [`supervised_pca`](guide/fama-macbeth.md#weak-factors-supervised_pca), with many test assets |
| A weak factor, and the errors share a factor the model leaves out that earns little premium itself? | [`four_split`](guide/fama-macbeth.md#weak-and-missing-factors-together-four_split) |
| Does a model of traded factors miss a priced factor? | [`omitted_factor_check`](guide/fama-macbeth.md#does-the-model-miss-a-factor-omitted_factor_check) |
| Test assets that start late, end early or have gaps? | [`fama_macbeth(unbalanced=True)`](guide/fama-macbeth.md#assets-with-missing-returns-unbalancedtrue) |
| Do the premia or the R-squared rest on a few test assets? | [`leave_out`](guide/fama-macbeth.md#do-a-few-assets-drive-the-result-leave_out) |
| Is the cross-sectional R-squared 1 (exact pricing) or 0 (no explanatory power)? | [`rsquared_value_test`](guide/fama-macbeth.md#how-precise-is-the-r-squared) |
| Is a high R-squared real, or left over from factors only weakly related to the true ones? | [`residual_factor_check`](guide/fama-macbeth.md#is-a-high-r-squared-real-residual_factor_check) |
| Does a traded factor's four-split premium equal its mean? | [`four_split(bootstrap=999)` and `traded_premia_test()`](guide/fama-macbeth.md#weak-and-missing-factors-together-four_split) |
| Small-sample intervals for the premia? | `fama_macbeth(bootstrap=999)` and `conf_int("bootstrap")` |

**Which `premia_test` method?** With heteroskedastic or autocorrelated returns, use the default `"ar"` with `lags`. For a small sample with i.i.d. returns, or for many test assets, see the box.

??? note "Details: small samples and many test assets"

    - **Small sample, i.i.d. returns:** use `"grs_far"` for the joint test. It keeps its size however weak the betas are.
    - **Many test assets:** `"gls_lm"` (or `"clr"` for one factor) has more power, because its degrees of freedom are the number of factors, not of assets.
    - On its own `"gls_lm"` can accept premia where the model fits worst, so run `"jgls"` beside it.
    - `"clr"` treats the factor means as known and rejects a true premium too often when the factor is a return. Use `"gls_lm"` with `"jgls"` there.

## "Is this smaller model as good as the bigger one?"

For nested models of traded factors (for example CAPM inside FF3), ask whether the extra factors have zero alpha on the smaller model's factors:

- frequentist: `grs(extra_factors, small_model_factors)`;
- Bayesian: `bayes_alpha_test(extra_factors, small_model_factors)`, which gives a posterior probability for the smaller model.

The test assets drop out of this comparison (Barillas and Shanken 2018), so you do not need them.

To see the usual statistics of several models side by side, use [`compare_models`](guide/model-comparison.md#several-models-side-by-side-compare_models). It describes each model and does not test which is better.

To test which of two models is better, choose by what you compare:

- **Cross-sectional R-squared on the same test assets:** [`rsquared_test`](guide/model-comparison.md) tests equality, nested or not, traded or non-traded factors. For models that are not nested, read the conditions on that page first.
- **HJ distances of two SDFs:** [`hj_distance_test`](guide/model-comparison.md#comparing-by-hj-distance-hj_distance_test).
- **Highest Sharpe ratio attainable by combining each model's traded factors:** [`sharpe_model_test`](guide/model-comparison.md#comparing-by-sharpe-ratio-sharpe_model_test), without test assets.

## "How far is my SDF from pricing the assets?"

An SDF is a stochastic discount factor. Use [`hj_distance`](guide/hj-distance.md), on gross returns (1 + r).

- The Hansen-Jagannathan (HJ) distance compares models with different factors on the same assets, and comes with a specification test.
- [`hj_factor_selection`](guide/hj-distance.md#choosing-the-factors-hj_factor_selection) chooses among candidate factors by it.
- To estimate the SDF in the textbook form m = 1 - b'(f - Ef) on excess returns, with its J test, use [`sdf_gmm`](guide/sdf-gmm.md).

## "Is this strategy's Sharpe ratio really higher?"

Use [`sharpe_ratio`](guide/sharpe.md) for each ratio's confidence interval, and [`sharpe_test`](guide/sharpe.md#comparing-two-ratios-sharpe_test) to test that two ratios are equal.

## "I tested many factors or strategies. Which results survive?"

It depends on what you have.

- **All the return series:** [`romano_wolf`](guide/multiple-testing.md#many-signals-against-a-benchmark-romano_wolf) finds which alphas differ from zero, allowing for all the tests and the correlation between series.
- **Only the best strategy's returns and the number tried:** [`deflated_sharpe`](guide/sharpe.md#the-best-of-many-deflated_sharpe).
- **Only p-values:** [`adjust_pvalues`](guide/multiple-testing.md) (`n_tests` if you have only the best ones). Holm controls the chance of any false positive, Benjamini-Yekutieli the share of false discoveries.

**Which funds or managers have skill?** Use [`giglio_liao_xiu`](guide/multiple-testing.md#which-funds-have-skill-giglio_liao_xiu). It allows for factors missing from the model, whose premia look like skill otherwise.

??? note "Details: funds with gaps or autocorrelation"

    With `unbalanced=True` funds may open, close and have gaps. `lags=4` allows for autocorrelated monthly returns.

Other questions about many candidates:

- **Pick factors with the adjustment built in:** [`harvey_liu`](guide/multiple-testing.md#choosing-factors-from-many-candidates-harvey_liu). It selects a useless candidate too often if the candidate's mean is far from zero.
- **Does one new factor add to hundreds of existing ones?** [`feng_giglio_xiu`](guide/multiple-testing.md#a-new-factor-against-the-zoo-feng_giglio_xiu).
- **Posterior probability that each candidate belongs in the SDF,** robust to weak factors: [`bryzgalova_huang_julliard`](guide/bayesian.md#which-factors-belong-in-the-sdf-bryzgalova_huang_julliard).
- **Compare models on periods not used to estimate them:** [`out_of_sample`](guide/model-comparison.md#out-of-sample-out_of_sample-and-model_confidence_set), and the model confidence set to find the best allowing for noise.
- **Dozens of characteristic portfolios:** [`kozak_nagel_santosh`](guide/characteristics.md) estimates one SDF on all of them, shrinking instead of selecting. `characteristic_portfolios` builds the portfolios from stock returns and characteristics.

## "Does a stock characteristic predict returns?"

- Build portfolios with [`sort_portfolios`](guide/sorts.md).
- Test whether their mean returns rise at every step with [`monotonicity_test`](guide/sorts.md#do-mean-returns-rise-at-every-step-monotonicity_test).
- Hold other characteristics fixed with [`characteristic_premia`](guide/sorts.md#regressions-on-characteristics-characteristic_premia).

## "Do the betas change, or did the alpha disappear after a date?"

Both work with `alphas` and `grs`: see [betas that change over time](guide/alpha-tests.md#betas-that-change-over-time) and [before and after a date](guide/alpha-tests.md#before-and-after-a-date).

## "Is my sample long enough?"

Ask [`grs_power`](guide/alpha-tests.md#is-the-sample-long-enough-grs_power) how often the GRS test would find a model that misses a given Sharpe ratio.

## "Which lags?"

With autocorrelated returns, the choice depends on the test:

- **One estimate at a time** (the t-tests of `alphas`, `fama_macbeth` and others): `lags="andrews"`, or `lags="auto"` where `"andrews"` needs more periods than you have.
- **Several assets or restrictions at once** (`grs(robust=True)`, `csrt(robust=True)`, `sdf_gmm`, `premia_test`): `lags="llsw"`.

!!! warning

    Do not use `"andrews"` for several assets or restrictions at once in short samples. It has no fixed-b p-value, so the test falls back on the chi-square one, which rejects far too often with many assets.

With `bootstrap`, `"auto"` chooses the block length. The [Fama-MacBeth guide](guide/fama-macbeth.md#choosing-the-lags) compares the choices.
