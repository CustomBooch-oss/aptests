# Tutorial: testing a new factor

You have built a new factor, say a long-short portfolio sorted on a firm characteristic. Does it belong in a factor model? This tutorial answers that in five steps, on simulated data where the answer is known: the new factor is priced, and the existing ones do not explain it.

| Step | Question | Function |
|---|---|---|
| 1 | Do the test assets have <abbr tabindex="0" title="How strongly an asset moves with a factor, also called its beta. With a beta of 1.2, a rise of 1% in the factor goes with a rise of 1.2% in the asset, if the other factors stay the same.">betas</abbr> on the new factor? | `beta_test`, `rank_test` |
| 2 | Do the existing factors already explain it? | `grs`, `bayes_alpha_test` |
| 3 | Does adding it improve how the model prices the test assets? | `hj_distance`, `hj_distance_test` |
| 4 | What is its <abbr tabindex="0" title="The extra average return for one unit of exposure to a factor.">risk premium</abbr>, with honest standard errors? | `fama_macbeth` |
| 5 | How many factors did you try before this one? | `adjust_pvalues` |

## The data

```python
import numpy as np
import pandas as pd
import aptests as apt

rng = np.random.default_rng(42)
T, N = 600, 25  # 50 years of months, 25 test portfolios

factors = pd.DataFrame(
    {
        "mkt": 0.006 + 0.045 * rng.standard_normal(T),
        "smb": 0.002 + 0.030 * rng.standard_normal(T),
        "new": 0.006 + 0.020 * rng.standard_normal(T),  # the candidate, unrelated to mkt and smb
    }
)
old = factors[["mkt", "smb"]]
betas = np.column_stack([rng.uniform(0.8, 1.2, N), rng.uniform(-0.5, 1.0, N), rng.uniform(-0.5, 1.5, N)])
assets = factors.to_numpy() @ betas.T + 0.01 * rng.standard_normal((T, N))  # priced by all three factors
```

All returns are monthly <abbr tabindex="0" title="A return minus the risk-free rate.">excess returns</abbr>. For real data, put your own in their place, one row per period, as NumPy, pandas or Polars.

## 1. Do the test assets have betas on it?

If the test assets do not move with a factor, its risk premium is not identified, and its <abbr tabindex="0" title="An estimate divided by its standard error. Beyond about 2, up or down, is usually called significant.">t-statistic</abbr> can look significant when it is not ([identification](guide/identification.md)).

```python
for res in apt.beta_test(assets, factors):
    print(res)
print(
    apt.rank_test(assets, factors, rng=0)
)  # rejecting means the premia of the three-factor model are identified
```

All three factors have betas, and the rank test rejects reduced rank. The premia can be estimated.

## 2. Do the existing factors explain it?

A factor that is a traded portfolio is explained by the existing model if its <abbr tabindex="0" title="The average excess return of an asset beyond what its exposure to the factors earns.">alpha</abbr> on the existing factors is zero. This is a [spanning](guide/spanning.md) question about the factor itself: the test assets are not needed to answer it (Barillas and Shanken 2017).

```python
print(apt.grs(factors["new"], old))  # alpha of the new factor on mkt and smb
# posterior probability that the old model already prices the new factor
print(apt.bayes_alpha_test(factors["new"], old).summary())
```

The GRS <abbr tabindex="0" title="How often chance alone would give a result at least this extreme if the null hypothesis were true. Below 5% is usually called significant.">p-value</abbr> is small, and so is the <abbr tabindex="0" title="How likely a statement is after seeing the data, given what was assumed before.">posterior probability</abbr> that the old model prices the new factor. So mkt and smb do not explain its average return: it adds to the investment opportunity set.

## 3. Does adding it improve pricing?

Compare the two models on the same test assets. The alpha tests ask whether each model prices the assets. The <abbr tabindex="0" title="The Hansen-Jagannathan distance: the largest pricing error of any portfolio of the test assets, per unit of root mean square payoff. Zero means that the model prices them all.">HJ distance</abbr> measures how far each model's <abbr tabindex="0" title="The stochastic discount factor: the random quantity that turns payoffs into prices. Each asset-pricing model implies one.">SDF</abbr> is from pricing them.

```python
rf = np.full(T, 0.003)
gross = 1 + assets + rf[:, None]
for f in [old, factors]:
    hj = apt.hj_distance(gross, f, rng=0)
    print(" + ".join(f.columns), apt.grs(assets, f).pvalue, hj.distance, hj.test.pvalue)
print(apt.hj_distance_test(gross, old, factors))  # is the difference more than chance?
```

- **Each model alone:** both tests reject the two-factor model and not the three-factor model. The HJ distance falls by about a third when the new factor is added.
- **The difference:** one model rejected and the other not does not show that the second is better. `hj_distance_test` tests the difference itself, and finds it here.

## 4. What is its premium?

Use Fama-MacBeth with <abbr tabindex="0" title="Standard errors that allow for a model that does not price the assets exactly.">misspecification-robust standard errors</abbr>, which stay valid if the model is wrong ([guide](guide/fama-macbeth.md)).

```python
res = apt.fama_macbeth(assets, factors)
print(res.summary())
print(res.to_frame().loc["new"])  # the new factor's premium, standard errors and t-statistics
```

The new factor's premium is close to its sample mean, as it should be for a traded factor. Its misspecification-robust t-statistic is near 5.

If the betas on your factor are small, use the [Anderson-Rubin-type test](guide/identification.md#testing-premia-when-identification-is-weak-premia_test), `premia_test`, which is valid however weak they are. It tests a full vector of premia, for example a value for every factor implied by a theory.

## 5. How many factors did you try?

If this is the best of 20 candidates, read its p-value against the other 19: collect them all and adjust them ([multiple testing](guide/multiple-testing.md)).

```python
# say, 19 failed candidates and this one
tried = np.concatenate([rng.uniform(size=19), [apt.grs(factors["new"], old).pvalue]])
print(apt.adjust_pvalues(tried, method="by")[-1])  # adjusted p-value of the new factor
```

Many factors have also been tried in the literature. Harvey, Liu and Zhu (2016) therefore suggest requiring a t-statistic above about 3 for a new one.

## Everything at once

`evaluate` runs the standard checks of the extended model and prints one report:

```python
print(apt.evaluate(assets, factors, risk_free=rf).summary())
```

It does not run steps 2 and 5, which compare the new factor with the old model and with the other candidates.

## References

- Barillas and Shanken (2017), Which alpha?, *Review of Financial Studies*.
- Harvey, Liu and Zhu (2016), ... and the cross-section of expected returns, *Review of Financial Studies*.
