# Tutorial: testing a new factor

You have built a new factor, say a long-short portfolio sorted on some firm characteristic, and want to know whether it belongs in a factor model. This tutorial walks through the checks in order, on simulated data where the answer is known: the new factor is priced and not explained by the existing ones.

The questions, in order:

1. Do the test assets have betas on the new factor?
2. Do the existing factors already explain it?
3. Does adding it improve how the model prices the test assets?
4. What is its risk premium, with honest standard errors?
5. How many factors did you try before this one?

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

All returns are monthly excess returns. With real data, replace these arrays with your own, periods in rows, as NumPy, pandas or Polars.

## 1. Do the test assets have betas on it?

A factor that the test assets do not load on has no identified risk premium, and its Fama-MacBeth t-statistic can look significant when it is not (see [identification](guide/identification.md)).

```python
for res in apt.beta_test(assets, factors):
    print(res)
print(
    apt.rank_test(assets, factors, rng=0)
)  # rejecting means the premia of the three-factor model are identified
```

All three factors have betas, and the rank test rejects reduced rank, so the premia can be estimated.

## 2. Do the existing factors explain it?

If the new factor is a traded portfolio, the existing model explains it when its alpha on the existing factors is zero. This is a [spanning](guide/spanning.md) question about the factor itself, and Barillas and Shanken (2017) show the test assets are not needed to answer it.

```python
print(apt.grs(factors["new"], old))  # alpha of the new factor on mkt and smb
# posterior probability that the old model already prices the new factor
print(apt.bayes_alpha_test(factors["new"], old).summary())
```

A small GRS p-value and a low posterior probability say that mkt and smb do not explain the new factor's average return: it adds to the investment opportunity set.

## 3. Does adding it improve pricing?

Compare the two models on the same test assets. The alpha tests ask whether each model prices the assets; the HJ distance measures how far each model's SDF is from pricing them.

```python
rf = np.full(T, 0.003)
gross = 1 + assets + rf[:, None]
for f in [old, factors]:
    hj = apt.hj_distance(gross, f, rng=0)
    print(" + ".join(f.columns), apt.grs(assets, f).pvalue, hj.distance, hj.test.pvalue)
print(apt.hj_distance_test(gross, old, factors))  # is the difference more than chance?
```

Both tests reject the two-factor model and not the three-factor model, and the HJ distance falls by about a third when the new factor is added. One model rejected and the other not does not show that the second is better: `hj_distance_test` tests the difference itself, and finds it here.

## 4. What is its premium?

Use Fama-MacBeth with **misspecification-robust** standard errors, which stay valid if the model is wrong (see the [guide](guide/fama-macbeth.md)). For a factor whose betas are small, the [Anderson-Rubin-type test](guide/identification.md#testing-premia-when-identification-is-weak-premia_test) is valid however weak they are.

```python
res = apt.fama_macbeth(assets, factors)
print(res.summary())
print(res.to_frame().loc["new"])  # the new factor's premium, standard errors and t-statistics
```

The new factor's premium is close to its sample mean, as it should be for a traded factor, with a misspecification-robust t-statistic near 5. `premia_test` tests a full vector of premia, for example a value for every factor implied by a theory.

## 5. How many factors did you try?

If this is the best of 20 candidates, its p-value must be read against the other 19. Collect all their p-values and adjust them (see [multiple testing](guide/multiple-testing.md)).

```python
# say, 19 failed candidates and this one
tried = np.concatenate([rng.uniform(size=19), [apt.grs(factors["new"], old).pvalue]])
print(apt.adjust_pvalues(tried, method="by")[-1])  # adjusted p-value of the new factor
```

Harvey, Liu and Zhu (2016) suggest requiring a t-statistic above about 3 for a new factor, given how many have been tried in the literature.

## Everything at once

`evaluate` runs the standard checks of the extended model and prints one report:

```python
print(apt.evaluate(assets, factors, risk_free=rf).summary())
```

It does not run steps 2 and 5, which compare the new factor with the old model and with the other candidates.

## References

- Barillas and Shanken (2017), Which alpha?, *Review of Financial Studies*.
- Harvey, Liu and Zhu (2016), ... and the cross-section of expected returns, *Review of Financial Studies*.
