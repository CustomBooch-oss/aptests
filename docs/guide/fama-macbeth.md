
# Fama-MacBeth and standard errors



`fama_macbeth` estimates factor risk premia with the two-pass cross-sectional regression:



1. **First pass.** Regress each test asset on the factors over the full sample to get betas \(\hat B\).

2. **Second pass.** Regress mean returns on the betas: \(\hat\gamma = (X'WX)^{-1}X'W\bar R\), with \(X = [\mathbf 1, \hat B]\).



Fama and MacBeth (1973) run the second pass every period and average. With full-sample betas this gives exactly the same \(\hat\gamma\), so aptests computes it in one step.



```python
import numpy as np

import aptests as apt


rng = np.random.default_rng(3)

T = 360

factors = 0.005 + 0.04 * rng.standard_normal((T, 3))

portfolios = (
    factors @ rng.uniform(0.3, 1.5, (3, 25))
    + 0.003 * rng.standard_normal(25)
    + 0.02 * rng.standard_normal((T, 25))
)


res = apt.fama_macbeth(portfolios, factors)

print(res.names)  # ['const', 'factor_0', 'factor_1', 'factor_2']

print(res.risk_premia)  # risk premia (per period)

print(res.rsquared)  # cross-sectional R^2

for kind in ("fama_macbeth", "shanken", "robust", "misspecification_robust"):
    print(kind, res.tstats(kind))
```



Before reading the premia, check that they are identified: a useless factor can look priced. See [Useless factors and identification](identification.md).



## The four standard errors



| `kind` | Accounts for estimated betas | Heteroskedasticity / autocorrelation | Valid if the model misprices the assets |

|---|---|---|---|

| `"fama_macbeth"` | no | heteroskedasticity, through the time series of estimates; no autocorrelation | no |

| `"shanken"` | yes (Shanken 1992) | no (i.i.d. homoskedastic) | no |

| `"robust"` | yes | yes (`lags` for Newey-West) | no |

| `"misspecification_robust"` | yes | yes | **yes** (Kan, Robotti and Shanken 2013) |



**Which to report.** Factor models are rejected by GRS more often than not, so the model is usually misspecified. The misspecification-robust errors are then the ones that are valid. Report them, and show the others alongside if a conclusion depends on the choice.



On the Fama-French 25 portfolios with the three-factor model, the market premium has t = −2.07 with the classic errors and −1.92 once misspecification is allowed (see the [example](../fama-french.md)). With GLS weights and real mispricing, the errors that assume a correct model can be far too small.



## Options



- `weighting="gls"` uses \(W = \hat V_R^{-1}\), the inverse sample covariance of returns. GLS estimates are more efficient when the model is right and more sensitive to misspecification. The robust errors account for \(W\) being estimated.

- `intercept=False` drops the zero-beta rate. Use it with excess returns when the model implies a zero intercept.

- `lags` sets Newey-West lags for the two robust covariances.



## The Shanken correction, exactly



With full-sample betas, Shanken's (1992) covariance can be written in terms of the Fama-MacBeth one:



\[ \operatorname{Var}_{\text{Shanken}} = (1 + c)\operatorname{Var}_{\text{FM}} - c\,\frac{\Sigma_F^*}{T}, \qquad c = \hat\gamma_1' \Sigma_F^{-1} \hat\gamma_1, \]



where \(\Sigma_F^*\) is the factor covariance, bordered by zeros for the intercept. A version that circulates online adds \(\Sigma_F^*/T\) instead. That counts the factor variance twice and can overstate the factor-premium standard errors by up to about \(\sqrt 2\).



## Relation to linearmodels



- `linearmodels.asset_pricing.LinearFactorModel` gives the same \(\hat\gamma\). Its GMM standard errors equal `"misspecification_robust"` times \(\sqrt{T/(T-K-1)}\).

- `linearmodels.panel.FamaMacBeth`, given estimated betas, gives the classic `"fama_macbeth"` errors (times \(\sqrt{T/(T-1)}\)). It is designed for regressors observed each period, such as firm characteristics.
