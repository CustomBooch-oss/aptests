# GMM estimation of the SDF

`sdf_gmm` estimates the linear stochastic discount factor in the form used by Cochrane (2005, ch. 13),

\[ m_t = 1 - b'(f_t - \mu), \]

on excess returns, from the moments \(E[R_t m_t] = \alpha\,1_N\) and \(E[f_t] = \mu\). It is the textbook counterpart of `hj_distance`, which takes gross returns and \(m_t = \lambda_0 + \lambda_1' f_t\).

\(b\) answers a different question from the risk premia \(\lambda\): \(b_j \neq 0\) means that factor \(j\) helps to price the assets given the other factors, while \(\lambda_j \neq 0\) means that factor \(j\) is priced. The implied premia are \(\lambda = \Sigma_f b\).

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(5)
T = 600
factors = 0.006 + 0.045 * rng.standard_normal((T, 2))
returns = 0.004 + factors @ rng.uniform(0.5, 1.5, (2, 10)) + 0.03 * rng.standard_normal((T, 10))

res = apt.sdf_gmm(returns, factors, lags=3)
print(res.params)  # [alpha, b_1, b_2]
print(res.tstats())  # misspecification-robust t-statistics
print(res.risk_premia)  # lambda = Sigma_f b
print(res.test)  # J test of the over-identifying restrictions
```

## Options

| Option | Effect |
| :--- | :--- |
| `intercept=True` (default) | adds Burnside's (2011) common pricing error \(\alpha\), the counterpart of a zero-beta rate. `intercept=False` imposes \(\alpha = 0\), as in Cochrane's textbook form. |
| `weighting="ols"` (default) | first-stage GMM with \(W = I\): a cross-sectional regression of mean returns on \(\widehat{\mathrm{cov}}(R_t, f_t)\). |
| `weighting="gls"` | \(W = \hat V_R^{-1}\), the inverse covariance matrix of the returns, as in Gospodinov, Kan and Robotti (2014). It does not depend on the model, so models with different factors are weighted alike. |
| `lags` | Newey-West lags for every standard error and the J test. |

The model-dependent two-step weight \(S^{-1}\) is not offered: the weight then depends on the model, so the pricing errors of different models are not measured on the same scale. The GLS weight is the model-free alternative.

## Standard errors

`res.std_errors(kind)`, `tstats`, `pvalues` and `conf_int` take

- `"misspecification_robust"` (the default), valid when the model misprices the assets, the usual case in practice (Gospodinov, Kan and Robotti 2014);
- `"robust"`, valid when the model prices the assets exactly.

Both account for the estimation of \(\mu\), of the covariances and, with GLS, of the weighting matrix.

## The J test

\[ J = T\,\hat e' \hat\Omega^{+} \hat e, \]

where \(\hat e\) are the pricing errors (`res.pricing_errors`), \(\hat\Omega\) their asymptotic covariance and \(P\) the number of parameters. It needs more test assets than parameters, \(N > P\). The usual limit is \(\chi^2_{N - P}\) (`fixed_b=False`); by default the p-value is from the fixed-b distribution, which allows for the estimation of \(\hat\Omega\). With the limit, in 10,000 simulations with \(T = 600\), \(N = 8\) and one factor, it rejected a correct SDF at the 5% level 5.1% of the time with the common pricing error \(\alpha\) and 5.4% without, with either weighting (`sdf_gmm_size` in `scripts/validation.py`). The t-test of the true \(b\) rejected 4.9% to 5.0% of the time. With many test assets relative to \(T\) the limit over-rejects: with 25 assets priced exactly by one factor it rejected 27% of the time at the 5% level with \(T = 120\), 14% with \(T = 240\) and 7.6% with \(T = 600\), while the exact GRS test on the same samples kept 5.0% to 5.2% (`gmm_many_assets_size`). The default rejected 6.5%, 5.9% and 5.2% in the same design (`small_sample_defaults`).
