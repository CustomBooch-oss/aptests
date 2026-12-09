
# Useless factors and identification



A two-pass regression can report a significant risk premium for a factor that has nothing to do with returns. Kan and Zhang (1999) show that when a factor's betas are all zero (a **useless factor**) and the model is misspecified, as factor models usually are, its Fama-MacBeth t-statistic does not converge to a standard normal and the factor looks "significant" far more often than 5% of the time. Gospodinov, Kan and Robotti (2014, 2017) show the same for any model whose risk premia are not identified: when the matrix of betas, together with the intercept column, does not have full rank.



So before reading [`fama_macbeth`](fama-macbeth.md) premia, check two things:



1. **Does every factor have betas?** `beta_test`

2. **Are the premia identified as a whole?** `rank_test`



```python
import numpy as np

import aptests as apt


rng = np.random.default_rng(6)

T, N = 600, 10

market = 0.006 + 0.045 * rng.standard_normal(T)

noise = 0.01 * rng.standard_normal(T)  # a "factor" unrelated to the assets

factors = np.column_stack([market, noise])

assets = np.outer(market, rng.uniform(0.5, 1.5, N)) + 0.02 * rng.standard_normal((T, N))


for name, res in zip(["market", "noise"], apt.beta_test(assets, factors)):
    print(name, res.pvalue)  # market: tiny; noise: large, so its betas are all zero


print(apt.rank_test(assets, factors).pvalue)  # large: the premia are not identified

print(apt.rank_test(assets, factors, bootstrap=199, rng=0).pvalue)  # the same, by bootstrap
```



## Does every factor have betas? `beta_test`



For each factor, `beta_test` tests that all test assets have zero beta on it. By default it is the exact F test



\[ F_k = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_{-k}|}{|\hat\Sigma|} - 1\right) \sim F(N,\ T - K - N), \]



where \(\hat\Sigma\) and \(\hat\Sigma_{-k}\) are the residual covariances with and without factor \(k\). It is exact under i.i.d. normal residuals, like GRS.



With `robust=True` it is a Wald test with heteroskedasticity-robust (and, with `lags`, Newey-West) standard errors. Use it if the residual variance moves with the factor being tested. In samples of usual size it over-rejects when there are many assets: in simulations with \(N = 25\) and \(T = 720\), it rejected a useless factor about 13% of the time at the 5% level. The exact F test stayed close to 5% in the same simulations. With `robust=True`, pass `bootstrap=999` (and an `rng`) for wild-bootstrap p-values instead, which rejected 4% of the time in the same simulations.



A factor that fails to reject is a warning: its risk premium is not identified, and its t-statistic means little.



## Are the premia identified? `rank_test`



Even when every factor has betas, the premia can still be unidentified. A factor whose betas are the same for every asset is collinear with the intercept, and two factors can have betas that are linear combinations of each other. What matters is that \([\mathbf 1_N, B]\) has full column rank \(K + 1\).



`rank_test` tests the null that it does **not** (reduced rank), using the Kleibergen and Paap (2006) statistic with robust standard errors. **Rejecting is good news**: it is evidence that the premia are identified.



- `intercept=True` (the default) tests \([\mathbf 1_N, B]\), for models with a zero-beta rate, as in `fama_macbeth`'s default.

- `intercept=False` tests \(B\) alone, for models without an intercept.



With one factor and `intercept=False`, the rank test is the same as `beta_test(robust=True)`.



!!! warning "Size with many assets"

    The rank test needs robust standard errors: its homoskedastic version (Cragg and Donald 1997) can reject a true null more than half the time when the residual variance moves with the factors. The robust version also over-rejects with many assets when its p-value comes from the \(\chi^2\) distribution: about 10% to 17% at the 5% level with \(N = 25\) and \(T = 720\) in simulations. **Pass `bootstrap=999`** (and an `rng`) for wild-bootstrap p-values, which rejected 3.5% to 4% of the time in the same simulations. The bootstrap keeps heteroskedasticity and the correlation across assets, and with `lags` it also keeps autocorrelation, by using blocks. A large statistic, as for the Fama-French model on the 25 portfolios (KP = 275 on 22 degrees of freedom), is not in doubt.



## Testing premia when identification is weak: `premia_test`



If a factor's betas are small, Fama-MacBeth t-statistics are unreliable even when the rank test rejects. `premia_test` tests that the premia equal given values, \(H_0: \gamma_1 = \gamma\), with an Anderson-Rubin-type statistic (Anderson and Rubin 1949; the approach of Kleibergen 2009):



\[ \text{AR}(\gamma) = T\, \hat e(\gamma)' \hat\Omega(\gamma)^{-1} \hat e(\gamma) \sim \chi^2_{N-1}, \qquad \hat e(\gamma) = \bar R - \hat B \gamma, \]



where the returns are differenced against the last asset to remove the zero-beta rate, and \(\hat\Omega(\gamma)\) is the robust covariance of the pricing errors, which includes the error in \(\hat B\). Its distribution does not depend on how well the betas identify the premia, so it keeps its size for weak and useless factors. In simulations with \(N = 10\), \(T = 600\) and heteroskedastic errors, it rejected a true null 5% to 7% of the time at the 5% level, whether the betas were strong, ten times smaller, or zero.



For one factor, `premia_confidence_set` inverts the test over a grid:



```python
grid = np.linspace(-0.02, 0.03, 101)

print(apt.premia_test(assets, market[:, None], [0.006]).pvalue)

cs = apt.premia_confidence_set(assets, market[:, None], grid)

print(cs.min(), cs.max())  # the market premium's 95% set

print(len(apt.premia_confidence_set(assets, noise[:, None], grid)))  # the whole grid: not identified
```



The set is the whole grid when the factor is useless, which is the honest answer. It is empty when no premium prices the assets, which points to misspecification, because the test rejects a misspecified model at every \(\gamma\). With many assets the test can lose power, as any test with \(N - 1\) degrees of freedom does.



## On real data



For the Fama-French three-factor model on the 25 size and book-to-market portfolios, all three factors have betas (F above 1,600) and the rank test rejects reduced rank strongly, so the premia are identified. See the [example](../fama-french.md).
