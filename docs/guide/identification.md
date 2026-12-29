# Useless factors and identification

A two-pass regression can report a significant risk premium for a factor that has nothing to do with returns. Kan and Zhang (1999) show that when a factor's betas are all zero (a **useless factor**) and the model is misspecified, as factor models usually are, its Fama-MacBeth t-statistic does not converge to a standard normal and the factor looks "significant" far more often than 5% of the time. Gospodinov, Kan and Robotti (2014, 2017) show the same for any model whose risk premia are not identified: when the matrix of betas, together with the intercept column, does not have full rank.

So before reading [`fama_macbeth`](fama-macbeth.md) premia, check two things:

1. **Does every factor have betas?** `beta_test`
2. **Are the premia identified as a whole?** `rank_test`

Three different questions are easy to conflate, and each has its own test:

- **Is the factor identified?** Its betas are not all zero, and the betas with the intercept have full rank: `beta_test` and `rank_test`. A factor can be economically important and still too weakly identified for conventional inference.
- **Is the factor priced?** Its risk premium \(\gamma_1\) in \(E[R] = \gamma_0 + B\gamma_1\) is not zero: `premia_test`, valid whether or not the factor is identified. Its default method tests at the same time that the model prices the assets exactly (see [`method`](#more-power-and-small-samples-method)).
- **Does the factor improve the model's pricing?** Its coefficient in the SDF is not zero, so dropping it would raise the pricing errors (the HJ distance), given the other factors: the misspecification-robust t-tests of [`hj_distance`](hj-distance.md), and `hj_factor_selection`, which applies them one factor at a time. A factor can be priced without improving the model when the other factors already span its premium.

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
    print(name, res.pvalue)  # market: tiny; noise: large, so betas of zero are not rejected

print(apt.rank_test(assets, factors, rng=0).pvalue)  # large: no sign that the premia are identified
```

## Does every factor have betas? `beta_test`

For each factor, `beta_test` tests that all test assets have zero beta on it. By default it is the exact F test

\[ F_k = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_{-k}|}{|\hat\Sigma|} - 1\right) \sim F(N,\ T - K - N), \]

where \(\hat\Sigma\) and \(\hat\Sigma_{-k}\) are the residual covariances with and without factor \(k\). It is exact under i.i.d. normal residuals, like GRS.

With `robust=True` it is a Wald test with heteroskedasticity-robust (and, with `lags`, Newey-West) standard errors. Use it if the residual variance moves with the factor being tested. Its p-value is from 999 wild-bootstrap samples (`bootstrap`; `rng` makes it repeatable), because the chi-square one, `bootstrap=0`, over-rejects when there are many assets: in simulations with \(N = 25\) and \(T = 720\), it rejected a useless factor about 12% of the time at the 5% level, and at \(T = 120\) 71% of the time (`many_assets_sizes`). The exact F test stayed close to 5% in the same simulations. The bootstrap rejected 4.5% and 5.6% of the time.

![Blocks of a return series drawn again in another order](../images/ideas/block-bootstrap.svg){ .idea }

With autocorrelated factors and residuals, pass `lags` with the bootstrap: it then resamples blocks of `lags + 1` periods. With first-order autocorrelation 0.5 in both (N = 10, T = 240), the bootstrap without lags rejected a useless factor 32% of the time; with 3 to 11 lags it rejected 6% to 8% of the time, against 35% to 50% for the chi-square p-values. `lags="auto"` chooses the block length from the residuals (Politis and White 2004): 7.2% in the same design, with power 82%. Longer blocks cost power, so a few lags are enough when the autocorrelation is moderate (table on the [validation page](../validation/identification.md#simulation-the-bootstrap-of-beta_test-with-autocorrelated-data)).

A factor that fails to reject is a warning: its risk premium is not identified, and its t-statistic means little.

### Equal betas: `null="equal"`

A factor on which every asset has the same beta fails in a second way: with an intercept in the cross-sectional regression, its beta column is collinear with the constant, so it cannot explain why mean returns differ (Burnside 2016). `beta_test(test_assets, factors, null="equal")` tests \(\beta_{1k} = \dots = \beta_{Nk}\) for each factor: it runs the tests above on the \(N - 1\) differences \(R_1 - R_i\), whose betas are all zero exactly when the betas are equal. The F version is exact, \(F(N - 1, T - K - N + 1)\), and does not depend on which asset is subtracted; `robust=True`, `lags` and `bootstrap` work as above. The market factor is the usual suspect on size and value portfolios, whose market betas are all close to one; on French's 25 portfolios the test still rejects equal betas decisively (p < 1e-40 in the three-factor model).

## Are the premia identified? `rank_test`

Even when every factor has betas, the premia can still be unidentified. A factor whose betas are the same for every asset is collinear with the intercept, and two factors can have betas that are linear combinations of each other. What matters is that \([\mathbf 1_N, B]\) has full column rank \(K + 1\).

`rank_test` tests the null that it does **not** (reduced rank), using the Kleibergen and Paap (2006) statistic with robust standard errors. **Rejecting is good news**: it is evidence that the premia are identified.

- `intercept=True` (the default) tests \([\mathbf 1_N, B]\), for models with a zero-beta rate, as in `fama_macbeth`'s default.
- `intercept=False` tests \(B\) alone, for models without an intercept.

With one factor and `intercept=False`, the statistic of the rank test is that of `beta_test(robust=True)`.

!!! warning "Size with many assets"
    The rank test needs robust standard errors, which `rank_test` always uses: its homoskedastic version (Cragg and Donald 1997) can reject a true null more than half the time when the residual variance moves with the factors. The robust version over-rejects with many assets when its p-value comes from the \(\chi^2\) distribution (`bootstrap=0`): about 12% at the 5% level with \(N = 25\) and \(T = 720\) in simulations, and 68% at \(T = 120\). The default, 999 wild-bootstrap samples, rejected 4.4% and 5.6% of the time in the same simulations. The bootstrap keeps heteroskedasticity and the correlation across assets, and with `lags` it also keeps autocorrelation, by using blocks. A large statistic, as for the Fama-French model on the 25 portfolios (KP = 275 on 22 degrees of freedom), is not in doubt.

## Testing premia when identification is weak: `premia_test`

If a factor's betas are small, Fama-MacBeth t-statistics are unreliable even when the rank test rejects. `premia_test` tests that the premia equal given values, \(H_0: \gamma_1 = \gamma\), with an Anderson-Rubin-type statistic (Anderson and Rubin 1949; the approach of Kleibergen 2009):

\[ \text{AR}(\gamma) = T\, \hat e(\gamma)' \hat\Omega(\gamma)^{-1} \hat e(\gamma), \qquad \hat e(\gamma) = \bar R - \hat B \gamma, \]

where the returns are differenced against the last asset to remove the zero-beta rate, and \(\hat\Omega(\gamma)\) is the robust covariance of the pricing errors, which includes the error in \(\hat B\). The limit is \(\chi^2_{N-1}\) (`fixed_b=False`); by default the p-value is from the fixed-b distribution. Its distribution does not depend on how well the betas identify the premia, so it keeps its size for weak and useless factors. In simulations with \(N = 10\), \(T = 600\) and heteroskedastic errors, it rejected a true null 5% to 7% of the time at the 5% level, whether the betas were strong, ten times smaller, or zero.

For one factor, `premia_interval` inverts the test and gives the whole confidence set. It needs no grid: the ends are found by root-finding over the real line. The set can be one interval, two separate pieces, unbounded (the betas are too weak to identify the premium) or empty (no premium makes the model price the assets), and `print` says which:

```python
print(apt.premia_interval(assets, market))
print(apt.premia_interval(assets, noise))  # the useless factor: not identified
```

`premia_confidence_set` inverts it over a grid of your own, for example to check particular values:

```python
grid = np.linspace(-0.02, 0.03, 101)
print(apt.premia_test(assets, market[:, None], [0.006]).pvalue)
cs = apt.premia_confidence_set(assets, market[:, None], grid)
if len(cs):  # empty if no premium prices the assets
    print(cs.min(), cs.max())  # the lowest and highest premium in the 95% set
print(len(apt.premia_confidence_set(assets, noise[:, None], grid)))  # the whole grid: not identified
```

The set is the whole grid when the factor is useless, which is the honest answer. It is empty when no premium prices the assets, which points to misspecification, because the test rejects a misspecified model at every \(\gamma\).

**A short set is not always a precise one.** The default method tests the premium and exact pricing together, so pricing errors shrink the set before they empty it. In a simulated sample of 600 months with 25 assets and a true premium of 0.6%, the set was -0.04% to 1.58% when the model was right. With pricing errors of 0.1% a month it was 0.67% to 0.94%: short, and without the true premium. The misspecification-robust interval of `fama_macbeth` was 0.35% to 1.10%. If `grs` or `csrt` rejects the model, read that interval instead, provided the betas are strong. With many assets the test can lose power, as any test with \(N - 1\) degrees of freedom does.

### More power, and small samples: `method`

Kleibergen (2009) splits the factor Anderson-Rubin (FAR) statistic into a part that tests the premia and a part that tests whether the model prices the assets at all. Kleibergen, Kong and Zhan (2023) give their exact distributions when the errors are normal. `method` chooses among them. All but `"ar"` assume errors independent over time with constant covariance, so they take no `lags`:

The exact distributions in the table are for `factor_means="fixed"` and i.i.d. normal errors; with the default, `"estimated"`, they are approximations.

| `method` | Tests | Distribution | Use when |
|---|---|---|---|
| `"ar"` (default) | premia, and the model at them | fixed-b, or \(\chi^2_{N-1}\) with `fixed_b=False`; robust to heteroskedasticity and (with `lags`) autocorrelation | errors are not i.i.d. |
| `"grs_far"` | the same, i.i.d. errors | exact \(F_{N-1,\,T-K-N+1}\) (Kleibergen and Zhan 2020) | T is not much larger than N |
| `"gls_lm"` | the premia only | \(\chi^2_K\) | the factor may be strong and N is large: more power than FAR |
| `"fm_lm"` | the premia only, Fama-MacBeth weights | exact \(F_{K,\,T-2K}\), whatever N | many assets and short samples |
| `"jgls"`, `"jfm"` | the model at the given premia | exact \(F_{N-K-1,\,T-N+1}\) (JGLS), \(\chi^2_{N-K-1}\) (JFM) | a pre-test before GLS-LM or FM-LM |
| `"clr"` | the premia, one factor | conditional on the strength of the betas | a powerful choice that stays valid for weak factors, when errors are i.i.d. |

The LM statistics have K degrees of freedom instead of N - 1, so with many assets they reject wrong premia far more often than FAR: in simulations with 25 assets and T = 240 (`ar_size_and_lm_power`), GLS-LM and CLR rejected a premium 0.5% a month too high 75% of the time and the true one 8%, FAR 24% and 5%. But an LM statistic is also zero where the FAR statistic is at a maximum, so on its own it can accept premia where the model fits worst. Kleibergen (2009) therefore pairs it with the J statistic as a pre-test, or uses CLR, which behaves like GLS-LM when the betas are large and like FAR when they are small. FM-LM and JFM, like Fama-MacBeth with OLS weights, change with which asset is subtracted when `intercept=True`, sometimes by a factor of three or more; the others do not. With an intercept, prefer GLS-LM, JGLS or CLR.

!!! warning "Fixed factors"
    With `factor_means="fixed"` the methods other than `"ar"` treat the factors as fixed, as Kleibergen, Kong and Zhan (2023) assume, so they test the premia given the factors' sample path. When the factors are random, as returns are, the sampling error of the factor means is left out, and tests that look along the betas over-reject. In simulations with a traded factor (25 assets, T = 600, betas 0.8 to 1.3, residual s.d. 2%, factor s.d. 4.5%) tested at its true mean, GLS-LM and CLR rejected 25% of the time at the 5% level, FM-LM 19%, GRS-FAR 9.0%, JFM 8.9%, JGLS 4.9% and `"ar"` 4.8%. With the factor's sample mean held at its true value, all were between 4.4% and 7.5%. The figures of FM-LM and JFM depend on the betas and on which asset comes last. The distortion grows with the betas' signal relative to the residual noise and does not shrink as T grows (GLS-LM: 23% at T = 4000, against 5.4% with the mean held fixed), whether or not the factor is traded, and it is worse still with `intercept=False`, where the statistics look along the betas themselves. It is small for weak factors such as consumption growth, the case these methods were designed for.

    `factor_means="estimated"` adds the sampling error of the factor means to the covariance of the pricing errors: with \(c = 1/(1 + \gamma' Q^{-1}\gamma)\) and \(Q\) the factor covariance, \(\Omega = c\Sigma + c^2 \tilde B Q \tilde B'\) replaces \(c\Sigma\) in GRS-FAR, GLS-LM, JGLS and FM-LM, which keep their F and chi-square distributions as approximations. `"fixed"` tests the premia given the factors drawn; `"estimated"`, the default since 2.0 for every method that has it, tests the unconditional \(E[R] = \gamma_0 + B\gamma_1\), which a traded factor's premium (its mean) needs. In the design above, and in 10,000 samples each with T from 120 to 600, 10 or 25 assets, one to three factors, traded or not, the corrected tests rejected a true premium 4.3% to 5.6% of the time (see the validation page). It can be more in other designs: with 120 months, 25 assets and three traded factors like the market, size and value, GLS-LM rejected 6.4%, and 7.2% with fat tails and volatility that moves in common; the other three stayed between 3.8% and 5.8%. When the factor means are in fact fixed, the corrected tests are conservative. JFM and CLR have no correction: they refuse `"estimated"` and use `"fixed"`, with a warning unless you pass it yourself; `"ar"` accounts for the factor means already and does not change.

`"ar"` with `fixed_b=False` has the opposite weakness: its robust covariance over-rejects when N is large relative to T. With 31 assets it rejected a true premium 9.6% of the time at the 5% level at T = 500 and 6.1% at T = 2000; with 5 assets, 5.3% and 5.2% (`ar_size_and_lm_power`). With the default the rate was 5.7% with 25 assets and T = 120. When N is close to T, prefer `"grs_far"`, `"jgls"` or `"fm_lm"`, whose default `factor_means="estimated"` suits traded factors.

```python
for method in ["grs_far", "gls_lm", "jgls", "clr"]:
    means = "fixed" if method == "clr" else "estimated"  # "clr" has no other version, and warns
    print(method, apt.premia_test(assets, market[:, None], [0.006], method=method, factor_means=means).pvalue)
print(apt.premia_confidence_set(assets, market[:, None], grid, method="gls_lm").max())
```

## On real data

For the Fama-French three-factor model on the 25 size and book-to-market portfolios, all three factors have betas (F above 1,600) and the rank test rejects reduced rank strongly, so the premia are identified. See the [example](../fama-french.md).
