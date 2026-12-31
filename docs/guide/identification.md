# Useless factors and identification

A two-pass regression can report a significant risk premium for a factor unrelated to returns. Before reading [`fama_macbeth`](fama-macbeth.md) premia, check two things:

1. **Does every factor have betas?** `beta_test`
2. **Are the premia identified as a whole?** `rank_test`

??? note "Details: why this happens"
    Kan and Zhang (1999) study a factor whose betas are all zero (a **useless factor**) in a misspecified model, as factor models usually are. Its Fama-MacBeth t-statistic does not converge to a standard normal. The factor looks "significant" far more often than 5% of the time.

    Gospodinov, Kan and Robotti (2014, 2017) show the same for any model whose risk premia are not identified. That is, the matrix of betas, together with the intercept column, does not have full rank.

Three questions are easy to confuse, and each has its own test:

- **Is the factor identified?** Its betas are not all zero, and the betas with the intercept have full rank: `beta_test` and `rank_test`. An economically important factor can still be too weakly identified for conventional inference.
- **Is the factor priced?** Its risk premium \(\gamma_1\) in \(E[R] = \gamma_0 + B\gamma_1\) is not zero: `premia_test`, valid whether or not the factor is identified. The default [`method`](#more-power-and-small-samples-method) also tests that the model prices the assets exactly.
- **Does the factor improve the model's pricing?** Its SDF coefficient is not zero, given the other factors. Use the misspecification-robust t-tests of [`hj_distance`](hj-distance.md), or `hj_factor_selection`.

??? note "Details: priced, or improving the model?"
    A non-zero SDF coefficient means that dropping the factor would raise the pricing errors (the HJ distance). `hj_factor_selection` applies the t-tests one factor at a time.

    A factor can be priced without improving the model when the other factors already span its premium.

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

For each factor, `beta_test` tests that all test assets have zero beta on it. If the test does not reject, take it as a warning: the factor's risk premium is not identified, and its t-statistic means little.

By default it is the exact F test, valid under i.i.d. normal residuals, like GRS. Use `robust=True` if the residual variance moves with the factor. By default, the p-value then comes from a wild bootstrap; set `rng` to make it repeatable.

![Blocks of a return series drawn again in another order](../images/ideas/block-bootstrap.svg){ .idea }

With autocorrelated factors and residuals, pass `lags` with the bootstrap. It then resamples blocks of `lags + 1` periods.

??? note "Details: formula, bootstrap and simulations"
    The exact F test is

    \[ F_k = \frac{T - K - N}{N}\left(\frac{|\hat\Sigma_{-k}|}{|\hat\Sigma|} - 1\right) \sim F(N,\ T - K - N), \]

    where \(\hat\Sigma\) and \(\hat\Sigma_{-k}\) are the residual covariances with and without factor \(k\).

    `robust=True` gives a Wald test with heteroskedasticity-robust (and, with `lags`, Newey-West) standard errors. By default, the p-value uses 999 wild-bootstrap samples; `bootstrap` sets the number.

    The chi-square p-value (`bootstrap=0`) over-rejects with many assets. Rejections of a useless factor at the 5% level with \(N = 25\) (`many_assets_sizes`):

    | \(T\) | Chi-square | Bootstrap |
    | :--- | :--- | :--- |
    | 120 | 71% | 5.6% |
    | 720 | about 12% | 4.5% |

    The exact F test stayed close to 5% in the same simulations.

    The bootstrap `rank_test` also over-rejects when the assets are nearly as many as the periods: 12% with \(N = 100\), \(T = 120\), against 6% at \(T = 240\) (`rank_test_wide_sizes`).

    With first-order autocorrelation 0.5 in factors and residuals (N = 10, T = 240), rejections of a useless factor were:

    | p-value | Rejections |
    | :--- | :--- |
    | Bootstrap without lags | 32% |
    | Bootstrap, 3 to 11 lags | 6% to 8% |
    | Chi-square | 35% to 50% |
    | Bootstrap, `lags="auto"` | 7.2% (power 82%) |

    `lags="auto"` chooses the block length from the residuals (Politis and White 2004). Longer blocks cost power, so a few lags are enough when the autocorrelation is moderate (table on the [validation page](../validation/identification.md#simulation-the-bootstrap-of-beta_test-with-autocorrelated-data)).

### Equal betas: `null="equal"`

A factor on which every asset has the same beta also fails. With an intercept, its betas are collinear with the constant, so it cannot explain why mean returns differ (Burnside 2016).

`beta_test(test_assets, factors, null="equal")` tests \(\beta_{1k} = \dots = \beta_{Nk}\) for each factor. `robust=True`, `lags` and `bootstrap` work as for zero betas.

??? note "Details: how equal betas are tested"
    The function runs the zero-beta tests on the \(N - 1\) differences \(R_1 - R_i\). Their betas are all zero exactly when the betas are equal.

    The F version is exact, \(F(N - 1, T - K - N + 1)\), and does not depend on which asset is subtracted.

    The market factor is the usual suspect on size and value portfolios, whose market betas are all close to one. On French's 25 portfolios the test still rejects equal betas decisively (p < 1e-40 in the three-factor model).

## Are the premia identified? `rank_test`

Factors with betas can still have unidentified premia. \([\mathbf 1_N, B]\) must have full column rank \(K + 1\). Equal betas break this, as do betas of two factors that are linear combinations of each other.

`rank_test` tests the null of **reduced** rank, so **rejecting is good news**: evidence that the premia are identified.

- `intercept=True` (the default) tests \([\mathbf 1_N, B]\), for models with a zero-beta rate, as in `fama_macbeth`'s default.
- `intercept=False` tests \(B\) alone, for models without an intercept.

!!! warning "Size with many assets"
    The \(\chi^2\) p-value (`bootstrap=0`) over-rejects with many assets. The default is a wild bootstrap.

??? note "Details: the statistic and its size"
    The statistic is that of Kleibergen and Paap (2006), with robust standard errors. With one factor and `intercept=False`, it equals that of `beta_test(robust=True)`.

    `rank_test` always uses robust standard errors. The homoskedastic version (Cragg and Donald 1997) can reject a true null more than half the time when the residual variance moves with the factors.

    Rejections at the 5% level with \(N = 25\), in simulations:

    | \(T\) | \(\chi^2\) (`bootstrap=0`) | Default, 999 wild-bootstrap samples |
    | :--- | :--- | :--- |
    | 120 | 68% | 5.6% |
    | 720 | about 12% | 4.4% |

    The bootstrap keeps heteroskedasticity and the correlation across assets. With `lags` it also keeps autocorrelation, by using blocks.

    A large statistic, as for the Fama-French model on the 25 portfolios (KP = 275 on 22 degrees of freedom), is not in doubt.

## Testing premia when identification is weak: `premia_test`

Small betas make Fama-MacBeth t-statistics unreliable, even when the rank test rejects. `premia_test` tests whether the risk premia \(\gamma_1\) equal the values \(\gamma\) you supply. It keeps its false rejection rate near the chosen level even for weak or useless factors.

??? note "Details: the statistic and its size"
    The statistic is of the Anderson-Rubin type (Anderson and Rubin 1949; the approach of Kleibergen 2009):

    \[ \text{AR}(\gamma) = T\, \hat e(\gamma)' \hat\Omega(\gamma)^{-1} \hat e(\gamma), \qquad \hat e(\gamma) = \bar R - \hat B \gamma. \]

    Returns are differenced against the last asset to remove the zero-beta rate. \(\hat\Omega(\gamma)\) is the robust covariance of the pricing errors, which includes the error in \(\hat B\).

    The limit is \(\chi^2_{N-1}\) (`fixed_b=False`); by default the p-value is from the fixed-b distribution. The distribution does not depend on how well the betas identify the premia.

    In simulations with \(N = 10\), \(T = 600\) and heteroskedastic errors, it rejected a true null 5% to 7% of the time at the 5% level. This held whether the betas were strong, ten times smaller, or zero.

For one factor, `premia_interval` inverts the test and returns the whole confidence set, with no grid. `print` says which shape it has:

- one interval, or two separate pieces;
- unbounded: the betas are too weak to identify the premium;
- empty: no premium makes the model price the assets.

```python
print(apt.premia_interval(assets, market))
print(apt.premia_interval(assets, noise))  # the useless factor: not identified
```

`premia_confidence_set` inverts the test over your own grid, for example to check particular values. The interval's ends, by contrast, are found by root-finding over the real line.

```python
grid = np.linspace(-0.02, 0.03, 101)
print(apt.premia_test(assets, market[:, None], [0.006]).pvalue)
cs = apt.premia_confidence_set(assets, market[:, None], grid)
if len(cs):  # empty if no premium prices the assets
    print(cs.min(), cs.max())  # the lowest and highest premium in the 95% set
print(len(apt.premia_confidence_set(assets, noise[:, None], grid)))  # the whole grid: not identified
```

A useless factor gives the whole grid, which is the honest answer. An empty set points to misspecification, because the test rejects a misspecified model at every \(\gamma\).

!!! warning "A short set is not always a precise one"
    The default method tests the premium and exact pricing together, so pricing errors shrink the set before they empty it. If `grs` or `csrt` rejects the model, read the misspecification-robust interval of `fama_macbeth` instead, provided the betas are strong.

With many assets the test can lose power, as any test with \(N - 1\) degrees of freedom does.

??? note "Details: a short set that misses the truth"
    One simulated sample had 600 months, 25 assets and a true premium of 0.6%.

    | Set | Range |
    | :--- | :--- |
    | Model right | -0.04% to 1.58% |
    | Pricing errors of 0.1% a month | 0.67% to 0.94% |
    | Misspecification-robust interval of `fama_macbeth` | 0.35% to 1.10% |

    The second set is short and does not contain the true premium.

### More power, and small samples: `method`

Kleibergen (2009) splits the factor Anderson-Rubin (FAR) statistic into two parts. One tests the premia; the other tests whether the model prices the assets at all. `method` chooses among these tests.

All but `"ar"` assume errors independent over time with constant covariance, so they take no `lags`. The exact distributions in the table are for `factor_means="fixed"` and i.i.d. normal errors. With the default, `"estimated"`, they are approximations.

| `method` | Tests | Distribution | Use when |
|---|---|---|---|
| `"ar"` (default) | premia, and the model at them | fixed-b, or \(\chi^2_{N-1}\) with `fixed_b=False`; robust to heteroskedasticity and (with `lags`) autocorrelation | errors are not i.i.d. |
| `"grs_far"` | the same, i.i.d. errors | exact \(F_{N-1,\,T-K-N+1}\) (Kleibergen and Zhan 2020) | T is not much larger than N |
| `"gls_lm"` | the premia only | \(\chi^2_K\) | the factor may be strong and N is large: more power than FAR |
| `"fm_lm"` | the premia only, Fama-MacBeth weights | exact \(F_{K,\,T-2K}\), whatever N | many assets and short samples |
| `"jgls"`, `"jfm"` | the model at the given premia | exact \(F_{N-K-1,\,T-N+1}\) (JGLS), \(\chi^2_{N-K-1}\) (JFM) | a pre-test before GLS-LM or FM-LM |
| `"clr"` | the premia, one factor | conditional on the strength of the betas | a powerful choice that stays valid for weak factors, when errors are i.i.d. |

With an intercept, prefer GLS-LM, JGLS or CLR.

- On its own, an LM statistic can accept premia where the model fits worst. Pair it with the J statistic as a pre-test, or use CLR (Kleibergen 2009).
- `"ar"` with `fixed_b=False` over-rejects when N is large relative to T.
- With autocorrelated residuals, use `"ar"` with `lags`. Without them it rejects a true premium far too often; in short samples it still does so somewhat with them (table below).
- When N is close to T, prefer `"grs_far"`, `"jgls"` or `"fm_lm"`, whose default `factor_means="estimated"` suits traded factors.

??? note "Details: power, size and the choice of asset"
    The exact distributions for normal errors are from Kleibergen, Kong and Zhan (2023).

    The LM statistics have K degrees of freedom instead of N - 1. With many assets they therefore reject wrong premia far more often than FAR. In simulations with 25 assets and T = 240 (`ar_size_and_lm_power`):

    | Premium tested | GLS-LM and CLR rejected | FAR rejected |
    | :--- | :--- | :--- |
    | 0.5% a month too high | 75% | 24% |
    | True | 8% | 5% |

    An LM statistic is also zero where the FAR statistic is at a maximum. CLR behaves like GLS-LM when the betas are large and like FAR when they are small.

    With `intercept=True`, FM-LM and JFM, like Fama-MacBeth with OLS weights, change with which asset is subtracted. The change is sometimes a factor of three or more. The other methods do not change.

    Using its robust covariance and `fixed_b=False`, the `"ar"` test rejected a true premium at these rates at the 5% level (`ar_size_and_lm_power`):

    | Assets | T = 500 | T = 2000 |
    | :--- | :--- | :--- |
    | 31 | 9.6% | 6.1% |
    | 5 | 5.3% | 5.2% |

    With the default the rate was 5.7% with 25 assets and T = 120.

    With autocorrelated residuals, `"ar"` rejected the true premia at these rates at the 5% level (T = 240, 10 assets, three factors, 1,000 samples):

    | Autocorrelation | no `lags` (default) | `lags=5` | `lags="auto"` | `lags="llsw"` |
    | :--- | :--- | :--- | :--- | :--- |
    | 0 | 5.6% | 5.2% | 5.3% | 6.0% |
    | 0.1 | 11.5% | 6.1% | 6.5% | 6.7% |
    | 0.3 | 30.1% | 8.5% | 11.2% | 7.8% |
    | 0.5 | 65.1% | 16.4% | 17.7% | 10.7% |

!!! warning "Fixed factors"
    With `factor_means="fixed"`, methods other than `"ar"` test the premia given the factors' sample path. When the factors are random, as return factors are, `"fixed"` leaves out sampling error in their means, so tests that look along the betas over-reject. The default, `"estimated"`, adds the missing sampling error; `"jfm"` and `"clr"` have no such correction.

??? note "Details: fixed and estimated factor means"
    Kleibergen, Kong and Zhan (2023) assume fixed factors, which leaves out the sampling error of the factor means.

    Simulations with a traded factor tested at its true mean used 25 assets, T = 600, betas 0.8 to 1.3, residual s.d. 2% and factor s.d. 4.5%. Rejections at the 5% level with `"fixed"`:

    | Method | Rejections |
    | :--- | :--- |
    | GLS-LM and CLR | 25% |
    | FM-LM | 19% |
    | GRS-FAR | 9.0% |
    | JFM | 8.9% |
    | JGLS | 4.9% |
    | `"ar"` | 4.8% |

    With the factor's sample mean held at its true value, all were between 4.4% and 7.5%. The figures of FM-LM and JFM depend on the betas and on which asset comes last.

    The distortion grows with the betas' signal relative to the residual noise. It does not shrink as T grows (GLS-LM: 23% at T = 4000, against 5.4% with the mean held fixed), whether or not the factor is traded.

    It is worse still with `intercept=False`, where the statistics look along the betas themselves. It is small for weak factors such as consumption growth, the case these methods were designed for.

    **The correction.** `factor_means="estimated"` adds the sampling error of the factor means to the covariance of the pricing errors. With \(c = 1/(1 + \gamma' Q^{-1}\gamma)\) and \(Q\) the factor covariance, \(\Omega = c\Sigma + c^2 \tilde B Q \tilde B'\) replaces \(c\Sigma\) in GRS-FAR, GLS-LM, JGLS and FM-LM. Here \(\tilde B = \hat B + c\,\hat e(\gamma)\gamma' Q^{-1}\), with \(\hat e(\gamma) = \bar R - \hat B\gamma\), is the estimate of the betas when the premia are \(\gamma\): the slopes of the returns on \(f_t - \bar f + \gamma\) without an intercept. They keep their F and chi-square distributions as approximations.

    `"fixed"` tests the premia given the factors drawn. `"estimated"`, the default since 2.0 for every method that has it, tests the unconditional \(E[R] = \gamma_0 + B\gamma_1\). A traded factor's premium (its mean) needs this.

    **Size of the corrected tests.** They rejected a true premium 4.3% to 5.6% of the time in the traded-factor design above and in further simulations (see the validation page). Those used 10,000 samples each, T from 120 to 600, 10 or 25 assets and one to three factors, traded or not.

    It can be more in other designs. With 120 months, 25 assets and three traded factors like the market, size and value, GLS-LM rejected 6.4%. With fat tails and volatility that moves in common it rejected 7.2%. The other three stayed between 3.8% and 5.8%.

    When the factor means are in fact fixed, the corrected tests are conservative.

    JFM and CLR have no correction. They refuse `"estimated"` and use `"fixed"`, with a warning unless you pass it yourself. `"ar"` accounts for the factor means already and does not change.

```python
for method in ["grs_far", "gls_lm", "jgls", "clr"]:
    means = "fixed" if method == "clr" else "estimated"  # "clr" has no other version, and warns
    print(method, apt.premia_test(assets, market[:, None], [0.006], method=method, factor_means=means).pvalue)
print(apt.premia_confidence_set(assets, market[:, None], grid, method="gls_lm").max())
```

## On real data

Take the Fama-French three-factor model on the 25 size and book-to-market portfolios. All three factors have betas (F above 1,600) and the rank test rejects reduced rank strongly, so the premia are identified. See the [example](../fama-french.md).
