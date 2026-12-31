# Sharpe ratios

![The efficient frontier and the portfolio with the highest Sharpe ratio](../images/ideas/efficient-frontier.svg){ .idea }

How precise is a Sharpe ratio, and do two differ? `sharpe_ratio` gives a standard error and confidence interval, and `sharpe_test` tests the difference. Ratios from a few hundred months are noisy.

```python
import numpy as np
import aptests as apt

rng = np.random.default_rng(3)
T = 600
market = 0.006 + 0.045 * rng.standard_t(5, T) / np.sqrt(5 / 3)  # fat-tailed monthly excess returns
strategy = 0.004 + 0.5 * market + 0.02 * rng.standard_normal(T)

res = apt.sharpe_ratio(np.column_stack([market, strategy]))
print(res.summary())
print(apt.sharpe_test(strategy, market))  # do the two Sharpe ratios differ?
```

Pass excess returns. The ratios are per period: for monthly returns without autocorrelation, multiply by \(\sqrt{12}\) to annualise.

## Confidence intervals: `sharpe_ratio`

The standard error uses the delta method with a Newey-West covariance for the sample mean and second moment (Lo 2002). It does not assume normal returns. In simulations with fat-tailed t(5) returns and \(T = 600\), the 95% interval covered the true ratio 92% to 98% of the time.

With autocorrelated returns, such as hedge-fund or smoothed returns, pass `lags` (a few months, for example). Positive autocorrelation makes the plain standard error too small.

??? note "Details: standard error"
    The delta method applies to the sample mean and second moment, \(\widehat{SR} = \hat\mu / \sqrt{\hat m_2 - \hat\mu^2}\). For i.i.d. normal returns the result is close to the textbook value

    \[ \text{se}(\widehat{SR}) \approx \sqrt{\frac{1 + \widehat{SR}^2/2}{T}}. \]

## The best of many: `deflated_sharpe`

The best of 100 strategies without skill still shows a positive Sharpe ratio. `deflated_sharpe` (Bailey and López de Prado 2014) computes the expected best ratio. It allows for skewness and fat tails when estimating the probability that the strategy's true ratio exceeds that benchmark.

```python
print(apt.deflated_sharpe(strategy, 100))
```

- `n_trials` counts every variant tried, not only those reported. The formula treats trials as independent, so many variants of one idea count as fewer.
- Give `sharpe_variance`, the variance of the per-period Sharpe ratios across trials, if you have it. The default is too small when true ratios differ.
- Returns are taken as independent over time. With every trial's return series, prefer [`romano_wolf`](multiple-testing.md#many-signals-against-a-benchmark-romano_wolf), with `lags="auto"` if they are autocorrelated.

`minimum_periods` gives the sample length needed for a 95% probability that the true Sharpe ratio exceeds the benchmark, if the observed ratio stays the same.

??? note "Details: defaults and sample length"
    The default 1/T is the variance when no trial has any skill.

    Without `sharpe_variance`, `minimum_periods` allows for the luck that shrinks as the sample grows.

    `romano_wolf` needs neither the trial count nor these approximations.

## Comparing two ratios: `sharpe_test`

`sharpe_test(returns1, returns2)` tests \(H_0: SR_1 = SR_2\) for two series over the same periods (Ledoit and Wolf 2008). Pass `lags` for autocorrelated returns.

\[ z = \frac{\widehat{SR}_1 - \widehat{SR}_2}{\text{se}} \sim N(0, 1) \]

The older Jobson and Korkie (1981) test, as corrected by Memmel (2003), assumes normal i.i.d. returns and can reject far too often when returns are fat-tailed.

??? note "Details: the statistic and other tests"
    The standard error uses the delta method on both means and second moments, so it accounts for the correlation between the series.

    Ledoit and Wolf pick the bandwidth automatically with a prewhitened kernel, and recommend a studentised bootstrap in small samples. Here the bandwidth is `lags`, and there is no bootstrap.

    With `lags=0`, the statistic equals that of R's PeerPerformance `sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1))` up to its \(T - 1\) divisor.

!!! note "Many strategies"
    Testing many strategies against one benchmark and keeping the best inflates false discoveries. Adjust the p-values with [`adjust_pvalues`](multiple-testing.md), or see `deflated_sharpe` above.
