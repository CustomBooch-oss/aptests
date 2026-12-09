
# Sharpe ratios



A Sharpe ratio estimated from a few hundred months is noisy, and comparing two of them by eye says little. `sharpe_ratio` gives each ratio a standard error and a confidence interval, and `sharpe_test` tests whether two ratios differ.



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



The standard error comes from the delta method applied to the sample mean and second moment, \(\widehat{SR} = \hat\mu / \sqrt{\hat m_2 - \hat\mu^2}\), with a Newey-West covariance of the two moments (Lo 2002). It does not assume normal returns. For i.i.d. normal returns it is close to the textbook value



\[ \text{se}(\widehat{SR}) \approx \sqrt{\frac{1 + \widehat{SR}^2/2}{T}}. \]



With autocorrelated returns, pass `lags` (for example, a few months for hedge-fund or smoothed returns). Positive autocorrelation makes the plain standard error too small.



In simulations with fat-tailed t(5) returns and \(T = 600\), the 95% interval covered the true ratio 92% to 98% of the time.



## Comparing two ratios: `sharpe_test`



`sharpe_test(returns1, returns2)` tests \(H_0: SR_1 = SR_2\) for two series observed over the same periods, as in Ledoit and Wolf (2008):



\[ z = \frac{\widehat{SR}_1 - \widehat{SR}_2}{\text{se}} \sim N(0, 1), \]



where the standard error uses the delta method on both means and second moments, so it accounts for the correlation between the two series. The older Jobson and Korkie (1981) test, as corrected by Memmel (2003), assumes normal i.i.d. returns and can reject far too often when returns are fat-tailed. Pass `lags` for autocorrelated returns.



Ledoit and Wolf pick the bandwidth automatically with a prewhitened kernel, and recommend a studentised bootstrap in small samples. Here the bandwidth is `lags`, and there is no bootstrap. With `lags=0`, the statistic equals that of R's PeerPerformance `sharpeTesting(x, y, control = list(hac = FALSE, ttype = 1))` up to its \(T - 1\) divisor.



!!! note "Many strategies"

    Testing many strategies against one benchmark and keeping the best inflates false discoveries. Adjust the p-values with [`adjust_pvalues`](multiple-testing.md).
