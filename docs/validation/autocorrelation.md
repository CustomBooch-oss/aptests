# Autocorrelation and unbalanced panels

- **Lags.** `lags="auto"` equals R's `sandwich::lrvar(x, type = "Newey-West", prewhite = FALSE, adjust = FALSE)` and `lags="andrews"` equals `lrvar(x, type = "Andrews", adjust = FALSE)` (sandwich 3.1.3) to `1e-11`, with each column of `x` first divided by its root mean square so that units do not matter, in 15 cases each: five panels of 1 to 25 series, as they are, with autocorrelation 0.6 added, and one series at a time (`scripts/sandwich_reference.R`).
- **Unbalanced Fama-MacBeth.** With missing returns, the premia and the covariance of `fama_macbeth(unbalanced=True)` equal those of linearmodels' `FamaMacBeth` given the same betas to `1e-9`, with and without an intercept and with 0 and 3 Newey-West lags, and the same periods are left out. Each beta equals the regression on the asset's own periods. Without missing returns the results equal the ordinary ones.
- **Leave-out.** Every regression in `leave_out` equals `fama_macbeth` on the data without those assets.

## Simulation: t-tests of alphas with autocorrelated residuals

One traded factor (autocorrelation 0.3) prices the assets exactly, and the residuals are AR(1), independent across assets. 10,000 samples, rejection rates at 5% (`lag_choice_size`): the t-tests of `alphas`, averaged over the assets, and the joint test `grs(robust=True)`.

| AR(1) | T | N | alphas: `0` | `4` | `"auto"` | `"andrews"` | GRS: `0` | `4` | `"auto"` | `"andrews"` |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.0 | 120 | 10 | 5.3% | 6.4% | 6.8% | 6.1% | 10.1% | 27.1% | 31.5% | 23.6% |
| 0.5 | 120 | 10 | 26.4% | 11.3% | 11.7% | 7.3% | 86.3% | 59.6% | 63.7% | 48.9% |
| 0.5 | 600 | 10 | 25.8% | 9.6% | 7.5% | 5.5% | 81.6% | 26.7% | 22.4% | 11.7% |
| 0.5 | 600 | 25 | 25.9% | 9.7% | 7.7% | 5.6% | 98.6% | 61.0% | 65.9% | 35.8% |
| 0.8 | 600 | 10 | 51.3% | 22.2% | 10.8% | 6.7% | 99.7% | 77.2% | 46.4% | 27.1% |

With strong autocorrelation only `"andrews"` comes near 5% for a single alpha. The joint robust test over-rejects with every choice, as in the other chapters: it needs many more periods than assets.

## Simulation: fixed-b p-values

Five assets, one traded factor, T = 240, 10,000 samples, rejection rates at 5% of the alpha t-tests (average over the assets) and of `grs(robust=True)`, with the usual p-values and with `fixed_b=True` (`fixed_b_rates`):

| `lags` | 0 | 4 | 12 | 24 | 60 | 120 | `"auto"` | `"llsw"` (19) | GRS 4 | GRS 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| independent, usual | 5.1% | 5.6% | 6.5% | 8.1% | 13.1% | 21.0% | 5.7% | 7.4% | 8.2% | 26.1% |
| independent, fixed-b | 5.0% | 4.9% | 4.9% | 4.9% | 4.9% | 5.0% | 5.0% | 4.9% | 5.0% | 5.1% |
| AR(1) 0.5, usual | 26.0% | 10.1% | 8.4% | 9.4% | 14.0% | 21.9% | 9.2% | 8.8% | 22.3% | 32.1% |
| AR(1) 0.5, fixed-b | 25.7% | 9.2% | 6.4% | 5.8% | 5.5% | 5.5% | 7.9% | 5.9% | 16.1% | 8.2% |
| power (alphas 0.3%), usual | 58.7% | 38.0% | 33.6% | 34.5% | 40.6% | 49.8% | 35.7% | 33.8% | 83.2% | 85.0% |
| power (alphas 0.3%), fixed-b | 58.3% | 36.2% | 29.1% | 26.5% | 23.1% | 21.2% | 32.9% | 27.2% | 77.7% | 52.2% |

In the AR(1) design the factor has autocorrelation 0.3. Fixed-b corrects for many lags, not for too few. The fixed-b distribution is drawn once per number of restrictions and bandwidth, 10,000 draws (fewer above 50 restrictions, down to 1,000) from the eigenvalues of the Bartlett matrix: of the T x T matrix up to 1,000 periods; beyond that of a grid of 1,000 points, or with a bandwidth of at most 2% of T from the kernel's Fourier transform at all T periods (up to 5,000 periods, of the T x T matrix again with more than T / (lags + 1) restrictions, where the transform is not accurate). Without lags the p-values are exact (Hotelling's F test). Against 1,500 to 6,000 draws from every eigenvalue of the T x T matrix, the p-value at the 5% critical value was 0.047 to 0.057 for 25 to 100 restrictions, T = 1,500 and 3,000 and 3 to 150 lags (Monte Carlo standard error 0.001 to 0.002).

## Simulation: unbalanced Fama-MacBeth

Returns on one traded factor with betas between 0.2 and 1.8. Half of the assets start in the middle of the sample and 5% of the returns are missing at random. 10,000 samples (`unbalanced_premia`): how often the true premium is rejected at 5%, and the root mean squared error of the premium in percent a month, beside the regression on the assets with full histories alone (without their random gaps).

| T | N | size | bias | RMSE | full histories only: size | RMSE |
|---|---|---|---|---|---|---|
| 120 | 25 | 4.7% | -0.02% | 0.45% | 4.8% | 0.46% |
| 240 | 25 | 4.5% | -0.01% | 0.32% | 4.8% | 0.33% |
| 600 | 25 | 5.0% | 0.00% | 0.20% | 5.0% | 0.21% |
| 240 | 100 | 4.2% | -0.01% | 0.29% | 4.3% | 0.29% |
