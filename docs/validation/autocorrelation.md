# Autocorrelation and unbalanced panels

### Lags

With `lags="auto"` or `lags="andrews"`, the long-run variance estimates match R's sandwich package in the checks below.

??? note "Details: the comparison with sandwich 3.1.3"
    | aptests | R |
    |---|---|
    | `lags="auto"` | `sandwich::lrvar(x, type = "Newey-West", prewhite = FALSE, adjust = FALSE)` |
    | `lags="andrews"` | `lrvar(x, type = "Andrews", adjust = FALSE)` |

    Agreement is to `1e-11`. Each column of `x` is first divided by its root mean square, so that units do not matter.

    Each option has 15 cases: five panels of 1 to 25 series, as they are, with autocorrelation 0.6 added, and one series at a time (`scripts/sandwich_reference.R`).

### Unbalanced Fama-MacBeth

With missing returns and the same betas, `fama_macbeth(unbalanced=True)` matches linearmodels' `FamaMacBeth` on the premia, their covariance, and which periods are left out.

??? note "Details: what was compared"
    - The premia and their covariance agree to `1e-9`, with and without an intercept, and with 0 and 3 Newey-West lags.
    - The same periods are left out.
    - Each beta matches the slope from regressing that asset's returns on the factors using only periods with returns for that asset.
    - Without missing returns, the results equal the ordinary ones.

### Leave-out

Every regression in `leave_out` equals `fama_macbeth` on the data without those assets, and linearmodels' `LinearFactorModel` on the same data.

??? note "Details: the linearmodels comparison"
    The premia, standard errors and R-squared of 126 regressions agree to `1e-11`, with 8 to 25 assets, one to three factors, and with and without an intercept. The standard errors are the misspecification-robust ones, up to linearmodels' `T / (T - K - 1)` factor.

## Simulation: t-tests of alphas with autocorrelated residuals

With strong autocorrelation, only `"andrews"` comes near 5% for a single alpha.

The joint robust test over-rejects with every lag choice, as in the other chapters. It needs many more periods than assets.

??? note "Details: design and rejection rates"
    One traded factor (autocorrelation 0.3) prices the assets exactly. The residuals are AR(1), independent across assets.

    There are 10,000 samples, with rejection rates at 5% (`lag_choice_size`). The rates are for the t-tests of `alphas`, averaged over the assets, and for the joint test `grs(robust=True)`.

    | AR(1) | T | N | alphas: `0` | `4` | `"auto"` | `"andrews"` | GRS: `0` | `4` | `"auto"` | `"andrews"` |
    |---|---|---|---|---|---|---|---|---|---|---|
    | 0.0 | 120 | 10 | 5.3% | 6.4% | 6.8% | 6.1% | 10.1% | 27.1% | 31.5% | 23.6% |
    | 0.5 | 120 | 10 | 26.4% | 11.3% | 11.7% | 7.3% | 86.3% | 59.6% | 63.7% | 48.9% |
    | 0.5 | 600 | 10 | 25.8% | 9.6% | 7.5% | 5.5% | 81.6% | 26.7% | 22.4% | 11.7% |
    | 0.5 | 600 | 25 | 25.9% | 9.7% | 7.7% | 5.6% | 98.6% | 61.0% | 65.9% | 35.8% |
    | 0.8 | 600 | 10 | 51.3% | 22.2% | 10.8% | 6.7% | 99.7% | 77.2% | 46.4% | 27.1% |

## Simulation: fixed-b p-values

`fixed_b=True` corrects for many lags, not for too few.

??? note "Details: design and rejection rates"
    The design has five assets, one traded factor, T = 240 and 10,000 samples. Rates are rejections at 5% of the alpha t-tests (average over the assets) and of `grs(robust=True)` (`fixed_b_rates`).

    | `lags` | 0 | 4 | 12 | 24 | 60 | 120 | `"auto"` | `"llsw"` (19) | GRS 4 | GRS 24 |
    |---|---|---|---|---|---|---|---|---|---|---|
    | independent, usual | 5.1% | 5.6% | 6.5% | 8.1% | 13.1% | 21.0% | 5.7% | 7.4% | 8.2% | 26.1% |
    | independent, fixed-b | 4.9% | 4.9% | 4.9% | 4.8% | 4.8% | 4.7% | 4.9% | 4.9% | 4.9% | 4.9% |
    | AR(1) 0.5, usual | 26.0% | 10.1% | 8.4% | 9.4% | 14.0% | 21.9% | 9.2% | 8.8% | 22.3% | 32.1% |
    | AR(1) 0.5, fixed-b | 25.6% | 9.1% | 6.4% | 5.7% | 5.3% | 5.2% | 7.9% | 5.9% | 15.8% | 8.0% |
    | power (alphas 0.3%), usual | 58.7% | 38.0% | 33.6% | 34.5% | 40.6% | 49.8% | 35.7% | 33.8% | 83.2% | 85.0% |
    | power (alphas 0.3%), fixed-b | 58.2% | 36.0% | 28.9% | 26.3% | 22.6% | 20.6% | 32.8% | 27.1% | 77.4% | 51.7% |

    In the AR(1) design the factor has autocorrelation 0.3.

### The published critical values

The critical values of a t-test are within 1.6% of all 200 in Table I of Kiefer and Vogelsang (2005).

??? note "Details: the comparison"
    The table has four quantiles (90% to 99%) at 50 bandwidths. Its values are simulated, except those for a bandwidth of the whole sample, which are exact; there the difference is at most 0.3%.

    For tests of 1, 2 and 5 restrictions, the simulator of the R package fixedCV gives the same critical values within its simulation error (T = 100, 4,000 to 40,000 samples).

### How the fixed-b distribution is computed

The fixed-b distribution is simulated, except without lags, where the p-values are exact (Hotelling's F test).

??? note "Details: draws, grids and accuracy"
    The distribution is drawn once per number of restrictions and bandwidth. There are 10,000 draws, or fewer above 50 restrictions, down to 1,000. The draws use the eigenvalues of the Bartlett matrix:

    - Up to 1,000 periods, use the T x T matrix.
    - Above 1,000 periods, use a grid of 1,000 points or, if the bandwidth is at most 2% of T, use the kernel's Fourier transform at all T periods.

    The Fourier transform is not accurate with more than T / (lags + 1) restrictions. Up to 5,000 periods, those cases use the T x T matrix again.

    To check the approximation, the reference distribution used 1,500 to 6,000 draws based on all the eigenvalues of the T x T matrix. The check covered 25 to 100 restrictions, T = 1,500 and 3,000, and 3 to 150 lags.

    At the approximate 5% critical value, the reference p-value was 0.047 to 0.057 (Monte Carlo standard error 0.001 to 0.002).

## Simulation: unbalanced Fama-MacBeth

In simulations with missing returns, the true premium is rejected between 4.2% and 5.0% of the time at the 5% level.

??? note "Details: design and results"
    Returns are on one traded factor with betas between 0.2 and 1.8. Half of the assets start in the middle of the sample, and 5% of the returns are missing at random.

    There are 10,000 samples (`unbalanced_premia`). Size is how often the true premium is rejected at 5%. RMSE is the root mean squared error of the premium, in percent a month.

    The last two columns use only the assets with full histories, without their random gaps.

    | T | N | size | bias | RMSE | full histories only: size | RMSE |
    |---|---|---|---|---|---|---|
    | 120 | 25 | 4.7% | -0.02% | 0.45% | 4.8% | 0.46% |
    | 240 | 25 | 4.5% | -0.01% | 0.32% | 4.8% | 0.33% |
    | 600 | 25 | 5.0% | 0.00% | 0.20% | 5.0% | 0.21% |
    | 240 | 100 | 4.2% | -0.01% | 0.29% | 4.3% | 0.29% |
