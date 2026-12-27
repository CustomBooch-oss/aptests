# Example: Fama-French 25 portfolios

[`examples/fama_french_25.py`](https://github.com/CustomBooch-oss/aptests/blob/main/examples/fama_french_25.py) runs the classic tests on real data: does the Fama-French three-factor model price the 25 size and book-to-market portfolios?

It downloads the data from [Kenneth French's data library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) when run. None of it is stored in the repository.

```bash
pip install aptests pandas
python examples/fama_french_25.py
```

On the library's data for July 1963 to December 2023 (726 months):

```
GRS, CAPM: F =  4.343  p = 2.31e-11  df = (25, 700)
GRS, FF3 : F =  3.790  p = 2.57e-09  df = (25, 698)
Pesaran-Yamagata, FF3: J = 7.683  p = 7.78e-15

Fama-MacBeth risk premia, FF3 (monthly %); t-statistics by standard-error type
   risk_premia            fama_macbeth                 shanken                  robust misspecification_robust
const    1.231                    4.73                    4.64                    4.70                    4.38
Mkt-RF  -0.641                   -2.07                   -2.05                   -2.04                   -1.92
SMB      0.124                    1.08                    1.07                    1.08                    1.08
HML      0.329                    2.91                    2.91                    2.92                    2.92
cross-sectional R^2 = 0.63

Are the premia identified? (useless factors and reduced-rank betas)
beta test, Mkt-RF: F =    3174.2  p = 0.00e+00
beta test, SMB   : F =    3154.2  p = 0.00e+00
beta test, HML   : F =    1615.4  p = 0.00e+00
rank test, null [1, B] reduced rank: KP = 275.2  p = 1.24e-45  df = (22,)

HJ distance, FF3 linear SDF: 0.2941  (Jagannathan-Wang p = 6.81e-06)
```

## Reading the output

- **GRS rejects both models.** The 25 portfolios have alphas the factors cannot explain, which is the well-known small-growth anomaly.
- **The cross-section has a large intercept and a negative market premium.** If the model were right with excess returns, the intercept would be zero and the market premium would equal the market's mean excess return (0.57% a month here).
- **The standard errors matter.** With the classic errors the market premium is significant at 5% (t = −2.07). Once the model is allowed to be wrong, it is not (t = −1.92).
- **The premia are identified.** Every factor has betas (the beta tests reject zero betas), and the rank test rejects reduced rank by a wide margin (its chi-square p-value is too small with 25 assets, but with `bootstrap=499` it is 0.002, the smallest possible), so the risk premia above are not artefacts of a useless factor.
- **The HJ distance** of 0.29 means the best linear SDF in the three factors still misprices some portfolio of the 25 by 0.29 per unit of root mean square payoff, and the test rejects that it prices them exactly.

French revises the data from time to time, so later downloads give slightly different numbers.
