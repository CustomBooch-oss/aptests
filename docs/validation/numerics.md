# Numerical stability and provenance

### Stress tests

In the stress tests, each call either returned finite results or raised a `ValueError`.

??? note "Details: what was tried"
    Every public function was run with warnings and floating-point errors raised.

    | Input | Result |
    |---|---|
    | returns and factors scaled by 1e-8 to 1e8 | statistics, p-values and t-statistics unchanged to 1e-7 where the test is scale-free |
    | factors shifted by up to 1e6 | tests that depend only on the betas unchanged to 1e-6 |
    | factor pairs (f1, f1 + e z), which span the same space as (f1, z) | tests invariant to recombining the factors matched the (f1, z) values to 1e-3 until they refused the data as nearly collinear |

    The runs also covered:

    - test assets spanned by the factors up to noise of 1e-14;
    - the shortest sample each function accepts;
    - float32, integer and polars inputs.

    tests/test_common.py, tests/test_identification.py and tests/test_sdf.py keep the cases that found the three fixes in the 1.1 changelog.

### Limits on size

!!! warning
    Every function refuses a column whose largest value is above 1e8 or below 1e-10 in size.

    The spanning tests also refuse benchmarks and test assets a million times apart in size, or in different units.

??? note "Details: why these limits"
    Every public function was swept over data scaled from 1e-300 to 1e300.

    - Least squares dropped the intercept or a factor without a warning from about 1e12 and 1e-14 (`grs` gave p = 1 at 1e20).
    - Squares overflowed from about 1e80.
    - The spanning tests lost the alphas at 1e8.

    Inside the limits, every other function ran without warnings with the returns and the factors scaled separately by 1e-8 to 1e6. Scale-free results were unchanged to 1e-6.

    tests/test_degenerate.py keeps the cases.

### Provenance

Each reference file records what produced it.

??? note "Details: what each file records"
    | File | Records |
    |---|---|
    | `tests/data/thimme_reference.json` | the SHA-256 of every file of Thimme's code that was run, with the Python, NumPy and SciPy versions and the date |
    | `tests/data/authors_reference.json` | the source and SHA-256 of each outside file, whether it was run or transcribed, the versions and the date |
    | `tests/data/spantest_reference.json`, `tests/data/sandwich_reference.json`, `tests/data/plm_reference.json`, `tests/data/fixest_reference.json`, `tests/data/pwr_reference.json`, `tests/data/sharpe_reference.json` | the versions of the R package and of R, and the date |
    | `tests/data/stata_reference.json` | the versions of Stata, ranktest and rwolf2, and the date |
    | `tests/data/bootstrap_reference.json` | the versions of Stata, ranktest, R, rrpack, StepwiseTest, arch and statsmodels, and the date |
    | `tests/data/real_data_results.json` | the SHA-256 of the data and the aptests, Python, NumPy and SciPy versions |

    `scripts/real_data.py` checks `tests/data/real_data_results.json` weekly on Kenneth French's data.

    A later copy of the outside code can be compared with the hashes before its values are trusted to stand in for these.
