"""Write the datasets that scripts/spantest_reference.R scores with the R package spantest."""

from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests" / "data"
CASES = {  # name: (T, K, N, alpha scale, heavy tails)
    "small_null": (60, 1, 1, 0.0, False),
    "mid_null": (120, 3, 5, 0.0, False),
    "mid_alpha": (240, 5, 10, 0.004, False),
    "fat_tails": (100, 3, 2, 0.002, True),
    "wide": (80, 2, 25, 0.0, False),
}


def main() -> None:
    rng = np.random.default_rng(20261208)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (t, k, n, a, fat) in CASES.items():
        f = 0.005 + 0.04 * rng.standard_normal((t, k))
        beta = rng.uniform(0.2, 1.4, (k, n))
        noise = rng.standard_t(4, (t, n)) / np.sqrt(2) if fat else rng.standard_normal((t, n))
        common = rng.standard_normal((t, 1))  # cross-sectional dependence in the residuals
        e = 0.02 * (0.8 * noise + 0.6 * common)
        r = a * rng.standard_normal(n) + f @ beta + e
        np.savetxt(OUT / f"{name}_r1.csv", f, delimiter=",", fmt="%.17g")
        np.savetxt(OUT / f"{name}_r2.csv", r, delimiter=",", fmt="%.17g")


if __name__ == "__main__":
    main()
