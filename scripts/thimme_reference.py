"""Reference values from Julian Thimme's cross-sectional asset-pricing code (Python port of the code for
"A Skeptical Appraisal of Robust Asset Pricing Tests"), for tests/test_thimme_reference.py.

The code is not part of aptests and is not redistributed: download "Cross-sectional Asset Pricing (Python)"
from https://sites.google.com/site/julianthimme/code, unzip it, and run

    python scripts/thimme_reference.py <path to the Omnibus_python folder>

Only its numbers are stored, in tests/data/thimme_reference.json. Its omnibus() fixes 3 Newey-West lags.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).parents[1] / "tests" / "data" / "thimme_reference.json"


def panel(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The simulated panel both this script and the test use: 10 misspecified assets, 2 factors, T = 600."""
    rng = np.random.default_rng(seed)
    f = 0.006 + 0.045 * rng.standard_normal((600, 2))
    r = (
        0.003 * rng.standard_normal(10)
        + f @ rng.uniform(0.3, 1.5, (2, 10))
        + 0.03 * rng.standard_normal((600, 10))
    )
    return r, f


def main() -> None:
    sys.path.insert(0, sys.argv[1])
    from Omnibus import omnibus  # type: ignore[import-not-found]

    def real(x: object) -> list[float]:
        return [float(v) for v in np.real(np.asarray(x, dtype=complex)).ravel()]

    out = {}
    for seed in (3, 4):
        r, f = panel(seed)
        out[str(seed)] = {
            "se_fama_macbeth": real(omnibus(r, f, 3.01)["SE"]),
            "se_shanken": real(omnibus(r, f, 3.03)["SE"]),
            "se_gmm_nw3": real(omnibus(r, f, 3.04)["SE"]),
            "se_krs_nw3": real(omnibus(r, f, 3.07)["SE"]),
            "se_rsquared_nw3": real(omnibus(r, f, 5.14)["SE"]),
            "grs": real(omnibus(r, f, 4.01)["Test"]),
            "beta_wald_nw3": real(omnibus(r, f, 1.02)["Test"]),
        }
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
