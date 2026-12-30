"""Reference values from Julian Thimme's cross-sectional asset-pricing code (Python port of the code for
"A Skeptical Appraisal of Robust Asset Pricing Tests"), for tests/test_thimme_reference.py.

The code is not part of aptests and is not redistributed: download "Cross-sectional Asset Pricing (Python)"
from https://sites.google.com/site/julianthimme/code, unzip it, and run

    python scripts/thimme_reference.py <path to the Omnibus_python folder>

Only its numbers are stored, in tests/data/thimme_reference.json. Its omnibus() fixes 3 Newey-West lags;
for values at 0 lags the script runs a temporary copy with that one setting changed.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).parents[1] / "tests" / "data" / "thimme_reference.json"
WEAK = (0, 5, 8, 13)  # the seeds of ``panel_weak``
PREMIA = [0.004, -0.002]  # the premia at which the Kleibergen tests are evaluated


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


def panel_gx(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A larger panel for the Giglio-Xiu estimator: 30 assets on 3 latent factors, T = 600, and 2
    observed factors that are noisy combinations of the latent ones."""
    rng = np.random.default_rng(seed)
    v = 0.005 + 0.04 * rng.standard_normal((600, 3))
    r = 0.002 + v @ rng.uniform(0.2, 1.5, (3, 30)) + 0.03 * rng.standard_normal((600, 30))
    g = v @ rng.uniform(-1.0, 1.0, (3, 2)) + 0.01 * rng.standard_normal((600, 2))
    return r, g


def panel_weak(seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One factor, the weaker the larger ``seed``, for the confidence sets."""
    rng = np.random.default_rng([54, seed])
    t, n = (60, 120, 240, 600)[seed % 4], (5, 10, 25)[seed % 3]
    f = 0.005 + 0.04 * rng.standard_normal((t, 1))
    b = rng.uniform(0.3, 1.5, (1, n)) * (1, 0.2, 0.05, 0)[seed // 4]
    return 0.002 + f @ b + 0.02 * rng.standard_normal((t, n)), f


def main() -> None:
    lag0 = Path(tempfile.mkdtemp())
    for py in Path(sys.argv[1]).glob("*.py"):
        shutil.copy(py, lag0)
    src = (lag0 / "Omnibus.py").read_text(encoding="utf-8")
    assert src.count("    lags = 3 ") == 1
    (lag0 / "Omnibus0.py").write_text(src.replace("    lags = 3 ", "    lags = 0 "), encoding="utf-8")
    # Kleibergen tests: excess returns, 0 lags; two run-time fixes (np.NaN is gone in NumPy 2, and its
    # Lambda0 == 0 check fails for a vector of premia). Its formulas are untouched.
    kz = src.replace("    lags = 3 ", "    lags = 0 ").replace("    excess_ret = 0 ", "    excess_ret = 1 ")
    kz = kz.replace("np.NaN", "np.nan").replace(
        "Lambda0 == 0 and", "(np.ndim(Lambda0) == 0 and Lambda0 == 0) and"
    )
    (lag0 / "OmnibusKZ.py").write_text(kz, encoding="utf-8")
    # KRS R^2 tests: its p-value routine fails on these weights, so this copy returns the weights
    # and the statistic it would pass to that routine; the test computes the p-value from them.
    old = "        ans['pval'] = linchi2.linchi2_func(T*(R2i-1),xi) # p-val for specification test"
    assert src.count(old) == 1
    r2 = src.replace(old, "        ans['xi'] = xi; ans['stat'] = T*(R2i-1)")
    old0 = "        ans['pval'] = 1-linchi2.linchi2_func(T*R2i,xi)"
    assert r2.count(old0) == 2  # R^2 = 0 tests (5.12, 5.13)
    r2 = r2.replace(old0, "        ans['xi'] = xi; ans['stat'] = T*R2i")
    (lag0 / "OmnibusR2.py").write_text(r2, encoding="utf-8")
    # Giglio-Xiu: one run-time fix (NumPy 2 refuses to store a length-1 array in a scalar slot).
    gx_old = "Gammahat[0, phat] = Gammatilde[0]"
    assert src.count(gx_old) == 1
    gx = src.replace(gx_old, "Gammahat[0, phat] = Gammatilde[0, 0]")
    (lag0 / "OmnibusGX3.py").write_text(gx, encoding="utf-8")
    (lag0 / "OmnibusGX0.py").write_text(gx.replace("    lags = 3 ", "    lags = 0 "), encoding="utf-8")
    sys.path[:0] = [sys.argv[1], str(lag0)]
    from Omnibus import omnibus  # type: ignore[import-not-found]
    from Omnibus0 import omnibus as omnibus0  # type: ignore[import-not-found]
    from OmnibusGX0 import omnibus as omnibus_gx0  # type: ignore[import-not-found]
    from OmnibusGX3 import omnibus as omnibus_gx3  # type: ignore[import-not-found]
    from OmnibusKZ import omnibus as omnibus_kz  # type: ignore[import-not-found]
    from OmnibusR2 import omnibus as omnibus_r2  # type: ignore[import-not-found]

    def real(x: object) -> list[float]:
        return [float(v) for v in np.real(np.asarray(x, dtype=complex)).ravel()]

    import scipy
    from scipy.optimize import brentq

    # Which code and versions produced the values: the reference file can be checked against a
    # later copy of Thimme's code without rerunning it.
    out: dict[str, dict[str, object]] = {
        "_provenance": {
            "generated": datetime.date.today().isoformat(),
            "source_sha256": {
                py.name: hashlib.sha256(py.read_bytes()).hexdigest()
                for py in sorted(Path(sys.argv[1]).glob("*.py"))
            },
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        }
    }
    for seed in (3, 4):
        r, f = panel(seed)
        out[str(seed)] = {
            "se_fama_macbeth": real(omnibus(r, f, 3.01)["SE"]),
            "se_shanken": real(omnibus(r, f, 3.03)["SE"]),
            "se_gmm_nw3": real(omnibus(r, f, 3.04)["SE"]),
            "se_krs_nw3": real(omnibus(r, f, 3.07)["SE"]),
            "se_rsquared_nw3": real(omnibus(r, f, 5.14)["SE"]),
            "rsquared_one_stat_nw3": real(omnibus_r2(r, f, 5.11)["stat"]),
            "rsquared_one_weights_nw3": real(omnibus_r2(r, f, 5.11)["xi"]),
            "rsquared_zero_stat_nw3": real(omnibus_r2(r, f, 5.12)["stat"]),
            "rsquared_zero_weights_nw3": real(omnibus_r2(r, f, 5.12)["xi"]),
            "wald_premia_robust_nw3": real(omnibus(r, f, 5.16)["Test"]),
            "grs": real(omnibus(r, f, 4.01)["Test"]),
            "beta_wald_nw3": real(omnibus(r, f, 1.02)["Test"]),
            "equal_beta_wald_iid": real(omnibus(r, f, 1.04)["Test"]),
            "equal_beta_wald_nw3": real(omnibus(r, f, 1.05)["Test"]),
            "grs_wald_nw3": real(omnibus(r, f, 4.03)["Test"]),
            "csrt_q_nw3": real(omnibus(r, f, 5.09)["Test"]),
            "csrt_q_iid": real(omnibus0(r, f, 5.10)["Test"]),
            "csrt_p_finite_iid": real(omnibus0(r, f, 5.10)["pval"]),
        }
        # Kleibergen (2009) and Kleibergen, Kong and Zhan (2023) at gamma = PREMIA, no intercept.
        lam = np.array(PREMIA)[:, None]
        for key, method in [
            ("grs_far", 4.09),
            ("far_chi2", 4.10),
            ("gls_lm", 4.12),
            ("jgls_f", 4.13),
            ("fm_lm_f", 4.15),
            ("jfm", 4.18),
        ]:
            res = omnibus_kz(r, f, method, lam)
            out[str(seed)][key] = real(res["Test"])
            out[str(seed)][key + "_p"] = real(res["pval"])
        # GMM SDF m = 1 - b'(f - Ef), 0 lags, first factor only (with two factors its 6.01 and 6.02
        # stop on an unbound variable, and its 6.03 and 6.04 t-statistics take an element-wise square
        # root of the covariance matrix).
        f1 = f[:, :1]
        for key, method, fields in [
            ("sdf_ols_noint", 6.01, ("b",)),
            ("sdf_ols", 6.02, ("b", "T")),
            ("sdf_gls_noint", 6.03, ("b", "T")),
            ("sdf_gls_noint_mis", 6.04, ("T",)),
        ]:
            res = omnibus0(r, f1, method)
            for field in fields:
                out[str(seed)][f"{key}_{field.lower()}"] = real(res[field])
    for seed in (3, 4):
        r, g = panel_gx(seed)
        for key, fn in [("gx_nw3", omnibus_gx3), ("gx_nw0", omnibus_gx0)]:
            res = fn(r, g, 3.06)
            out[str(seed)][key + "_premia"] = real(res["Theta_GX"])
            out[str(seed)][key + "_se"] = real(res["SE"])
            out[str(seed)][key + "_rsquared"] = real(res["RSQ_cs_GX"])

    # The ends of the 95% set of FM-LM: where the p-value of his 4.15 crosses 5%, found on a grid.
    out["fm_lm_intervals"] = {}
    grid = np.geomspace(1e-5, 1e3, 2_000)
    grid = np.concatenate([-grid[::-1], [0.0], grid])
    for seed in WEAK:
        r, f = panel_weak(seed)

        def above(gamma: float, r: np.ndarray = r, f: np.ndarray = f) -> float:
            return real(omnibus_kz(r, f, 4.15, np.array([[gamma]]))["pval"])[0] - 0.05

        p = np.array([above(gamma) for gamma in grid])
        cross = np.flatnonzero((p[1:] >= 0) != (p[:-1] >= 0))
        ends = [brentq(above, grid[i], grid[i + 1], xtol=1e-15, rtol=1e-14) for i in cross]
        out["fm_lm_intervals"][str(seed)] = [bool(p[0] >= 0), *ends]
    OUT.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    shutil.rmtree(lag0)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
