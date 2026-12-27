"""Fan, Liao and Yao's own MATLAB code against their printed formulas and ``fan_liao_yao``: the figures under
"The authors' code" in docs/validation/many-assets.md.

Their code is not part of aptests and is not redistributed. Download the replication files of "Power
Enhancement in High-Dimensional Cross-Sectional Tests" (Econometrica 83, 2015, supplemental material) and run

    python scripts/fan_liao_yao_reference.py <folder with sim_nondiag.m> <matlab executable>

Without the second argument the comparisons that run MATLAB are left out. The code departs from the paper
in five ways, all in ``statistics`` below. The script checks that aptests equals the paper's formulas and that
their code equals the formulas with the five departures, on the same 160 panels; it then gives the
rejection rates of both versions on the same samples of a true model, in the authors' own design.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.stats import norm

import aptests as apt

# The calibration in their genFPM_nondiag.m, which is the paper's Table 1 (returns in percent)
MEAN_B = np.array([0.9833, -0.1233, 0.0839])
COV_B = np.array([[0.0921, -0.0178, 0.0436], [-0.0178, 0.0862, -0.0211], [0.0436, -0.0211, 0.7624]])
MEAN_F = np.array([0.0260, 0.0211, -0.0043])
COV_F = np.array([[3.2351, 0.1783, 0.7783], [0.1783, 0.5069, 0.0102], [0.7783, 0.0102, 0.6586]])


def panel(rng: np.random.Generator, t: int, n: int, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns and factors in decimals from their design: residuals correlated in blocks of five assets,
    each depending on the three before it with coefficients N(0, 0.1^2)."""
    b = rng.multivariate_normal(MEAN_B, COV_B, n)
    f = rng.multivariate_normal(MEAN_F, COV_F, t)
    z = rng.standard_normal((t, n // 5, 5))
    u = z.copy()
    for lag in (1, 2, 3):
        u[:, :, lag:] += 0.1 * rng.standard_normal((n // 5, 5 - lag)) * z[:, :, :-lag]
    return (alpha + f @ b.T + u.reshape(t, n)) / 100, f / 100


def statistics(r: np.ndarray, f: np.ndarray, authors: bool) -> tuple[float, float, np.ndarray]:
    """J_wald, J_0 and the assets that pass the screen: by the paper's section 4, or as the authors' code
    computes them."""
    t, n = r.shape
    x = np.column_stack([np.ones(t), f])
    coef = np.linalg.lstsq(x, r, rcond=None)[0]
    e = r - x @ coef
    v = t - f.shape[1] - 1
    mean = f.mean(axis=0)
    ta = t * (1 - mean @ np.linalg.solve(f.T @ f / t, mean))
    ss = (e * e).sum(axis=0)
    corr = e.T @ e / np.sqrt(np.outer(ss, ss))
    rate = np.sqrt(np.log(n) / t)
    delta = np.log(np.log(t)) * np.sqrt(np.log(n))
    # 1. the residual variances are divided by T - 4 instead of T
    z = coef[0] / np.sqrt(ss / (v if authors else t))
    # 2. another threshold for the correlations, and none with few assets
    level = (1.5 * (1 / np.sqrt(n) + rate) if n > 0.3 * t else 0.0) if authors else rate
    shrunk = np.sign(corr) * np.maximum(np.abs(corr) - level, 0)
    np.fill_diagonal(shrunk, 1)
    q = ta * z @ np.linalg.solve(shrunk, z)
    if not authors:
        passed = np.abs(z) * np.sqrt(ta) > delta
        return (q - n) / np.sqrt(2 * n), np.sqrt(n) * ta * float(np.sum(z[passed] ** 2)), passed
    # 3. Pesaran and Yamagata's finite-sample mean and variance
    rho2 = 0.0
    if n > 0.3 * t:
        large = np.where(v * corr**2 > norm.ppf(1 - 0.05 / (n - 1)) ** 2, corr**2, 0)
        np.fill_diagonal(large, 0)
        rho2 = large.sum() / (n * (n - 1))
    spread = np.sqrt(2 * n * (v - 1) / (v - 4) * (1 + (n - 1) * rho2)) * v / (v - 2)
    # 4. the screen is 1.06 times the paper's and uses T, not T a
    passed = np.abs(z) * np.sqrt(t) > 1.06 * delta
    # 5. J_0 has no factor sqrt(N)
    return (q - n * v / (v - 2)) / spread, ta * float(np.sum(z[passed] ** 2)), passed


def _run_matlab(matlab: str, source: Path, work: Path, commands: str) -> str:
    (work / "norminv.m").write_text("function x = norminv(p, ~, ~)\nx = -sqrt(2) * erfcinv(2 * p);\nend\n")
    paths = f"addpath('{source.as_posix()}'); addpath('{work.as_posix()}'); cd('{work.as_posix()}');"
    done = subprocess.run([matlab, "-batch", f"{paths} {commands}"], capture_output=True, text=True)
    if done.returncode:
        sys.exit(done.stdout + done.stderr)
    return done.stdout


def _script(source: Path, name: str, changes: dict[str, str], work: Path) -> None:
    text = (source / "sim_nondiag.m").read_text(encoding="utf-8", errors="replace")
    for old, new in changes.items():
        if text.count(old) != 1:
            sys.exit(f"sim_nondiag.m is not the version this script was written for: {old!r}")
        text = text.replace(old, new)
    (work / f"{name}.m").write_text(text, encoding="utf-8")


def _apart(a: float, b: float) -> float:
    return float(abs(a - b) / max(1.0, abs(b)))


def compare(source: Path, matlab: str | None, work: Path) -> None:
    """The same panels through aptests, the formulas and (with MATLAB) the authors' code."""
    rng = np.random.default_rng(2015)
    worst = [0.0, 0.0]
    count = 0
    designs = ((300, 500), (500, 500), (300, 1000), (120, 300), (60, 200), (300, 60), (240, 70), (240, 100))
    for t, n in designs:
        panels = np.empty(20, dtype=object)
        for i in range(20):
            alpha = np.zeros(n)  # none, a few large ones, many small ones, or one of 1%
            if i % 4 == 1:
                alpha[: max(round(n / t), 1)] = 0.3
            elif i % 4 == 2:
                alpha[: int(n**0.4)] = np.sqrt(np.log(n) / t)
            elif i % 4 == 3:
                alpha[0] = 1.0
            r, f = panel(rng, t, n, alpha)
            panels[i] = {"r": r, "f": f}
            ours = apt.fan_liao_yao(r, f, threshold_c=1, small_sample=False)
            wald, screen, _ = statistics(r, f, authors=False)
            worst[0] = max(worst[0], _apart(ours.wald.statistic, wald), _apart(ours.screening, screen))
        count += len(panels)
        if matlab is None:
            continue
        savemat(work / "panels.mat", {"PANELS": panels})
        # the script calls Jiawei_geneFPM2, which their files lack: here it hands over these panels
        (work / "Jiawei_geneFPM2.m").write_text(
            "function [F, B, U, S] = Jiawei_geneFPM2(N, T)\nglobal PANELS CALL\nCALL = CALL + 1;\n"
            "F = PANELS{CALL}.f'; B = zeros(3, N); U = PANELS{CALL}.r'; S = [];\nend\n"
        )
        last = "    rec_FanPE(Rep) = (Fan_THtest+J > norminv(SigLevel,0,1));"
        changes = {
            "NN = 5000;": "NN = 20;",
            "N = 500; T = 300;": f"N = {n}; T = {t};",
            last: last + "\n    OUT{Rep} = struct('wald', Wald, 'j', J, 'passed', S_hat);",
        }
        _script(source, "same_panels", changes, work)
        load = "global PANELS CALL; load('panels.mat'); CALL = 0;"
        _run_matlab(matlab, source, work, f"{load} same_panels; save('out.mat', 'OUT');")
        for p, theirs in zip(panels, loadmat(work / "out.mat", simplify_cells=True)["OUT"], strict=True):
            wald, screen, passed = statistics(p["r"], p["f"], authors=True)
            worst[1] = max(worst[1], _apart(wald, theirs["wald"]), _apart(screen, theirs["j"]))
            if (np.flatnonzero(passed) + 1).tolist() != np.atleast_1d(theirs["passed"]).astype(int).tolist():
                sys.exit(f"T={t}, N={n}: other assets pass the screen")
    print(f"{count} panels: aptests and the paper's formulas differ by at most {worst[0]:.0e}")
    if matlab is not None:
        print(f"{count} panels: their code and the formulas with its departures, at most {worst[1]:.0e}")


def _rejections(job: tuple[int, int, int]) -> np.ndarray:
    t, n, part = job
    rng = np.random.default_rng([8, t, n, part])
    out = np.zeros(4)
    for _ in range(50):
        r, f = panel(rng, t, n, np.zeros(n))
        for i, authors in enumerate((True, False)):
            wald, screen, _ = statistics(r, f, authors)
            out[2 * i : 2 * i + 2] += wald > norm.ppf(0.95), wald + screen > norm.ppf(0.95)
    return out


def rates(reps: int = 4_000) -> None:
    """How often the code and the printed formulas reject a true model at 5%, on the same samples."""
    workers = int(os.environ.get("APTESTS_WORKERS", os.cpu_count() or 1))
    with ProcessPoolExecutor(workers) as pool:
        for t, n in ((300, 500), (500, 500), (120, 300), (60, 200)):
            x = sum(pool.map(_rejections, [(t, n, part) for part in range(reps // 50)])) / reps
            print(
                f"T={t}, N={n}, {reps} samples of a true model: their code J_wald {x[0]:.4f}, J {x[1]:.4f}; "
                f"the printed formulas J_wald {x[2]:.4f}, J {x[3]:.4f}",
                flush=True,
            )


def own_run(source: Path, matlab: str, work: Path) -> None:
    """Their script with their own generator, as downloaded but for 2,000 samples."""
    (work / "Jiawei_geneFPM2.m").write_text(
        "function [F, B, U, S] = Jiawei_geneFPM2(N, T)\n[F, B, U, S] = genFPM_nondiag(N, T);\nend\n"
    )
    _script(source, "own_design", {"NN = 5000;": "NN = 2000;"}, work)
    lines = _run_matlab(matlab, source, work, "rng(800); own_design;").strip().splitlines()
    print("their own script, T=300, N=500 (WaldPE is the paper's J):", *lines[-2:], sep="\n")


def main() -> None:
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    source, matlab = Path(sys.argv[1]).resolve(), sys.argv[2] if len(sys.argv) == 3 else None
    with tempfile.TemporaryDirectory() as folder:
        compare(source, matlab, Path(folder))
        if matlab is not None:
            own_run(source, matlab, Path(folder))
    rates()


if __name__ == "__main__":
    main()
