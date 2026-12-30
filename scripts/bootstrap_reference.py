"""The bootstrap p-values of rank_test, and of romano_wolf with lags, rebuilt with other packages, used only
as an outside check: no code of theirs is copied into aptests. Run from the repo root:

    python scripts/bootstrap_reference.py <Stata executable> <Rscript executable> [R library path]

with arch installed, ``ssc install ranktest`` in Stata, and rrpack and StepwiseTest in R.

- rank_test: rrpack fits the betas of reduced rank and R makes the samples; Stata's ranktest11 gives the
  statistic of the data and of each sample. Only the random signs come from aptests.
- romano_wolf: arch draws the circular blocks, from the same seed as aptests, statsmodels runs a regression on
  each resample and StepwiseTest does the step-down. It gives decisions, not p-values: kept is the first m for
  which it rejects at the level (m + 1/2) / 199.
  Once it has rejected them all, it stops with an index out of bounds."""

from __future__ import annotations

import datetime
import json
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import statsmodels.api as sm
from arch.bootstrap import CircularBlockBootstrap  # type: ignore[import-not-found]

from aptests._bootstrap import sign_weights

sys.path.insert(0, str(Path(__file__).parents[1] / "tests"))
from test_bootstrap_reference import DRAWS, FILE, SEED, block_panel, rank_panel

RANK = [  # seed, periods, assets, factors, strength of the last factor, intercept, lags
    (0, 120, 8, 1, 0.05, True, 0),
    (1, 120, 10, 3, 0.15, True, 0),
    (2, 60, 6, 2, 0.2, False, 0),
    (3, 240, 8, 2, 0.1, True, 2),
]
BLOCKS = [  # seed, periods, assets, factors, lags, alternative
    (0, 60, 5, 1, 2, "two-sided"),
    (1, 120, 8, 3, 5, "greater"),
    (2, 120, 6, 0, 3, "two-sided"),
    (3, 240, 10, 2, 11, "two-sided"),
]
R_CODE = """
args <- commandArgs(trailingOnly = TRUE)
if (length(args) > 2) .libPaths(c(args[3], .libPaths()))
library(rrpack)
library(StepwiseTest)
rd <- function(p, s) as.matrix(read.csv(sprintf("%s%d.csv", p, s), header = FALSE))
for (s in seq_len(as.integer(args[1])) - 1) {
  y <- rd("y", s); f <- rd("f", s); w <- rd("w", s); k <- ncol(f)
  e <- residuals(lm(y ~ f)); yc <- scale(y, scale = FALSE); fc <- scale(f, scale = FALSE)
  # rank 0 with one factor: no betas
  fit <- if (k == 1) 0 * yc else rrr.fit(yc, fc, nrank = k - 1, weight = solve(crossprod(e) / nrow(y)))$fitted
  out <- do.call(rbind, lapply(0:nrow(w), function(b)
    cbind(b, seq_len(nrow(y)), if (b == 0) y else fit + e * w[b, ], f)))
  colnames(out) <- c("b", "time", paste0("r", seq_len(ncol(y))), paste0("f", seq_len(k)))
  write.table(format(out, digits = 17, trim = TRUE), sprintf("samples%d.csv", s), sep = ",",
              row.names = FALSE, quote = FALSE)
}
for (s in seq_len(as.integer(args[2])) - 1) {
  stat <- rd("stat", s); boot <- rd("boot", s)
  first <- rep(NA, length(stat))
  for (m in 0:(nrow(boot) - 1)) {
    rejected <- tryCatch(as.vector(FWERkControl(t(stat), t(boot), 1, (m + 0.5) / nrow(boot))$Reject) != 0,
      error = function(e) if (grepl("out of bounds", conditionMessage(e))) TRUE else stop(e))
    first[is.na(first) & rejected] <- m
  }
  writeLines(as.character(ifelse(is.na(first), "nan", first)), sprintf("first%d.txt", s))
}
writeLines(c(as.character(getRversion()), as.character(packageVersion("rrpack")),
             as.character(packageVersion("StepwiseTest"))), "versions.txt")
"""


def _write_blocks(folder: Path) -> list[dict[str, object]]:
    out = []
    for i, (seed, t, n, k, lags, alternative) in enumerate(BLOCKS):
        r, f = block_panel(seed, t, n, k)
        x = np.column_stack([np.ones(t), f])
        fits = [sm.OLS(r[:, j], x).fit() for j in range(n)]
        blocks = CircularBlockBootstrap(lags + 1, np.arange(t), seed=np.random.default_rng(SEED))
        draws = np.empty((DRAWS, n))
        for d, ((rows,), _) in enumerate(blocks.bootstrap(DRAWS)):
            for j, whole in enumerate(fits):
                fit = sm.OLS(r[rows, j], x[rows]).fit()
                draws[d, j] = (fit.params[0] - whole.params[0]) / fit.bse[0]
        stat = np.array([fit.tvalues[0] for fit in fits])
        if alternative == "two-sided":
            stat, draws = np.abs(stat), np.abs(draws)
        np.savetxt(folder / f"stat{i}.csv", stat[None], delimiter=",", fmt="%.17g")
        np.savetxt(folder / f"boot{i}.csv", draws, delimiter=",", fmt="%.17g")
        case = {"seed": seed, "t": t, "n": n, "k": k, "lags": lags, "alternative": alternative}
        out.append(case | {"reached": (draws >= stat).sum(axis=0).tolist()})
    return out


def _write_rank(folder: Path) -> str:
    """Write the panels and signs and return the Stata commands."""
    do = ["set more off", "set type double"]
    for i, (seed, t, n, k, strength, intercept, lags) in enumerate(RANK):
        r, f = rank_panel(seed, t, n, k, strength)
        y = r[:, :-1] - r[:, -1:] if intercept else r
        signs = sign_weights(t, DRAWS, lags, np.random.default_rng(SEED))
        for name, x in (("y", y), ("f", f), ("w", signs)):
            np.savetxt(folder / f"{name}{i}.csv", x, delimiter=",", fmt="%.17g")
        cov = f"robust bw({lags + 1}) kernel(bartlett)" if lags else "robust"
        do += [
            f'import delimited using "samples{i}.csv", clear asdouble case(preserve)',
            "save samples, replace",
            f'file open h using "rank{i}.txt", write',
            f"forvalues b = 0/{DRAWS} {{",
            "use if b == `b' using samples, clear",
            "tsset time",
            f"quietly ranktest11 (r1-r{y.shape[1]}) (f1-f{k}), full wald {cov}",
            "file write h %24.0g (r(chi2)) _n",
            "}",
            "file close h",
        ]
    do += ['file open h using "stata.txt", write', "file write h (c(stata_version))", "file close h", ""]
    return "\n".join(do)


def main(stata: str, rscript: str, *library: str) -> None:
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        (folder / "run.do").write_text(_write_rank(folder))
        blocks = _write_blocks(folder)
        (folder / "run.R").write_text(R_CODE)
        r_args = [rscript, "run.R", str(len(RANK)), str(len(BLOCKS)), *library]
        subprocess.run(r_args, cwd=folder, check=True, timeout=600)
        subprocess.run([stata, "/e", "do", "run.do"], cwd=folder, check=True, timeout=600)
        if not (folder / "stata.txt").exists():
            sys.exit((folder / "run.log").read_text()[-2000:])
        names = ("seed", "t", "n", "k", "strength", "intercept", "lags")
        rank = []
        for i, case in enumerate(RANK):
            stat, *draws = np.loadtxt(folder / f"rank{i}.txt").tolist()
            rank.append(dict(zip(names, case, strict=True)) | {"statistic": stat, "draws": draws})
        for i, block in enumerate(blocks):
            first = np.loadtxt(folder / f"first{i}.txt")
            block["first_rejected"] = [None if np.isnan(m) else int(m) for m in first]
        r, rrpack, stepwise = (folder / "versions.txt").read_text().split()
        about = {
            "generated": str(datetime.date.today()),
            "Stata": (folder / "stata.txt").read_text().strip(),
            "ranktest11": "1.4.01 (with ranktest 2.0.04)",
            "R": r,
            "rrpack": rrpack,
            "StepwiseTest": stepwise,
            "arch": version("arch"),
            "statsmodels": version("statsmodels"),
        }
    out = {"_provenance": about, "rank_test": rank, "romano_wolf": blocks}
    FILE.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:])
