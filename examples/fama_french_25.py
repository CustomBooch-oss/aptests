"""The classic test: does the Fama-French three-factor model price the 25 size/book-to-market portfolios?

Downloads two files from Kenneth French's data library when run (nothing from it is stored in this
repository): monthly factors and the 25 value-weighted size x book-to-market portfolios.

    python examples/fama_french_25.py [--start 196307] [--end 202312]

The data are revised from time to time, so results move slightly between downloads and differ from
the published tables of older papers.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile

import numpy as np

import aptests as apt

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def first_monthly_table(name: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """First table of a library CSV (monthly, value-weighted): column names, YYYYMM dates, values."""
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "aptests-example"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = zipfile.ZipFile(io.BytesIO(resp.read()))
    text = raw.read(raw.namelist()[0]).decode("latin-1").splitlines()
    start = next(
        i
        for i, line in enumerate(text)
        if line.startswith(",") and i + 1 < len(text) and text[i + 1].split(",")[0].strip().isdigit()
    )
    columns = [c.strip() for c in text[start].split(",")[1:]]
    dates, rows = [], []
    for line in text[start + 1 :]:
        cells = [c.strip() for c in line.split(",")]
        if not cells[0].isdigit() or len(cells[0]) != 6:
            break
        dates.append(int(cells[0]))
        rows.append([float(c) for c in cells[1:]])
    return columns, np.array(dates), np.array(rows) / 100.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=196307)
    parser.add_argument("--end", type=int, default=202312)
    args = parser.parse_args()

    fcols, fdates, factors = first_monthly_table("F-F_Research_Data_Factors_CSV.zip")
    _, pdates, portfolios = first_monthly_table("25_Portfolios_5x5_CSV.zip")
    dates = np.intersect1d(fdates, pdates)
    dates = dates[(dates >= args.start) & (dates <= args.end)]
    f = factors[np.isin(fdates, dates)]
    p = portfolios[np.isin(pdates, dates)]
    if np.any(p <= -0.99):
        raise SystemExit("missing-data codes (-99.99) in the sample; choose another period")
    mkt, smb, hml, rf = f[:, 0], f[:, 1], f[:, 2], f[:, 3]
    excess = p - rf[:, None]
    ff3 = np.column_stack([mkt, smb, hml])
    print(f"{fcols[:3]} and 25 portfolios, {dates[0]}-{dates[-1]}, T = {len(dates)} months\n")

    for label, fac in (("CAPM", mkt), ("FF3", ff3)):
        g = apt.grs(excess, fac)
        print(f"GRS, {label:4s}: F = {g.statistic:6.3f}  p = {g.pvalue:.2e}  df = {g.df}")
    py = apt.pesaran_yamagata(excess, ff3)
    print(f"Pesaran-Yamagata, FF3: J = {py.statistic:.3f}  p = {py.pvalue:.2e}\n")

    res = apt.fama_macbeth(excess, ff3)
    print("Fama-MacBeth risk premia, FF3 (monthly %); t-statistics by standard-error type")
    print(f"{'':6s}{'risk_premia':>8s}" + "".join(f"{k:>24s}" for k in apt.SE_TYPES))
    for i, name in enumerate(["const", "Mkt-RF", "SMB", "HML"]):
        ts = "".join(f"{res.tstats(k)[i]:24.2f}" for k in apt.SE_TYPES)
        print(f"{name:6s}{100 * res.risk_premia[i]:8.3f}{ts}")
    print(f"cross-sectional R^2 = {res.rsquared:.2f}\n")

    print("Are the premia identified? (useless factors and reduced-rank betas)")
    for name, b in zip(["Mkt-RF", "SMB", "HML"], apt.beta_test(excess, ff3), strict=True):
        print(f"beta test, {name:6s}: F = {b.statistic:9.1f}  p = {b.pvalue:.2e}")
    rk = apt.rank_test(excess, ff3)
    print(
        f"rank test, null [1, B] reduced rank: KP = {rk.statistic:.1f}  p = {rk.pvalue:.2e}  df = {rk.df}\n"
    )

    gross = 1.0 + p  # gross portfolio returns, priced at 1
    hj = apt.hj_distance(gross, ff3)
    print(f"HJ distance, FF3 linear SDF: {hj.distance:.4f}  (Jagannathan-Wang p = {hj.test.pvalue:.2e})")


if __name__ == "__main__":
    main()
