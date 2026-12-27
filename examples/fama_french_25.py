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
from tempfile import TemporaryDirectory

import aptests as apt

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"


def french(name: str):
    """A monthly table of a library CSV as a pandas DataFrame, in decimals, indexed by date."""
    req = urllib.request.Request(BASE + name, headers={"User-Agent": "aptests-example"})
    with urllib.request.urlopen(req, timeout=60) as resp, TemporaryDirectory() as folder:
        archive = zipfile.ZipFile(io.BytesIO(resp.read()))
        return apt.read_returns(archive.extract(archive.namelist()[0], folder), percent=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=196307)
    parser.add_argument("--end", type=int, default=202312)
    args = parser.parse_args()

    factors, portfolios = french("F-F_Research_Data_Factors_CSV.zip"), french("25_Portfolios_5x5_CSV.zip")
    dates = factors.index.intersection(portfolios.index)
    months = dates.year * 100 + dates.month
    dates = dates[(months >= args.start) & (months <= args.end)]
    ff3, rf, p = factors.loc[dates, ["Mkt-RF", "SMB", "HML"]], factors.loc[dates, "RF"], portfolios.loc[dates]
    if p.isna().any(axis=None):
        raise SystemExit("missing-data codes (-99.99) in the sample; choose another period")
    mkt = ff3["Mkt-RF"]
    excess = p.sub(rf, axis=0)
    print(
        f"{list(ff3.columns)} and 25 portfolios, {dates[0]:%Y%m}-{dates[-1]:%Y%m}, T = {len(dates)} months\n"
    )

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
