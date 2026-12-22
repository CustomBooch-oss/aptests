"""Run every method on real data from Kenneth French's data library and compare with stored results.

    python scripts/real_data.py            # compare with tests/data/real_data_results.json
    python scripts/real_data.py --write    # store the current results

The data are downloaded on first use into ~/.cache/aptests/french (override with APTESTS_CACHE);
nothing from the library is stored in this repository, only the results computed from it. The
library revises its data from time to time: when the downloaded data differ from those the stored
results came from (their SHA-256 is stored too), the comparison is loose, and exact otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

import aptests as apt

BASE = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
FILES = {
    "ff3": "F-F_Research_Data_Factors_CSV.zip",
    "ff5": "F-F_Research_Data_5_Factors_2x3_CSV.zip",
    "mom": "F-F_Momentum_Factor_CSV.zip",
    "p25": "25_Portfolios_5x5_CSV.zip",
    "ind17": "17_Industry_Portfolios_CSV.zip",
}
READ_ONLY = (  # only to check that read_returns reads them
    "F-F_Research_Data_Factors_daily_CSV.zip",
    "F-F_Research_Data_Factors_weekly_CSV.zip",
    "F-F_ST_Reversal_Factor_CSV.zip",
    "10_Portfolios_Prior_12_2_CSV.zip",
    "Portfolios_Formed_on_ME_CSV.zip",
    "Emerging_5_Factors_CSV.zip",
)
START, END = 196307, 202312
RESULTS = Path(__file__).parents[1] / "tests" / "data" / "real_data_results.json"


def _cache() -> Path:
    path = Path(os.environ.get("APTESTS_CACHE", Path.home() / ".cache" / "aptests")) / "french"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _download(name: str) -> bytes:
    target = _cache() / name
    if not target.exists():
        req = urllib.request.Request(BASE + name, headers={"User-Agent": "aptests-validation"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            target.write_bytes(resp.read())
    return target.read_bytes()


def _first_monthly_table(name: str) -> tuple[list[str], np.ndarray, np.ndarray]:
    """First table of a library CSV (monthly; value-weighted for portfolios): columns, YYYYMM, values."""
    raw = zipfile.ZipFile(io.BytesIO(_download(name)))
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


def load() -> tuple[dict[str, np.ndarray], dict[str, list[str]], str]:
    """Monthly data from START to END, in decimals: factors, portfolios (excess) and the risk-free rate."""
    tables = {key: _first_monthly_table(name) for key, name in FILES.items()}
    dates = np.arange(0)
    for i, (_, d, _) in enumerate(tables.values()):
        dates = d if i == 0 else np.intersect1d(dates, d)
    dates = dates[(dates >= START) & (dates <= END)]
    cols, out = {}, {}
    for key, (c, d, v) in tables.items():
        cols[key], out[key] = c, v[np.isin(d, dates)]
    rf = out["ff3"][:, cols["ff3"].index("RF")]
    data = {
        "rf": rf,
        "mkt": out["ff3"][:, [0]],
        "ff3": out["ff3"][:, :3],
        "ff5": out["ff5"][:, :5],
        "carhart": np.hstack([out["ff3"][:, :3], out["mom"][:, :1]]),
        "p25": out["p25"] - rf[:, None],
        "ind17": out["ind17"] - rf[:, None],
    }
    data["p25_ind17"] = np.hstack([data["p25"], data["ind17"]])
    digest = hashlib.sha256(b"".join(np.ascontiguousarray(v).tobytes() for v in data.values())).hexdigest()
    return data, cols, digest


def results(d: dict[str, np.ndarray]) -> dict[str, float]:
    """Every method's main numbers, under names that do not depend on the API's names."""
    out: dict[str, float] = {}

    def put(key: str, res: apt.TestResult) -> None:
        out[key + ".stat"], out[key + ".p"] = res.statistic, res.pvalue

    models = {"capm": d["mkt"], "ff3": d["ff3"], "ff5": d["ff5"], "carhart": d["carhart"]}
    for aname in ["p25", "p25_ind17"]:
        r = d[aname]
        gross = 1.0 + r + d["rf"][:, None]
        for mname, f in models.items():
            tag = f"{mname}/{aname}"
            put(f"grs/{tag}", apt.grs(r, f))
            put(f"grs_robust/{tag}", apt.grs(r, f, robust=True, lags=3))
            put(f"csrt/{tag}", apt.csrt(r, f))
            put(f"csrt_robust/{tag}", apt.csrt(r, f, robust=True, lags=3))
            a = apt.alphas(r, f, lags=3)
            out[f"alphas/{tag}.mean_abs"] = a.mean_absolute_alpha
            out[f"alphas/{tag}.rel"] = a.relative_mean_absolute_alpha or 0.0
            out[f"alphas/{tag}.share"] = a.unexplained_share or 0.0
            out[f"alphas/{tag}.r2"] = a.mean_rsquared
            for j in range(r.shape[1]):
                out[f"alphas/{tag}/{j}.alpha"] = a.alphas[j]
                out[f"alphas/{tag}/{j}.se_robust"] = a.std_errors("robust")[j]
            fm_auto = apt.fama_macbeth(r, f, lags="auto")
            for j, se in enumerate(fm_auto.std_errors()):
                out[f"fm_ols_auto/{tag}/{j}.se"] = se
            fm_andrews = apt.fama_macbeth(r, f, lags="andrews")
            for j, se in enumerate(fm_andrews.std_errors()):
                out[f"fm_ols_andrews/{tag}/{j}.se"] = se
            late = r.copy()
            late[:120, ::5] = np.nan  # a fifth of the assets start ten years late
            gaps = apt.fama_macbeth(late, f, unbalanced=True, lags=3)
            out[f"fm_unbalanced/{tag}.r2"] = gaps.rsquared
            for j, g in enumerate(gaps.risk_premia):
                out[f"fm_unbalanced/{tag}/{j}.gamma"] = g
                out[f"fm_unbalanced/{tag}/{j}.se"] = gaps.std_errors()[j]
            for label, res in apt.leave_out(r, f, groups={"first five": range(5)}).left_out.items():
                out[f"leave_out/{tag}/{label}.r2"] = res.rsquared
                for j, g in enumerate(res.risk_premia):
                    out[f"leave_out/{tag}/{label}/{j}.gamma"] = g
            put(f"cd/{tag}", apt.pesaran_cd(r, f))
            put(f"py/{tag}", apt.pesaran_yamagata(r, f))
            kz = apt.residual_factor_check(r, f)
            out[f"kzcheck/{tag}.share"], out[f"kzcheck/{tag}.raw"] = kz.share, kz.raw_share
            out[f"hjsel/{tag}.kept"] = len(apt.hj_factor_selection(gross, f).kept)
            b = apt.bayes_alpha_test(r, f)
            out[f"bayes/{tag}.bf"], out[f"bayes/{tag}.post"] = b.bayes_factor, b.posterior_null
            for j, res in enumerate(apt.beta_test(r, f)):
                put(f"beta/{tag}/{j}", res)
            for j, res in enumerate(apt.beta_test(r, f, robust=True, lags=3)):
                put(f"rbeta/{tag}/{j}", res)
            put(f"rank/{tag}", apt.rank_test(r, f))
            for j, res in enumerate(apt.beta_test(r, f, null="equal")):
                put(f"ebeta/{tag}/{j}", res)
            for j, res in enumerate(apt.beta_test(r, f, null="equal", robust=True, lags=3)):
                put(f"rebeta/{tag}/{j}", res)
            for j, res in enumerate(apt.traded_premia_test(r, f, lags=3)):
                put(f"traded/{tag}/{j}", res)
            for null in ["one", "zero"]:
                put(f"rsq_{null}/{tag}", apt.rsquared_value_test(r, f, null=null, lags=3))
            for weighting in ["ols", "gls"]:
                fm = apt.fama_macbeth(r, f, weighting=weighting, lags=3)
                for j, g in enumerate(fm.risk_premia):
                    out[f"fm_{weighting}/{tag}/{j}.gamma"] = g
                    for kind in apt.SE_TYPES:
                        out[f"fm_{weighting}/{tag}/{j}.se_{kind}"] = fm.std_errors(kind)[j]
                out[f"fm_{weighting}/{tag}.r2"] = fm.rsquared
                out[f"fm_{weighting}/{tag}.r2_std_error"] = fm.rsquared_std_error
                for kind in apt.SE_TYPES:
                    put(f"fm_{weighting}_wald_{kind}/{tag}", fm.wald_test(kind))
            fm = apt.fama_macbeth(r, f, bootstrap=199, rng=0)
            for j in range(len(fm.risk_premia)):
                out[f"fm_boot/{tag}/{j}.se"] = fm.std_errors("bootstrap")[j]
            put(f"premia/{tag}", apt.premia_test(r, f, fm.risk_premia[1:], lags=3))
            for method in ["grs_far", "gls_lm", "jgls", "fm_lm", "jfm"] + (
                ["clr"] if f.shape[1] == 1 else []
            ):
                put(
                    f"premia_{method}/{tag}",
                    apt.premia_test(r, f, fm.risk_premia[1:], method=method, factor_means="fixed"),
                )
            for method in ("grs_far", "gls_lm", "jgls", "fm_lm"):  # the default since 2.0, estimated means
                put(
                    f"premia_{method}_default/{tag}", apt.premia_test(r, f, fm.risk_premia[1:], method=method)
                )
            hj = apt.hj_distance(gross, f, lags=3)
            out[f"hj/{tag}.dist"] = hj.distance
            put(f"hj/{tag}", hj.test)
            for j, lam in enumerate(hj.params):
                out[f"hj/{tag}/{j}.lambda"] = lam
                for kind in hj.cov:
                    out[f"hj/{tag}/{j}.se_{kind}"] = hj.std_errors(kind)[j]
            gx = apt.giglio_xiu(r, f, lags=3)
            out[f"gx/{tag}.n_components"] = float(gx.n_components)
            for j, g in enumerate(gx.risk_premia):
                out[f"gx/{tag}/{j}.gamma"] = g
                out[f"gx/{tag}/{j}.se"] = gx.std_errors()[j]
            if r.shape[1] >= 20:
                spca = apt.supervised_pca(r, f, n_components=6, n_selected=10, lags=3)
                for j, g in enumerate(spca.risk_premia):
                    out[f"spca/{tag}/{j}.gamma"] = g
                    out[f"spca/{tag}/{j}.se"] = spca.std_errors()[j]
                omitted = apt.omitted_factor_check(r, f, n_components=6, n_selected=10, lags=3)
                out[f"omitted/{tag}.model"] = omitted.model_sharpe
                out[f"omitted/{tag}.latent"] = omitted.latent_sharpe
                put(f"omitted/{tag}", omitted.test)
            for weighting in ["ols", "gls"]:
                sdf = apt.sdf_gmm(r, f, weighting=weighting, lags=3)
                put(f"sdf_{weighting}/{tag}", sdf.test)
                for j, b in enumerate(sdf.params):
                    out[f"sdf_{weighting}/{tag}/{j}.b"] = b
                    for kind in sdf.cov:
                        out[f"sdf_{weighting}/{tag}/{j}.se_{kind}"] = sdf.std_errors(kind)[j]
        put(f"rank_boot/ff3/{aname}", apt.rank_test(r, d["ff3"], bootstrap=199, rng=0))
        mkt_mom = d["carhart"][:, [0, 3]]
        for weighting in ["ols", "gls"]:
            put(
                f"r2_{weighting}/ff5_first3_vs_ff5/{aname}",
                apt.rsquared_test(r, d["ff5"][:, :3], d["ff5"], weighting=weighting, lags=3),
            )
            put(
                f"r2_{weighting}/ff3_vs_mkt_mom/{aname}",
                apt.rsquared_test(r, d["ff3"], mkt_mom, weighting=weighting, lags=3),
            )
        gross = 1.0 + r + d["rf"][:, None]
        put(
            f"hjcmp/ff5_first3_vs_ff5/{aname}", apt.hj_distance_test(gross, d["ff5"][:, :3], d["ff5"], lags=3)
        )
        put(f"hjcmp/ff3_vs_mkt_mom/{aname}", apt.hj_distance_test(gross, d["ff3"], mkt_mom, lags=3))

    ff5 = d["ff5"]
    put("hk/ff3_rmw_cma", apt.huberman_kandel(ff5[:, 3:], ff5[:, :3]))
    f1, f2 = apt.step_down(ff5[:, 3:], ff5[:, :3])
    put("f1/ff3_rmw_cma", f1)
    put("f2/ff3_rmw_cma", f2)
    put("km/ff3_rmw_cma", apt.kempf_memmel(ff5[:, 3:], ff5[:, :3]))
    put("hk_robust/ff3_rmw_cma", apt.huberman_kandel(ff5[:, 3:], ff5[:, :3], robust=True, lags=3))
    put("srcmp/ff5_first3_vs_ff5", apt.sharpe_model_test(ff5[:, :3], ff5, lags=3))
    put("srcmp/ff3_vs_mkt_mom", apt.sharpe_model_test(d["ff3"], d["carhart"][:, [0, 3]], lags=3))
    b = apt.bayes_alpha_test(d["ff3"][:, 1:], d["mkt"])
    out["bayes/capm_vs_ff3.bf"], out["bayes/capm_vs_ff3.post"] = b.bayes_factor, b.posterior_null
    sr = apt.sharpe_ratio(ff5, lags=3)
    for j in range(5):
        out[f"sharpe/ff5/{j}.sr"], out[f"sharpe/ff5/{j}.se"] = sr.sharpe_ratios[j], sr.std_errors()[j]
    put("sharpe_test/hml_vs_mkt", apt.sharpe_test(ff5[:, 2], ff5[:, 0], lags=3))
    pvals = np.array(
        [out[k] for k in sorted(out) if k.startswith("rbeta/ff5/p25_ind17") and k.endswith(".p")]
    )
    for method in ["bonferroni", "holm", "bh", "by"]:
        for j, v in enumerate(apt.adjust_pvalues(pvals, method=method)):
            out[f"adjust/{method}/{j}"] = v
    return {k: float(v) for k, v in out.items()}


def compare(new: dict[str, float], stored: dict[str, float], rtol: float, atol: float) -> list[str]:
    bad = [k for k in sorted(set(new) | set(stored)) if k not in new or k not in stored]
    for k in sorted(set(new) & set(stored)):
        if not np.isclose(new[k], stored[k], rtol=rtol, atol=atol):
            bad.append(f"{k}: {stored[k]!r} -> {new[k]!r}")
    return bad


def reader_errors() -> list[str]:
    """French's files as downloaded today, read by ``read_returns``: the ones that are refused or differ from
    the first table of the file, found here by its rows alone."""
    bad = []
    for name in (*FILES.values(), *READ_ONLY):
        raw = zipfile.ZipFile(io.BytesIO(_download(name)))
        content = raw.read(raw.namelist()[0])
        lines = [[c.strip() for c in x.split(",")] for x in content.decode("latin-1").splitlines()]
        start = next(i for i, x in enumerate(lines) if len(x) > 1 and not x[0] and lines[i + 1][0].isdigit())
        rows = []
        for x in lines[start + 1 :]:
            if not (x[0].isdigit() and len(x[0]) == len(lines[start + 1][0])):
                break
            rows.append([float(c) if c not in ("-99.99", "-999") else np.nan for c in x[1:] if c])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "french.csv"
            path.write_bytes(content)
            try:
                got = apt.read_returns(path).to_numpy()
            except ValueError as error:
                bad.append(f"{name}: {error}")
                continue
        if got.shape != np.shape(rows) or not np.allclose(got, rows, equal_nan=True):
            bad.append(f"{name}: read {got.shape} for {np.shape(rows)}, or other values")
    return bad


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data, _, digest = load()
    new = results(data)
    if args.write:
        RESULTS.parent.mkdir(parents=True, exist_ok=True)
        import scipy

        payload = {
            "sample": [START, END],
            "data_sha256": digest,
            "versions": {
                "aptests": apt.__version__,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
            "results": new,
        }
        RESULTS.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"stored {len(new)} results from data {digest[:12]}")
        return 0
    stored = json.loads(RESULTS.read_text(encoding="utf-8"))
    same_data = stored["data_sha256"] == digest
    rtol, atol = (1e-9, 1e-12) if same_data else (0.05, 1e-3)
    bad = compare(new, stored["results"], rtol, atol)
    print(f"{len(new)} results, data {'unchanged' if same_data else 'revised'}; {len(bad)} differ")
    unread = reader_errors()
    print(f"{len(FILES) + len(READ_ONLY)} files; read_returns fails on {len(unread)}")
    bad += unread
    for line in bad[:50]:
        print("  ", line)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
