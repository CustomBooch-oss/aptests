"""aptests: asset-pricing tests in Python.

Spanning and alpha tests (GRS, Kan-Zhou, Huberman-Kandel, Kempf-Memmel, Pesaran-Yamagata),
two-pass cross-sectional regressions with Shanken and misspecification-robust standard errors, and
the Hansen-Jagannathan distance with the Jagannathan-Wang test, the Barillas-Shanken Bayesian
alpha test, tests for useless factors and identification, Sharpe-ratio inference, and
multiple-testing adjustments, and model comparison by cross-sectional R-squared, Sharpe ratio and HJ distance.

Inputs have periods in rows and are paired by position: pandas inputs must share their index, and
NumPy arrays and Polars frames must be aligned by date before the call. ``align`` matches panels by
date, ``read_returns`` reads CSV files and ``check_data`` looks for problems in the data.
"""

from importlib import metadata as _metadata

from ._chi2 import weighted_chi2_sf
from ._results import BetaTests, TestResult
from .advise import AdviceResult, Recommendation, advise
from .bayes import (
    BayesAlphaResult,
    BryzgalovaHuangJulliardResult,
    bayes_alpha_test,
    bryzgalova_huang_julliard,
)
from .characteristics import (
    CharacteristicPremiaResult,
    characteristic_portfolios,
    characteristic_premia,
    monotonicity_test,
    sort_portfolios,
)
from .check import DataCheckResult, check_data
from .compare import (
    ModelComparisonResult,
    compare_models,
    hj_distance_test,
    rsquared_test,
    sharpe_model_test,
)
from .data import align, read_returns
from .evaluate import Evaluation, evaluate
from .identification import (
    PremiaIntervalResult,
    beta_test,
    premia_confidence_set,
    premia_interval,
    premia_test,
    rank_test,
)
from .multiple import (
    GiglioLiaoXiuResult,
    RomanoWolfResult,
    adjust_pvalues,
    giglio_liao_xiu,
    romano_wolf,
    tests_frame,
)
from .oos import ModelConfidenceSetResult, OutOfSampleResult, model_confidence_set, out_of_sample
from .sdf import (
    FactorSelectionResult,
    HJResult,
    KozakNagelSantoshResult,
    SDFResult,
    hj_distance,
    hj_factor_selection,
    kozak_nagel_santosh,
    sdf_gmm,
)
from .selection import FengGiglioXiuResult, HarveyLiuResult, feng_giglio_xiu, harvey_liu
from .sharpe import DeflatedSharpeResult, SharpeResult, deflated_sharpe, sharpe_ratio, sharpe_test
from .spanning import (
    AlphaResult,
    PowerEnhancementResult,
    alphas,
    fan_liao_yao,
    grs,
    grs_power,
    huberman_kandel,
    kan_zhou_f1,
    kan_zhou_f2,
    kempf_memmel,
    pesaran_cd,
    pesaran_yamagata,
    step_down,
)
from .supervised import OmittedFactorResult, SupervisedPCAResult, omitted_factor_check, supervised_pca
from .three_pass import ThreePassResult, giglio_xiu
from .two_pass import (
    SE_TYPES,
    FourSplitResult,
    LeaveOutResult,
    ResidualFactorResult,
    TwoPassResult,
    csrt,
    fama_macbeth,
    four_split,
    leave_out,
    residual_factor_check,
    rsquared_value_test,
    traded_premia_test,
)

# One source for the version: pyproject.toml, read from the installed package metadata.
__version__ = _metadata.version("aptests")

__all__ = [
    "SE_TYPES",
    "AdviceResult",
    "AlphaResult",
    "BayesAlphaResult",
    "BetaTests",
    "BryzgalovaHuangJulliardResult",
    "CharacteristicPremiaResult",
    "DataCheckResult",
    "DeflatedSharpeResult",
    "Evaluation",
    "FactorSelectionResult",
    "FengGiglioXiuResult",
    "FourSplitResult",
    "GiglioLiaoXiuResult",
    "HJResult",
    "HarveyLiuResult",
    "KozakNagelSantoshResult",
    "LeaveOutResult",
    "ModelComparisonResult",
    "ModelConfidenceSetResult",
    "OmittedFactorResult",
    "OutOfSampleResult",
    "PowerEnhancementResult",
    "PremiaIntervalResult",
    "Recommendation",
    "ResidualFactorResult",
    "RomanoWolfResult",
    "SDFResult",
    "SharpeResult",
    "SupervisedPCAResult",
    "TestResult",
    "ThreePassResult",
    "TwoPassResult",
    "adjust_pvalues",
    "advise",
    "align",
    "alphas",
    "bayes_alpha_test",
    "beta_test",
    "bryzgalova_huang_julliard",
    "characteristic_portfolios",
    "characteristic_premia",
    "check_data",
    "compare_models",
    "csrt",
    "deflated_sharpe",
    "evaluate",
    "fama_macbeth",
    "fan_liao_yao",
    "feng_giglio_xiu",
    "four_split",
    "giglio_liao_xiu",
    "giglio_xiu",
    "grs",
    "grs_power",
    "harvey_liu",
    "hj_distance",
    "hj_distance_test",
    "hj_factor_selection",
    "huberman_kandel",
    "kan_zhou_f1",
    "kan_zhou_f2",
    "kempf_memmel",
    "kozak_nagel_santosh",
    "leave_out",
    "model_confidence_set",
    "monotonicity_test",
    "omitted_factor_check",
    "out_of_sample",
    "pesaran_cd",
    "pesaran_yamagata",
    "premia_confidence_set",
    "premia_interval",
    "premia_test",
    "rank_test",
    "read_returns",
    "residual_factor_check",
    "romano_wolf",
    "rsquared_test",
    "rsquared_value_test",
    "sdf_gmm",
    "sharpe_model_test",
    "sharpe_ratio",
    "sharpe_test",
    "sort_portfolios",
    "step_down",
    "supervised_pca",
    "tests_frame",
    "traded_premia_test",
    "weighted_chi2_sf",
]


def __dir__() -> list[str]:  # without the submodules, as completion with Tab shows it
    return __all__
