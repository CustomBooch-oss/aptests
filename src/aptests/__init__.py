"""aptests: asset-pricing tests in Python.

Spanning and alpha tests (GRS, Kan-Zhou, Huberman-Kandel, Kempf-Memmel, Pesaran-Yamagata),
two-pass cross-sectional regressions with Shanken and misspecification-robust standard errors, and
the Hansen-Jagannathan distance with the Jagannathan-Wang test, and the Barillas-Shanken Bayesian
alpha test.
"""

from ._common import TestResult
from .bayes import BayesAlphaResult, bayes_alpha_test
from .sdf import HJResult, hj_distance, weighted_chi2_sf
from .spanning import (
    grs,
    huberman_kandel,
    kan_zhou_f1,
    kan_zhou_f2,
    kempf_memmel,
    pesaran_yamagata,
    step_down,
)
from .two_pass import TwoPassResult, fama_macbeth

__version__ = "0.1.1"

__all__ = [
    "BayesAlphaResult",
    "HJResult",
    "TestResult",
    "TwoPassResult",
    "bayes_alpha_test",
    "fama_macbeth",
    "grs",
    "hj_distance",
    "huberman_kandel",
    "kan_zhou_f1",
    "kan_zhou_f2",
    "kempf_memmel",
    "pesaran_yamagata",
    "step_down",
    "weighted_chi2_sf",
]
