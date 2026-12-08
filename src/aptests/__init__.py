"""aptests: asset-pricing tests in Python.

Spanning and alpha tests (GRS, Kan-Zhou, Huberman-Kandel, Kempf-Memmel, Pesaran-Yamagata),
two-pass cross-sectional regressions with Shanken and misspecification-robust standard errors, and
the Hansen-Jagannathan distance with the Jagannathan-Wang test.
"""

from ._common import TestResult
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

__version__ = "0.1.0"

__all__ = [
    "HJResult",
    "TestResult",
    "TwoPassResult",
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
