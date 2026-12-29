# Figures

Three results draw a diagnostic figure with `.plot()`. Each needs matplotlib (`pip install aptests[plot]`), draws in black and white with serif text and no title (the caption belongs to the paper), and returns the matplotlib `Axes`, so it can be adjusted or saved. Pass `ax=` to draw into an existing figure.

| Method | Figure |
| :--- | :--- |
| `TwoPassResult.plot()` | realised against fitted mean returns, one point per test asset, with the 45-degree line |
| `AlphaResult.plot(kind=None, confidence_level=0.95)` | each asset's alpha with its confidence interval |
| `SDFResult.plot()` | each asset's pricing error from `sdf_gmm` |

```python
import matplotlib

matplotlib.use("Agg")  # no window; only needed on a machine without a display
import matplotlib.pyplot as plt
import numpy as np
import aptests as apt

rng = np.random.default_rng(6)
factors = 0.006 + 0.045 * rng.standard_normal((600, 2))
assets = 0.003 + factors @ rng.uniform(0.5, 1.5, (2, 10)) + 0.03 * rng.standard_normal((600, 10))

fig, (left, right) = plt.subplots(1, 2, figsize=(9, 4))
apt.fama_macbeth(assets, factors).plot(ax=left)
apt.alphas(assets, factors).plot(ax=right, kind="robust")
fig.tight_layout()
# fig.savefig("diagnostics.pdf")
plt.close(fig)
```

It draws:

![Left: realised against fitted mean returns of ten assets with the 45-degree line. Right: the alpha of each asset with its 95% confidence interval.](../images/diagnostics.svg){ .chart }

The HTML report of `evaluate` draws its own figure of realised against fitted mean returns and does not need matplotlib.
