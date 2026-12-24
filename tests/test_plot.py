"""Diagnostic figures: their structure, in black and white, on new or given axes."""

from __future__ import annotations

import numpy as np
import pytest

import aptests as apt

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")

RNG = np.random.default_rng(0)
F = 0.005 + 0.04 * RNG.standard_normal((240, 2))
R = 0.002 + F @ RNG.uniform(0.5, 1.5, (2, 6)) + 0.02 * RNG.standard_normal((240, 6))


def _colours(ax: object) -> set[tuple[float, ...]]:
    from matplotlib.colors import to_rgba

    out = set()
    for line in ax.get_lines():  # type: ignore[attr-defined]
        out.add(to_rgba(line.get_color()))
    for coll in ax.collections:  # type: ignore[attr-defined]
        out.update(tuple(c) for c in coll.get_edgecolor())
    return out


def test_two_pass_plot_shows_realised_against_fitted_mean_returns() -> None:
    res = apt.fama_macbeth(R, F)
    ax = res.plot()
    points = ax.collections[0].get_offsets()
    np.testing.assert_allclose(points[:, 1], R.mean(axis=0))
    np.testing.assert_allclose(points[:, 1] - points[:, 0], res.pricing_errors)
    assert ax.get_xlabel() == "Fitted mean return" and ax.get_title() == ""
    assert _colours(ax) <= {(0.0, 0.0, 0.0, 1.0)}
    noint = apt.fama_macbeth(R, F, intercept=False).plot()
    np.testing.assert_allclose(noint.collections[0].get_offsets()[:, 1], R.mean(axis=0))
    plt.close("all")


def test_alpha_and_sdf_plots_have_one_row_per_asset_on_a_given_axes() -> None:
    _, axes = plt.subplots(1, 2)
    a = apt.alphas(R, F)
    ax = a.plot(ax=axes[0], kind="robust", confidence_level=0.9)
    assert ax is axes[0]
    assert [t.get_text() for t in ax.get_yticklabels()] == a.names
    np.testing.assert_allclose(ax.get_lines()[-1].get_xdata(), a.alphas)
    s = apt.sdf_gmm(R, F)
    ax = s.plot(ax=axes[1])
    np.testing.assert_allclose(ax.get_lines()[-1].get_xdata(), s.pricing_errors)
    assert ax.get_xlabel() == "Pricing error"
    plt.close("all")


def test_figures_have_no_top_or_right_spines_even_on_a_given_axes() -> None:
    _, ax = plt.subplots()
    apt.fama_macbeth(R, F).plot(ax=ax)
    assert not ax.spines["top"].get_visible() and not ax.spines["right"].get_visible()
    plt.close("all")


def test_the_bars_of_the_alpha_plot_are_the_confidence_intervals() -> None:
    res = apt.alphas(R, F)
    bars = np.array([s[:, 0] for s in res.plot().collections[0].get_segments()])
    np.testing.assert_allclose(bars, res.conf_int(), rtol=1e-10)


@pytest.mark.parametrize(("n", "length"), [(1, 30), (6, 30), (6, 90)])
def test_new_figures_hold_long_names_and_axis_labels(n, length) -> None:
    names = ["n" * length + str(i) for i in range(n)]
    res = apt.alphas(pytest.importorskip("pandas").DataFrame(R[:, :n], columns=names), F)
    for ax in (res.plot(), apt.fama_macbeth(R, F).plot()):
        ax.figure.canvas.draw()
        inside, drawn = ax.figure.bbox, ax.get_tightbbox()
        assert inside.x0 <= drawn.x0 and inside.y0 <= drawn.y0 and drawn.x1 <= inside.x1 + 1
    plt.close("all")


def test_marks_can_be_seen_in_a_dark_style() -> None:
    with plt.style.context("dark_background"):
        assert _colours(apt.fama_macbeth(R, F).plot()) == {(1.0, 1.0, 1.0, 1.0)}
        zero, *_, points = apt.alphas(R, F).plot().get_lines()
        assert zero.get_color() == points.get_color() == "white"
    plt.close("all")
