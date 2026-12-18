"""Sanity checks for the core step.  Run:  python -m pytest tests/"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from residualize import style_residualize  # noqa: E402
from toy_data import deviation_rate, make_cache  # noqa: E402


def _run(c, **kw):
    return style_residualize(c["l_T"], c["l_R"], c["token"], c["t"],
                             c["length"], c["prompt_id"], **kw)


def test_no_self_fitting():
    """Changing one rollout's teacher scores must not change ITS OWN b_hat
    (cross-fitting: its lookups come only from other folds)."""
    c = make_cache(n_prompts=60, seed=1)
    base = _run(c)["b_hat"]
    mine = c["prompt_id"] == 7
    c2 = dict(c, l_T=c["l_T"] + np.where(mine, 5.0, 0.0))
    assert np.allclose(_run(c2)["b_hat"][mine], base[mine])


def test_in_sample_does_self_fit():
    """The in-sample ablation does let a rollout influence its own estimate."""
    c = make_cache(n_prompts=60, seed=1)
    base = _run(c, cross_fit=False)["b_hat"]
    mine = c["prompt_id"] == 7
    c2 = dict(c, l_T=c["l_T"] + np.where(mine, 5.0, 0.0))
    assert not np.allclose(_run(c2, cross_fit=False)["b_hat"][mine], base[mine])


def test_constant_shift_is_removed():
    """A teacher that is uniformly harsher by c nats is pure 'recurring'
    disagreement: d_star should not change."""
    c = make_cache(n_prompts=60, seed=2)
    a = _run(c)["d_star"]
    b = _run(dict(c, l_T=c["l_T"] - 2.0))["d_star"]
    assert np.allclose(a, b)


def test_no_style_means_small_correction():
    c = make_cache(n_prompts=150, style_strength=0.0, seed=3)
    out = _run(c)
    assert np.abs(out["b_hat"]).mean() < 0.15


def test_residualization_reduces_deviation():
    c = make_cache(n_prompts=150, seed=4)
    out = _run(c)
    assert deviation_rate(out["d_star"], c["true_signal"]) < \
        0.6 * deviation_rate(out["d"], c["true_signal"])
