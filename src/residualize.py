"""
Cross-fitted style residualization: the core step of Lightning OPD 2.0.

Paper: Wu, Han & Cai (2026), "Lightning OPD 2.0: Mitigating Style Bias in
Cross-Teacher On-Policy Distillation for Large Reasoning Models", arXiv:2607.28449.

The authors' code was not public at the time of writing. This is our own
reference implementation of Sections 3.2-3.4. It reads cached per-token
log-probabilities and returns the corrected disagreement d* = d - b_hat
that replaces the raw disagreement in the OPD update.

Everything is flattened: one array entry per *token* across all cached rollouts.

Notation (matches the paper)
----------------------------
    l_T[n]   log pi_T(y_it | h_it)   teacher's log-prob of the realized token
    l_R[n]   log pi_R(y_it | h_it)   SFT reference's log-prob of the same token
    d[n]     l_T - l_R               raw teacher-reference disagreement  (Eq. 4)
    xi[n]    -l_R                    reference surprisal
    p[n]     position bin            floor(B_pos * (t-1)/L_i)            (Eq. 6)
    r[n]     surprisal bin           min(B_ref-1, floor(B_ref*xi/xi_max)) (Eq. 6)
    b_hat[n] recurring (style) estimate = 1/2 m_tok + 1/2 m_ctx         (Eq. 7)
    d_star   d - b_hat                                                   (Eq. 9)

Hyperparameters the paper does NOT report (B_pos, B_ref, xi_max, smoothing
strength) are exposed as arguments. The defaults are our own choices.
"""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------
# Context coordinates (Eq. 6)
# --------------------------------------------------------------------------
def context_bins(t: np.ndarray, length: np.ndarray, l_R: np.ndarray,
                 B_pos: int = 8, B_ref: int = 8, xi_max: float = 10.0):
    """Coarse context coordinate z_ctx = (p, r) for every token.

    t       0-based position of the token in its response (the paper's t-1)
    length  length L_i of the response the token belongs to
    l_R     reference log-prob of the token (surprisal xi = -l_R)
    """
    p = np.floor(B_pos * t / length).astype(int)            # normalized position bin
    p = np.clip(p, 0, B_pos - 1)
    xi = -l_R                                                # reference surprisal >= 0
    r = np.minimum(B_ref - 1, np.floor(B_ref * xi / xi_max)).astype(int)
    r = np.clip(r, 0, B_ref - 1)
    return p * B_ref + r                                     # one integer id per (p, r) cell


# --------------------------------------------------------------------------
# Smoothed, response-balanced group means (the "lookup tables")
# --------------------------------------------------------------------------
def smoothed_table(keys: np.ndarray, d: np.ndarray, w: np.ndarray, lam: float):
    """Return (table: dict key -> smoothed mean, global_mean).

    Each group's mean is shrunk toward the global mean:
        m[g] = (sum_{n in g} w_n d_n + lam * global) / (sum_{n in g} w_n + lam)
    `w` makes every *response* count equally (w_n proportional to 1/L_i), scaled so
    the average token weighs about 1. `lam` therefore acts like `lam` extra
    "phantom tokens" sitting at the global mean: a word seen 3 times is pulled
    hard toward the mean, while a word seen 300 times keeps its own average.
    The paper says rare groups are smoothed but gives no formula; this is ours.
    """
    g = float(np.sum(w * d) / np.sum(w))
    uniq, inv = np.unique(keys, return_inverse=True)
    num = np.bincount(inv, weights=w * d, minlength=len(uniq))
    den = np.bincount(inv, weights=w, minlength=len(uniq))
    means = (num + lam * g) / (den + lam)
    return dict(zip(uniq.tolist(), means.tolist())), g


def _lookup(table: dict, keys: np.ndarray, default: float) -> np.ndarray:
    """Unseen groups fall back to the global mean of the fitting folds."""
    return np.array([table.get(k, default) for k in keys.tolist()], dtype=float)


# --------------------------------------------------------------------------
# Fold assignment: all rollouts from the same prompt share a fold
# --------------------------------------------------------------------------
def assign_folds(prompt_id: np.ndarray, K: int, seed: int = 0) -> np.ndarray:
    uniq = np.unique(prompt_id)
    perm = np.random.default_rng(seed).permutation(len(uniq))
    fold_of_prompt = dict(zip(uniq.tolist(), (perm % K).tolist()))
    return np.array([fold_of_prompt[p] for p in prompt_id.tolist()])


# --------------------------------------------------------------------------
# The core step
# --------------------------------------------------------------------------
def style_residualize(l_T, l_R, token, t, length, prompt_id, *,
                      K: int = 5, B_pos: int = 8, B_ref: int = 8,
                      xi_max: float = 10.0, lam: float = 5.0,
                      use_token: bool = True, use_context: bool = True,
                      cross_fit: bool = True, seed: int = 0) -> dict:
    """Cross-fitted style residualization (Algorithm 1, lines 1-6).

    Returns a dict with
        d       raw disagreement l_T - l_R
        b_hat   recurring-disagreement (style) estimate
        d_star  residualized disagreement d - b_hat  -> use in place of d
        l_T_eff effective teacher score l_T - b_hat  (fixed for all of training)
        m_tok, m_ctx  the two lookup predictions, for inspection

    use_token / use_context / cross_fit reproduce the ablations in Table 2.
    With only one lookup enabled, it gets unit weight (as in the paper).
    """
    l_T, l_R = np.asarray(l_T, float), np.asarray(l_R, float)
    token, t = np.asarray(token), np.asarray(t)
    length, prompt_id = np.asarray(length), np.asarray(prompt_id)

    d = l_T - l_R                                            # Eq. 4
    ctx = context_bins(t, length, l_R, B_pos, B_ref, xi_max) # Eq. 6
    n_resp = len(np.unique(prompt_id))                       # response-balanced weights,
    w = (len(d) / n_resp) / length                           # mean token weight ~ 1

    if cross_fit:
        fold = assign_folds(prompt_id, K, seed)
        splits = [(fold != k, fold == k) for k in range(K)]  # (fit on, apply to)
    else:                                                    # "in-sample" ablation:
        everything = np.ones_like(d, dtype=bool)             # fit and apply on the
        splits = [(everything, everything)]                  # same data (self-fitting)

    m_tok = np.zeros_like(d)
    m_ctx = np.zeros_like(d)
    for fit, held in splits:
        tok_table, g = smoothed_table(token[fit], d[fit], w[fit], lam)
        ctx_table, _ = smoothed_table(ctx[fit], d[fit], w[fit], lam)
        m_tok[held] = _lookup(tok_table, token[held], g)
        m_ctx[held] = _lookup(ctx_table, ctx[held], g)

    if use_token and use_context:
        b_hat = 0.5 * m_tok + 0.5 * m_ctx                    # Eq. 7
    elif use_token:
        b_hat = m_tok
    elif use_context:
        b_hat = m_ctx
    else:
        b_hat = np.zeros_like(d)                             # plain Lightning OPD

    d_star = d - b_hat                                       # Eq. 9
    return dict(d=d, b_hat=b_hat, d_star=d_star, l_T_eff=l_T - b_hat,
                m_tok=m_tok, m_ctx=m_ctx)


# --------------------------------------------------------------------------
# How the result is used in training (Eq. 10-11), for reference
# --------------------------------------------------------------------------
def residualized_advantage(l_T_eff, logp_student):
    """Per-token advantage A_res = l_T_eff - log pi_theta(y_it | h_it)   (Eq. 10).

    Treated as a fixed scalar (no gradient through it), exactly like Lightning
    OPD. The policy-gradient loss for a response i is then
        loss_i = -(1/L_i) * sum_t A_res[t] * log pi_theta(y_it | h_it)
    (in practice wrapped in a PPO-style clipped surrogate, clip range 0.2).
    At initialization pi_theta = pi_R, so A_res = d_star.
    """
    return np.asarray(l_T_eff) - np.asarray(logp_student)
