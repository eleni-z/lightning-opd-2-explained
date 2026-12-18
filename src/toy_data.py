"""
A toy "cache" of OPD rollouts where we KNOW the truth.

Real experiments need GPUs and two large models. Here we fake the cache so the
mechanism can be inspected: every token's raw disagreement is built as

    d = true_signal + style_strength * style_bias(token, position) + noise

    (noise ~ N(0, 0.35) is the teacher's unpredictable, token-by-token variation.)

    true_signal  what a teacher-consistent grader would say (Fig. 3's
                 "diagnostic reference signal"): about 0 on fine tokens and
                 strongly negative (-3) on planted reasoning mistakes.
    style_bias   the cross-teacher grader's taste: it dislikes some discourse
                 words ("Wait,", "Alternatively,", ...), likes others
                 ("However,"), and dislikes long derivations (late tokens).
                 It repeats in every response, so it is *predictable*.

Optionally, `recurring_error=True` plants a reasoning mistake that also repeats
in every response (the word "clearly" placed before an unjustified step). That
is the case the method's predictability assumption gets wrong; it's the
discussion question.
"""

from __future__ import annotations

import numpy as np

# Hidden taste of the cross-teacher (nats). Negative = teacher dislikes it.
STYLE_BIAS = {
    "Wait,": -1.8, "Alternatively,": -2.2, "Hmm,": -1.6, "But": -1.2,
    "Let": -0.6, "me": -0.9, "think.": -2.0, "again.": -1.5, "Actually,": -1.3,
    "Since": -1.0, "perhaps": -1.1, "Okay,": -0.8, "However,": +1.0, "So": +0.4,
}
LATE_PENALTY = -0.8          # extra bias on tokens in the last 30% of a response

STYLE_FRAGMENTS = ["Wait,", "Alternatively,", "Hmm,", "But", "Let me think.",
                   "Let me check again.", "Actually,", "Since", "perhaps",
                   "Okay,", "However,", "So"]
CONTENT_TEMPLATES = [
    "the area is {a} square units.", "x = {a} so y = {b}.",
    "{a} + {b} = {c}.", "the slope is {a}/{b}.", "the base is {a} and height {b}.",
    "the total displacement is {a} miles.", "multiply {a} by {b} to get {c}.",
    "the remainder is {a} when divided by {b}.", "the angle is {a} degrees.",
]


def _response(rng, error_rate, recurring_error):
    """One rollout as a list of (word, is_error) pairs."""
    out = []
    for _ in range(rng.integers(6, 14)):                     # sentences
        if rng.random() < 0.55:                              # a style fragment
            for w in rng.choice(STYLE_FRAGMENTS).split():
                out.append((w, False))
        if recurring_error and rng.random() < 0.35:          # systematic bad habit
            out.append(("clearly", True))
        a, b = int(rng.integers(2, 60)), int(rng.integers(2, 60))
        sent = rng.choice(CONTENT_TEMPLATES).format(a=a, b=b, c=a + b).split()
        wrong = rng.random() < error_rate                    # plant a math mistake
        num_idx = [k for k, w in enumerate(sent) if w.strip(".").replace("/", "").isdigit()]
        bad = num_idx[-1] if (wrong and num_idx) else -1
        for k, w in enumerate(sent):
            if k == bad:                                     # corrupt the number
                w = str(int(rng.integers(61, 999))) + ("." if w.endswith(".") else "")
            out.append((w, k == bad))
    return out


def make_cache(n_prompts=200, style_strength=1.0, error_rate=0.12,
               recurring_error=False, seed=0):
    """Return a dict of flat per-token arrays plus ground truth."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n_prompts):
        resp = _response(rng, error_rate, recurring_error)
        L = len(resp)
        for t, (word, is_err) in enumerate(resp):
            is_style = word in STYLE_BIAS
            # Reference log-prob: the SFT model wrote this text in its own voice,
            # so style words are very natural to it; numbers are less so.
            l_R = -abs(rng.normal(0.15, 0.1)) if is_style else -abs(rng.normal(1.2, 0.9))
            true_sig = (-2.5 if word == "clearly" else -3.0) if is_err else rng.normal(0, 0.3)
            style = STYLE_BIAS.get(word, 0.0) + (LATE_PENALTY if t >= 0.7 * L else 0.0)
            d = true_sig + style_strength * style + rng.normal(0, 0.35)
            rows.append((i, t, L, word, l_R, l_R + d, true_sig, is_err))
    cols = list(zip(*rows))
    vocab = {w: k for k, w in enumerate(sorted(set(cols[3])))}
    return dict(
        prompt_id=np.array(cols[0]), t=np.array(cols[1]), length=np.array(cols[2]),
        word=np.array(cols[3], dtype=object),
        token=np.array([vocab[w] for w in cols[3]]),
        l_R=np.array(cols[4]), l_T=np.array(cols[5]),
        true_signal=np.array(cols[6]), is_error=np.array(cols[7], dtype=bool),
    )


# ---------------------------------------------------------------- metrics
def deviation_rate(signal, true_signal, tau=1.0):
    """Fig. 3: share of tokens whose signal is > tau nats from the consistent-teacher signal."""
    return float(np.mean(np.abs(signal - true_signal) > tau))


def flag_precision(signal, is_error, thresh=-1.0):
    """Of all tokens the grader clearly objects to (signal < thresh), the share
    that are real mistakes. Low = useful corrections are drowned in style flags."""
    flagged = signal < thresh
    return float(np.mean(is_error[flagged])) if flagged.any() else float("nan")


def signal_kept(signal, true_signal, mask):
    """How much of the real correction survives on the masked tokens
    (1.0 = all of it, 0.0 = erased). Exposes self-fitting and the
    recurring-error failure case."""
    return float(np.mean(signal[mask]) / np.mean(true_signal[mask])) if mask.any() else float("nan")


def false_alarm_rate(signal, is_error, thresh=-1.0):
    """Share of fine tokens the student is wrongly told to change."""
    return float(np.mean(signal[~is_error] < thresh))
