# Formal pseudocode: Lightning OPD 2.0

This follows Algorithm 1 of the paper, with the steps it leaves implicit written out.
The runnable version is [`src/residualize.py`](src/residualize.py).

## Notation

| Symbol | Meaning |
|---|---|
| q<sub>i</sub> | i-th training prompt, i = 1..N |
| π<sub>R</sub> | SFT reference policy (the student's starting point) |
| π<sub>T</sub> | OPD teacher, chosen independently of the SFT data generator |
| π<sub>θ</sub> | trainable student, initialized to π<sub>R</sub> |
| x<sub>i</sub> = (y<sub>i1</sub>, …, y<sub>iL<sub>i</sub></sub>) | one cached rollout from π<sub>R</sub> for prompt q<sub>i</sub> |
| h<sub>it</sub> = (q<sub>i</sub>, y<sub>i,&lt;t</sub>) | prefix before token t |
| ℓ<sup>R</sup><sub>it</sub>, ℓ<sup>T</sup><sub>it</sub> | log π<sub>R</sub>(y<sub>it</sub> \| h<sub>it</sub>), log π<sub>T</sub>(y<sub>it</sub> \| h<sub>it</sub>) |
| d<sub>it</sub> | ℓ<sup>T</sup><sub>it</sub> − ℓ<sup>R</sup><sub>it</sub>, raw teacher–reference disagreement |
| ξ<sub>it</sub> | −ℓ<sup>R</sup><sub>it</sub>, reference surprisal |
| p<sub>it</sub>, r<sub>it</sub> | position bin, surprisal bin |
| w<sub>it</sub> | response-balanced weight ∝ 1/L<sub>i</sub> |
| λ | smoothing strength (not specified in the paper; my choice) |
| b̂<sub>it</sub> | estimated recurring (style) disagreement |
| d*<sub>it</sub> | d<sub>it</sub> − b̂<sub>it</sub> |

## Algorithm

```text
Input:  prompts q_1..q_N, π_R, π_T, folds K, bins B_pos, B_ref, cap ξ_max, smoothing λ
Output: trained student π_θ

# ---------- Phase A: build the frozen cache (once) ----------
for i = 1..N:
    x_i ← sample from π_R(· | q_i)
    for t = 1..L_i:                                   # one forward pass per model scores all t
        ℓR[i,t] ← log π_R(y_it | h_it)
        ℓT[i,t] ← log π_T(y_it | h_it)

# ---------- Phase B: cross-fitted style residualization (once) ----------
for all (i,t):
    d[i,t] ← ℓT[i,t] − ℓR[i,t]                                   # Eq. 4
    p[i,t] ← floor(B_pos · (t−1) / L_i)                           # Eq. 6
    r[i,t] ← min(B_ref − 1, floor(B_ref · (−ℓR[i,t]) / ξ_max))     # Eq. 6
    w[i,t] ← c / L_i            # c = mean response length, so an average token weighs ~1

fold(i) ← assign each prompt to one of K folds  (all rollouts of a prompt share a fold)

function SMOOTHED_TABLE(S, key):          # S = set of (i,t) used for fitting
    g ← Σ_{S} w·d / Σ_{S} w                                      # global mean
    for each group value v of key over S:
        G ← {(i,t) ∈ S : key(i,t) = v}
        m[v] ← (Σ_G w·d + λ·g) / (Σ_G w + λ)                     # shrink rare groups
    return m, g

for k = 1..K:
    S_fit  ← {(i,t) : fold(i) ≠ k}
    S_held ← {(i,t) : fold(i) = k}
    m_tok, g ← SMOOTHED_TABLE(S_fit, key = y_it)
    m_ctx, g ← SMOOTHED_TABLE(S_fit, key = (p_it, r_it))
    for (i,t) in S_held:
        a ← m_tok[y_it]       if seen else g                     # unseen → global mean
        b ← m_ctx[(p,r)_it]   if seen else g
        b̂[i,t] ← ½·a + ½·b                                       # Eq. 7

for all (i,t):
    ℓ̃T[i,t] ← ℓT[i,t] − b̂[i,t]          # fixed effective teacher score (Eq. 9–10)

# ---------- Phase C: training (unchanged Lightning OPD) ----------
θ ← parameters of π_R
for step = 1..S_steps:
    sample a minibatch of cached rollouts
    for each token:  A[i,t] ← ℓ̃T[i,t] − log π_θ(y_it | h_it)       # Eq. 10, treated as constant
    loss ← − mean_i [ (1/L_i) Σ_t clipped_ratio_surrogate(θ; A[i,t]) ]   # PPO-style, clip 0.2
    θ ← θ − η ∇_θ loss
return π_θ
```

## Ablation switches (Table 2)

| Variant | Change |
|---|---|
| Lightning OPD | b̂ ← 0 |
| Context only | b̂ ← m_ctx (unit weight) |
| Token only | b̂ ← m_tok (unit weight) |
| In-sample estimation | S_fit ← all tokens, applied to all tokens (no folds) |

## Complexity

Phase A costs two forward passes per rollout, already required by Lightning OPD. Phase B is
K passes of group-by-and-average over the cached tokens: O(K · #tokens), seconds on a CPU for millions
of tokens. Phase C is unchanged. The correction adds essentially no compute.
