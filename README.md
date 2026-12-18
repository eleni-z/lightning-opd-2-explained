# Lightning OPD 2.0, explained

**Which red marks are real mistakes?** A learning resource for
*Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models*
(Wu, Han & Cai, NVIDIA, 2026, [arXiv:2607.28449](https://arxiv.org/abs/2607.28449)).

> **Interactive sandbox:** **https://eleni-z.github.io/lightning-opd-2-explained/**
> (source: [`docs/index.html`](docs/index.html)).
> It runs entirely in the browser and works on phones.

Read this page top to bottom. Each section builds on the one before it.

| Section | What you'll get |
|---|---|
| [1. The idea in one paragraph](#1-the-idea-in-one-paragraph) | The whole paper, short |
| [2. Background you need](#2-background-you-need) | Tokens, log-probs, SFT, distillation, OPD |
| [3. The problem](#3-the-problem-teacher-consistency) | Why a stronger teacher can fail |
| [4. The contribution](#4-the-contribution) | What's new vs. earlier work |
| [5. How it works](#5-how-it-works) | Diagram, equations, worked example, pseudocode, code |
| [6. Connection to transformers](#6-connection-to-the-transformer) | Where every number comes from |
| [7. Results](#7-results) | What the paper shows |
| [8. Critique](#8-critique-and-open-questions) | What the evidence does and doesn't support |
| [9. Interactive sandbox](#9-the-interactive-sandbox) | A guided activity |
| [10. Discussion question](#10-discussion-question) | Think, then reveal |
| [11. Run it yourself](#11-run-the-code) | Reference implementation and toy experiment |
| [12. References](#12-references) | Where to learn more |

---

## 1. The idea in one paragraph

On-policy distillation (OPD) trains a small *student* model by letting a big *teacher* model grade
every token the student writes. It works best when the teacher is the **same model that wrote the
student's training examples**. When it's a different model, the teacher also marks the student's
*writing style* ("Alternatively," "Let me think," "Wait,"), and those marks drown out the
corrections that matter. Lightning OPD 2.0's insight is that **style marks are predictable**: the
same words get the same marks across hundreds of unrelated answers, while real reasoning errors
depend on the specific problem. So it estimates the predictable part of the teacher's disagreement
from *other* answers and subtracts it before training. This lets you choose your training-data
source and your distillation teacher independently.

---

## 2. Background you need

| Term | Plain meaning |
|---|---|
| **Token** | A word or word-piece. Language models write one token at a time. |
| **Log-probability** ℓ | log of the probability a model assigns to a token, given everything before it. Near 0 means "very natural to me"; very negative means "I'd never write that". |
| **SFT (supervised fine-tuning)** | Training a model to imitate worked examples (*demonstrations*). The result here is the **SFT reference** π<sub>R</sub>: our starting student. |
| **SFT data generator** π<sub>G</sub> | The model that wrote those demonstrations. The student inherits its *voice*. |
| **Distillation** | A big teacher model trains a smaller student to imitate it. |
| **On-policy** | The student generates its own answers (*rollouts*) and the teacher grades **those**, instead of the student copying the teacher's answers. |
| **OPD teacher** π<sub>T</sub> | The model that grades the rollouts token by token. |
| **Lightning OPD** | The authors' earlier, cheap version of OPD: generate rollouts and teacher scores **once**, cache them, and train from the cache (no live teacher). |
| **Nat** | The unit of a natural-log difference. A disagreement of 1 nat means one model finds the token *e* ≈ 2.7× likelier than the other does. |

**Why on-policy distillation?** Reinforcement learning on reasoning tasks gives one reward per
answer (right or wrong). OPD gives a signal for **every token**, which is denser, more stable and
cheaper ([Agarwal et al., 2024](#12-references); [Lu & Thinking Machines Lab, 2025](#12-references)).

---

## 3. The problem: teacher consistency

![Figure 1](figures/paper/Figure1_main_results.png)

Lightning OPD found that OPD needs **teacher consistency**: the grader π<sub>T</sub> must be the
same model as the data generator π<sub>G</sub>. In practice this often fails:

* SFT data often has **mixed or unknown provenance** (many public reasoning datasets do).
* Regenerating the data with every candidate teacher and redoing SFT is **expensive**.
* The best model to *write examples* may not be the best model to *grade*.

The paper calls the mismatched case **cross-teacher OPD**. In it, a stronger teacher can do
little. In Figure 1, plain Lightning OPD moves the Klear-8B student's math average from
**73.6 to 73.6**.

**Why it fails.** The teacher–reference disagreement on a token,

$$d_{it} = \ell^T_{it} - \ell^R_{it},$$

mixes two very different things:

* **Reasoning disagreement**: "this step is wrong." This is useful, and problem-specific.
* **Style disagreement**: "I would have said *However* instead of *But*." This is not useful,
  and it **recurs in every answer**, so its penalties pile up and swamp the useful signal.

Standard OPD can't tell the two apart.

---

## 4. The contribution

| | What it did | Limitation |
|---|---|---|
| Knowledge distillation (Hinton et al., 2015) | Student matches the teacher's output distribution | Off-policy: the student never practices on its own mistakes |
| On-policy distillation (Agarwal et al., 2024; Lu, 2025) | Teacher grades the student's own rollouts token by token | Needs a live teacher during training |
| **Lightning OPD** (Wu et al., 2026) | Caches rollouts and teacher scores once; trains offline | Needs **teacher consistency** |
| IW-OPD / TA-OPD (2026) | Reweight or select tokens (position bias, "teachability") | Don't target the style mismatch; little gain cross-teacher |
| **Lightning OPD 2.0** (this paper) | Estimates the *recurring* part of the disagreement and subtracts it | Removes the consistency requirement |

The paper's three claims:
1. It names the **cross-teacher** setting and shows that naive OPD degrades in it.
2. It identifies a **recurring, predictable component** of teacher–reference disagreement tied to style.
3. It removes that component with **cross-fitted token and context lookup tables**, which consistently improves on Lightning OPD.

---

## 5. How it works

![Figure 2](figures/paper/Figure2_method_overview.png)

```mermaid
flowchart LR
    A[Prompts] --> B[SFT reference π_R<br/>writes one rollout per prompt]
    B --> C[Score every token<br/>ℓ^R by π_R, ℓ^T by teacher π_T]
    C --> D["Raw disagreement<br/>d = ℓ^T − ℓ^R"]
    D --> E[Split rollouts into K folds]
    E --> F["For fold k: build lookup tables<br/>from the other K−1 folds"]
    F --> G["b̂ = ½ m_tok + ½ m_ctx"]
    G --> H["d* = d − b̂"]
    H --> I[Usual Lightning OPD update<br/>with d* in place of d]
```

### Step 1: Decompose the disagreement (Eq. 5)

$$d_{it} = \underbrace{b(z_{it})}_{\text{recurring: a proxy for style}} + \underbrace{v_{it}}_{\text{context-specific: kept}}$$

The authors stress that this is an **operational** split, not a claim that every predictable
effect is style.

### Step 2: Coordinates the recurring part can depend on (Eq. 6)

* **Token identity** $z^{tok}_{it} = y_{it}$ captures word preferences ("Alternatively,").
* **Coarse context** $z^{ctx}_{it} = (p_{it}, r_{it})$:
  * a position bin $p_{it} = \lfloor B_{pos}\,(t-1)/L_i \rfloor$, i.e. where in the answer the token sits
  * a surprisal bin $r_{it} = \min\{B_{ref}-1, \lfloor B_{ref}\,\xi_{it}/\xi_{max}\rfloor\}$ with $\xi_{it} = -\ell^R_{it}$, i.e. how surprising the token was to the reference

The full prefix would be too specific: it never repeats, and it would soak up real reasoning
signal. Two separate tables, rather than one combined table, avoid splitting the data into tiny groups.

### Step 3: Cross-fitted lookup tables (Eq. 7)

Rollouts are split into K folds (K = 5 in the paper), keeping each prompt's rollouts together.
For a token in fold k, both tables are built **only from the other K − 1 folds**:

$$\hat b_{it} = \tfrac12\, m^{(-k)}_{tok}(z^{tok}_{it}) + \tfrac12\, m^{(-k)}_{ctx}(z^{ctx}_{it})$$

Each table is a mean of d within its group. Each **response** gets equal total weight, so long
answers don't dominate. Rare groups are smoothed toward the global mean, and unseen groups use
the global mean.

**Why cross-fit?** If a rollout helped build its own table, a rare token with a big real error
would partly "predict itself", and the method would subtract the correction it was meant to keep.
This is the standard sample-splitting trick from double machine learning
([Chernozhukov et al., 2018](#12-references)).

### Step 4: Residualize and train (Eq. 9–11)

$$d^*_{it} = d_{it} - \hat b_{it}, \qquad A^{res}_{it}(\theta) = \ell^T_{it} - \hat b_{it} - \log\pi_\theta(y_{it}\mid h_{it})$$

$$J_{res}(\theta) = \mathbb E\Big[\textstyle\sum_t A^{res}_{it}(\theta)\Big]$$

The advantage is treated as a fixed number (no gradient flows through it), exactly as in
Lightning OPD. Equivalently, the method replaces the teacher score $\ell^T$ with a
**fixed corrected score** $\tilde\ell^T = \ell^T - \hat b$, computed once before training.
At initialization ($\pi_\theta = \pi_R$) the advantage is exactly $d^*$.

### Worked example (illustrative numbers)

| Token | d (raw) | m<sub>tok</sub> | m<sub>ctx</sub> | b̂ | d* = d − b̂ | Outcome |
|---|---|---|---|---|---|---|
| "Alternatively," (style) | −2.6 | −2.3 (penalized everywhere) | −1.1 | −1.7 | **−0.9** | Mark mostly removed |
| "431." (a wrong number) | −3.2 | −0.3 (never seen elsewhere → global mean) | −0.4 | −0.35 | **−2.85** | Correction kept |

Click any token in the [sandbox](#9-the-interactive-sandbox) to see this calculation with live numbers.

### Pseudocode

Formal version with notation: [`pseudocode.md`](pseudocode.md). Runnable version:
[`src/residualize.py`](src/residualize.py) (≈80 lines, NumPy only).

```text
Algorithm: Lightning OPD 2.0 (cross-fitted style residualization)
Input: SFT reference π_R, teacher π_T, prompts {q_i}, folds K
1  for each prompt q_i: sample one rollout x_i ~ π_R(·|q_i); cache ℓ^R_it, ℓ^T_it for every token
2  d_it ← ℓ^T_it − ℓ^R_it ;  p_it, r_it ← position bin, surprisal bin
3  assign prompts to K folds
4  for k = 1..K:
5      fit smoothed, response-balanced mean tables m_tok, m_ctx on folds ≠ k
6      for tokens in fold k:  b̂_it ← ½ m_tok(y_it) + ½ m_ctx(p_it, r_it)
7  ℓ̃^T_it ← ℓ^T_it − b̂_it            # fixed for all of training
8  π_θ ← π_R
9  repeat for each training step:
10     A_it ← ℓ̃^T_it − log π_θ(y_it | h_it)     (no gradient through A)
11     update θ with the Lightning OPD PPO-style surrogate on A
```

**Details the paper does not report**, chosen by us in the code: the number of position bins B<sub>pos</sub> (8),
surprisal bins B<sub>ref</sub> (8), the surprisal cap ξ<sub>max</sub> (10 nats), and the smoothing formula and strength
(λ = 5 "phantom tokens" at the global mean).

---

## 6. Connection to the transformer

```mermaid
flowchart LR
    P["prefix h_it<br/>(prompt + tokens so far)"] --> TR["Reference transformer π_R<br/>(causal self-attention stack)"]
    P --> TT["Teacher transformer π_T"]
    TR --> HR["LM head → log-softmax<br/>pick realized token y_it"] --> LR["ℓ^R_it"]
    TT --> HT["LM head → log-softmax<br/>pick realized token y_it"] --> LT["ℓ^T_it"]
    LR --> D["d = ℓ^T − ℓ^R"]
    LT --> D
```

* **Every number is a transformer output.** ℓ<sup>R</sup> and ℓ<sup>T</sup> are the log-softmax
  values at each model's language-modelling head for the token that was actually written. Because
  attention is causal, each one depends only on the prefix h<sub>it</sub>. One forward pass per model
  scores the whole rollout in parallel. That's why caching all scores up front (Lightning OPD) is cheap.
* **The tokenizers must match.** d compares the two models token by token, so they need the same
  vocabulary. All the paper's models are Qwen-family.
* **Style bias comes from next-token prediction itself.** A model trained on one generator's text
  puts high probability on that generator's habits ("Wait,", "Let me think."). The surprisal coordinate
  −ℓ<sup>R</sup> is the same per-token quantity behind perplexity.
* **The training update is a per-token policy gradient** on the student transformer:
  each token's log-prob log π<sub>θ</sub>(y<sub>it</sub>|h<sub>it</sub>) is pushed up or down by its advantage.
  Lightning OPD 2.0 changes only the *advantage*, not the architecture or the loss form. This makes it a
  drop-in change to any OPD pipeline.

**Why this matters for your own work:** whenever you train on one model's judgments of another
model's text (distillation, LLM-as-judge rewards, reward models), part of the signal is the judge's
*taste*. Checking whether a signal is predictable from surface features is a cheap way to find that bias.

---

## 7. Results

**Setup.** The OPD teacher is Qwen3-30B-A3B-Thinking-2507. There are two students (SFT references):
* **Qwen3-4B-SFT**, whose SFT data was written by Qwen3-8B. That provenance is known, so the mismatch is clear.
* **Klear-Reasoner-8B-SFT**, trained on data distilled from DeepSeek-R1-0528. It's a stronger student, with different initialization and different data.

Training data: DAPO-Math-17k (math) and KlearReasoner-CodeSub-15K (code). One cached rollout per prompt,
5 folds, 150 steps, PPO clip 0.2. Evaluation: Pass@1 on AIME 2024/2025 and HMMT Feb 2025
(64 samples per problem), and on LiveCodeBench v5/v6 (8 samples per problem).

![Table 1](figures/paper/Table1_benchmark_results.png)

| Average Pass@1 | SFT | Lightning OPD | IW-OPD | TA-OPD | **2.0** |
|---|---|---|---|---|---|
| Qwen3-4B, math | 48.3 | 48.6 | 48.2 | 45.6 | **51.7** |
| Qwen3-4B, code | 32.6 | 34.3 | 35.5 | 33.1 | **35.7** |
| Klear-8B, math | 73.6 | 73.6 | 73.9 | 73.9 | **74.6** |
| Klear-8B, code | 54.9 | 57.1 | 57.4 | 57.6 | **58.5** |

* 2.0 has the best average in all four cells. Its gains over Lightning OPD are +3.1 / +1.4 (4B)
  and +1.0 / +1.4 (8B).
* It is not the best on every single benchmark: TA-OPD wins Klear AIME 2024 (82.7 vs 82.4), and IW-OPD
  wins 4B LCB v5 (37.2 vs 36.9).
* Headline numbers: **82.4% AIME 2024** and **63.0% LiveCodeBench v5** (Klear-8B start).

**Mechanism evidence.** For the 4B student the "correct" signal is known, because Qwen3-8B generated
its SFT data. The authors measure how many tokens' training signal is more than τ nats from that
teacher-consistent signal:

![Figure 3](figures/paper/Figure3_deviation_threshold.png)

At τ = 1 the share falls from **8.14% to 3.85%** (−52.8%) for Qwen3-4B, and from **7.19% to 2.02%**
(−71.9%) for Klear. The Klear numbers use a proxy reference. The corrected curve is lower at every threshold.

![Figure 4](figures/paper/Figure4_token_examples.png)

Before correction (left), the big deviations sit on discourse words such as *But, Since, However,
Alternatively, think, again*. After correction (right), most of them are gone.

**Ablation (Table 2, AIME24 / HMMT25).** Removing the token lookup, the context lookup, or
cross-fitting each lowers at least one score. The full method has the highest (or tied-highest) point
estimate in every column, but about half of the 12 gaps are under 1 point, and in-sample estimation
ties on 4B HMMT (36.7).

---

## 8. Critique and open questions

### What the evidence supports
* The **diagnosis** is convincing. Figure 1 shows a strong teacher giving almost nothing
  cross-teacher. Figures 3 and 4 show the removed component sits mostly on discourse and style tokens.
* The **gains are consistent in direction**: 2.0 improves on Lightning OPD in all four averaged cells,
  across two different students.
* The method is **cheap and drop-in**: it uses cached numbers, adds no models, and changes only the advantage.

### What it doesn't establish (and what to do about it)
1. **No teacher-consistent upper bound.** The paper never reports OPD with the *consistent* teacher
   (Qwen3-8B for the 4B student), even though that model is already used as a diagnostic.
   Without it, we can't say how much of the cross-teacher gap is closed.
   → *Actionable: run that one baseline.*
2. **Statistical strength.** Each setting looks like a single 150-step run with no error bars. Several
   gains are about 1 point. AIME has only 30 problems; 64 samples per problem reduce sampling noise
   but not run-to-run training variance.
   → *Report 3+ seeds with confidence intervals.*
3. **Figure 3 lacks a simple control.** Subtracting *any* reasonable mean, such as a global mean or a
   per-token mean without cross-fitting, also shrinks large deviations. The ablation tests these
   variants on accuracy but not on the Figure 3 metric. Also, the Klear diagnostic uses a proxy model.
4. **"Predictable" ≠ "style".** A **systematic reasoning error** recurs across rollouts too, and would be
   subtracted. In our toy experiment, a recurring mistake keeps only about 50% of its correction with the
   full method, and about 1% with the token table alone
   ([`figures/toy/results.md`](figures/toy/results.md), §3). This is our discussion question.
5. **The ½ + ½ average is unjustified.** The two tables are fitted separately on the raw signal. If
   taste = word effect + position effect, each table captures only part of the other's effect, and
   halving under-corrects both. In our toy, fitting them *in sequence* (token table, then the
   context table on the remainder) cut the >1-nat deviation rate from 3.3% to 1.1% (and from 12.6% to 4.7%
   at double style strength). *Caveat:* our toy is additive by construction, which favors this fix.
6. **Reproducibility.** Bin counts, surprisal cap and smoothing are not reported, and code was "to be
   released" at publication. Check the repo below for updates.
7. **Scope.** One teacher, Qwen-family tokenizers (required for token alignment), only math and code,
   one cached rollout per prompt. Comparisons are only to other OPD variants at the same budget,
   not to RL post-training such as GRPO.

### Where it's useful
* You have a good **SFT dataset of mixed or unknown origin** and want to distill from a new teacher.
* You want to **upgrade the teacher** without regenerating data and redoing SFT.
* More generally: **any per-token judge signal** (LLM-as-judge, reward models) where the judge's taste
  may leak into the training signal.

### Open questions
* Would conditioning the tables on **answer correctness** (fit only on verified-correct rollouts) protect recurring reasoning errors?
* Does the method work with **online** OPD, where rollouts change during training, so the tables go stale?
* Can it handle teachers with **different tokenizers**?

---

## 9. The interactive sandbox

Open **https://eleni-z.github.io/lightning-opd-2-explained/** (or [`docs/index.html`](docs/index.html) locally). It simulates a cache of
graded rollouts where we **know the truth**:
`d = true signal + style strength × (word taste + late-position penalty) + noise`.

**Guided activity (about 5 minutes):**
1. **See the problem.** With no correction, style words are red everywhere, and only about 1 in 10 flags is a real mistake.
2. **Turn on the fix.** Style marks fade; the underlined real mistakes stay. Click a token to see d − b̂ worked out.
3. **Break cross-fitting.** Turn on in-sample estimation with no smoothing. About half of each real
   correction is now subtracted, because rare tokens predict themselves.
4. **A pickier teacher.** Double the style taste. The correction helps but under-corrects (critique point 5).
5. **Discussion question.** Turn on the recurring mistake and watch the "clearly" row in the token-lookup chart.

**Controls:** style strength, cache size, token and context lookups, cross-fitting, folds K, smoothing λ,
and the recurring-mistake switch. **Outputs:** colored token view, worked calculation, four metrics,
a live version of Figure 3, and the learned token table vs. the true taste.

---

## 10. Discussion question

> The student has a bad habit: across many different problems, it writes **"clearly"** right before a
> step it hasn't justified. A teacher-consistent grader objects every time. **What does Lightning OPD 2.0
> do with that correction, and how would you change the method to protect it?**

Take a minute before opening the answer.

<details>
<summary>Answer</summary>

The correction gets **partly erased**. The disagreement on "clearly" recurs across rollouts, so the
token lookup learns it, and the method treats exactly that as style. With both lookups, about half
the correction is subtracted (the token half). With the token lookup alone, almost all of it is.

The lesson: *predictable* is only a proxy for *style*, and it fails for systematic reasoning errors.

Possible fixes:
* Fit the lookup tables **only on rollouts that reached a verified-correct answer**. Recurring
  disagreement there really is taste.
* **Cap** how much b̂ may subtract.
* Exempt tokens that a **verifier or process reward model** links to wrong steps.
</details>

---

## 11. Run the code

```bash
pip install numpy matplotlib pytest
python -m pytest tests/            # 5 checks, incl. "a rollout never influences its own estimate"
python src/run_toy_experiment.py   # writes figures/toy/threshold_curve.png and figures/toy/results.md
```

| File | What it is |
|---|---|
| `src/residualize.py` | Reference implementation of the core step (Eq. 4–10), documented line by line |
| `src/toy_data.py` | Simulated cache with known ground truth, plus metrics |
| `src/run_toy_experiment.py` | Ablations (mirrors Table 2), self-fitting test, recurring-mistake case, sequential-fit extension |
| `tests/test_residualize.py` | Sanity checks |
| `docs/index.html` | Interactive sandbox (same model, in JavaScript) |
| `figures/paper/` | Figures cropped from the paper |
| `figures/toy/` | Our generated figure and results tables |

To use the function on real data: score each cached rollout with both models, then pass the
flat per-token arrays (`l_T, l_R, token, t, length, prompt_id`) to `style_residualize`, and use
`l_T_eff` in place of the teacher score in your OPD loss.

![Toy threshold curve](figures/toy/threshold_curve.png)

---

## 12. References

* **Wu, Y., Han, S., & Cai, H. (2026).** *Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models.* NVIDIA. arXiv:2607.28449. Code: https://github.com/jet-ai-projects/Lightning-OPD. *The paper this repository explains.*
* **Wu, Y., Han, S., & Cai, H. (2026).** *Lightning OPD: Efficient post-training for large reasoning models with offline on-policy distillation.* arXiv:2604.13010. *The direct predecessor: introduces the cached, offline OPD that 2.0 modifies and the "teacher consistency" finding.*
* **Agarwal, R., et al. (2024).** *On-policy distillation of language models: Learning from self-generated mistakes.* ICLR 2024. *The standard formulation of on-policy distillation; read it to see why grading the student's own outputs beats copying the teacher's.*
* **Lu, K., & Thinking Machines Lab (2025).** *On-Policy Distillation.* Connectionism blog. https://thinkingmachines.ai/blog/on-policy-distillation. *The most readable introduction to OPD, with intuition for dense per-token rewards vs. RL.*
* **Hinton, G., Vinyals, O., & Dean, J. (2015).** *Distilling the knowledge in a neural network.* NIPS Deep Learning Workshop. *Where knowledge distillation starts.*
* **Chernozhukov, V., et al. (2018).** *Double/debiased machine learning for treatment and structural parameters.* The Econometrics Journal 21(1). *The origin of the cross-fitting (sample-splitting) idea the paper borrows to avoid self-fitting.*
* **Karpathy, A. (2023).** *Let's build GPT: from scratch, in code, spelled out.* YouTube. https://www.youtube.com/watch?v=kCc8FmEb1nY. *A refresher on how a transformer produces next-token log-probabilities, the raw material of every equation here.*
