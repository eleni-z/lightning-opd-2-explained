# Explaining Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models

A learning resource for
*Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models*
(Wu, Han & Cai, NVIDIA, 2026, [arXiv:2607.28449](https://arxiv.org/abs/2607.28449)).

> **Interactive experience:** **https://eleni-z.github.io/lightning-opd-2-explained/**

| Section | Content |
|---|---|
| [1. Introduction](#1-introduction) | Paragraph summary of the paper |
| [2. Problem and contribution](#2-problem-and-contribution) | Why a stronger teacher can fail, and what this paper adds to existing research |
| [3. How it works](#3-how-it-works) | Diagrams, equations, worked example, pseudocode, transformer connection |
| [4. Results](#4-results) | What the paper found |
| [5. Critique](#5-critique-and-open-questions) | What the evidence does and doesn't support |
| [6. Sandbox and discussion question](#6-interactive-sandbox-and-discussion-question) | An activity, and a question to think through |
| [7. Run the code](#7-run-the-code) | Reference implementation and toy experiment |
| [8. References](#8-references) | Sources |

---

## 1. Introduction

### The idea in one paragraph

On-policy distillation (OPD) trains a small *student* model by letting a big *teacher* model grade
every token the student writes. It works best when the teacher is the **same model that wrote the
student's training examples**. When it's a different model, the teacher also marks the student's
*writing style* ("Alternatively," "Let me think," "Wait,"), and those marks drown out the
corrections that matter. Lightning OPD 2.0's insight is that **style marks are predictable**: the
same words get the same marks across hundreds of unrelated answers, while real reasoning errors
depend on the specific problem. So it estimates the predictable part of the teacher's disagreement
from *other* answers and subtracts it before training. This lets you choose your training-data
source and your distillation teacher independently.

### Background you need

| Term | Plain meaning |
|---|---|
| **Token** | A word or word-piece. Language models write one token at a time. |
| **Log-probability** ℓ | log of the probability a model assigns to a token, given everything before it. Near 0 means "very natural to me"; very negative means "I'd never write that". |
| **SFT (supervised fine-tuning)** | Training a model to imitate worked examples (*demonstrations*). The result here is the **SFT reference** π<sub>R</sub>: the starting student. |
| **SFT data generator** π<sub>G</sub> | The model that wrote those demonstrations. The student inherits its *voice*. |
| **Distillation** | A big teacher model trains a smaller student to imitate it. |
| **On-policy** | The student generates its own answers (*rollouts*) and the teacher grades **those**, instead of the student copying the teacher's answers. |
| **OPD teacher** π<sub>T</sub> | The model that grades the rollouts token by token. |
| **Lightning OPD** | The authors' earlier, cheap version of OPD: generate rollouts and teacher scores **once**, cache them, and train from the cache (no live teacher). |
| **Nat** | The unit of a natural-log difference. A disagreement of 1 nat means one model finds the token *e* ≈ 2.7× likelier than the other does. |

**Why on-policy distillation?** Reinforcement learning on reasoning tasks gives one reward per
answer (right or wrong). OPD gives a signal for **every token**, which is denser, more stable and
cheaper ([Lu & Thinking Machines Lab, 2025](#8-references)).

---

## 2. Problem and contribution

### The problem: teacher consistency

![Figure 1](figures/paper/Figure1_main_results.png)

Lightning OPD ([Wu et al., 2026](#8-references)) found that OPD needs **teacher consistency**: the grader π<sub>T</sub> must be the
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

### What this paper adds

| | What it did | Limitation |
|---|---|---|
| Knowledge distillation | Student matches the teacher's output distribution | Off-policy: the student never practices on its own mistakes |
| On-policy distillation (Lu & Thinking Machines Lab, 2025) | Teacher grades the student's own rollouts token by token | Needs a live teacher during training |
| **Lightning OPD** (Wu et al., 2026) | Caches rollouts and teacher scores once; trains offline | Needs **teacher consistency** |
| IW-OPD / TA-OPD (2026) | Reweight or select tokens (position bias, "teachability") | Don't target the style mismatch; little gain cross-teacher |
| **Lightning OPD 2.0** (this paper) | Estimates the *recurring* part of the disagreement and subtracts it | Removes the consistency requirement |

The paper's three claims:
1. It names the **cross-teacher** setting and shows that naive OPD degrades in it.
2. It identifies a **recurring, predictable component** of teacher–reference disagreement tied to style.
3. It removes that component with **cross-fitted token and context lookup tables**, which consistently improves on Lightning OPD.

---

## 3. How it works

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
Cross-fitting is a standard sample-splitting technique from statistics that prevents this.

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

Click any token in the [sandbox](#6-interactive-sandbox-and-discussion-question) to see this calculation with live numbers.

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

**Details the paper does not report**, chosen by me in the code: the number of position bins B<sub>pos</sub> (8),
surprisal bins B<sub>ref</sub> (8), the surprisal cap ξ<sub>max</sub> (10 nats), and the smoothing formula and strength
(λ = 5 "phantom tokens" at the global mean).

### Connection to the transformer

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

## 4. Results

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

## 5. Critique and open questions

### What the evidence supports
* The **problem's explanation** is convincing. Figure 1 shows that even a smart tutor does not help much when it's a different
  AI from the student's original teacher. Figures 3 & 4 highlight that the marks the new method removes are
  mostly on writing-style words like "But" and "Wait," not real mistakes.
* The **gains are consistent**. The new method was tested in four situations (two students, each on math and code), and it beat
  the old method in all four. The improvements are small (only about 1–3 points), but none of them went down. Therefore, it is
  unlikely that the results are just due to luck.
* The method is **cheap and easy to add**. It only adjusts scores that were already saved before training. It doesn't need
  any extra AI models or extra training time.

### What the paper doesn't prove
1. **They never tested the perfect case.** The best case would be training the student with its original teacher, so there's no
   style clash. However, the paper never ran this test, so it's unclear how much better things could get, or how close the new
   method came. Future studies could run that one extra test to answer this question.
2. **The results could partly be due to luck.** Each experiment was probably run only once, AI training has some randomness, and
   some improvements are only about 1 point. Running each experiment 3 or more times would show if the results actually hold up.
3. **Figure 3 might look better than it really is.** Subtracting almost any average would make the errors go down a bit. The
   paper doesn't compare against a simple, basic version to prove its method is better. Also, for the bigger student, it uses
   a stand-in model as the "correct answer," not the real one.
4. **Real mistakes that repeat get erased too.** The method assumes that if a complaint repeats a lot, it's just style. But a
   student can make the same real mistake over and over, like always writing "clearly" before skipping a step. The method would
   wrongly erase that correction. In the sandbox, about half of it disappears. (This is the discussion question.)
5. **The 50/50 averaging isn't explained.** The method makes two guesses about style: one from which word it is, and one from
   where it appears. It averages them 50/50, but the paper doesn't say why. In the toy test, combining them a different way worked
   better. The toy test was built in a way that favors that fix, so this is a suggestion, not proof.
6. **Hard for others to repeat.** Some settings weren't written in the paper, and the code wasn't released yet. So other people
   can't exactly redo the experiments.
7. **Only tested in a small setting.** The paper used only one tutor, one family of AI models (Qwen), and only math and code problems.
   It was also only compared to similar methods, not other popular training methods. So it's unclear if it works everywhere.

### Where it's useful
* **You don't know which AI wrote your training data.** This is common with public datasets. The method lets you still train with
  a new tutor and get good results.
* **You want to switch to a better tutor.** You can keep your existing training data and student, and just swap in the new tutor,
  without starting over.
* **Any time one AI grades another AI's work.** For example, when an AI is used as a judge or to score answers. The grader's personal
  taste can sneak into the scores, and this method is a cheap way to filter some of it out.

### Open questions
* **Can real repeated mistakes be protected from being erased?** One idea: only learn what counts as "style" from answers that got the
  right final answer. If the answer was correct, complaints that keep repeating there are more likely just the tutor's taste, not real mistakes.
* **Does it still work if the student keeps writing new answers during training?** This paper saves the student's answers once,
  before training starts. In other setups, the student writes fresh answers as it improves, so the style estimates could become out of date.
* **Can it work with AI models that split text differently?** The method compares the two models word by word, so right now they
  must break text into the same pieces (tokens). It's unclear how to make it work between models that don't.

---

## 6. Interactive sandbox and discussion question

Link: **https://eleni-z.github.io/lightning-opd-2-explained/**

This interactive experience simulates a cache of graded rollouts where the truth is **known**:
`d = true signal + style strength × (word taste + late-position penalty) + noise`.

**Guided activity:**
1. **See the problem.** With no correction, style words are red everywhere, and only about 1 in 10 flags is a real mistake.
2. **Turn on the fix.** Style marks fade; the underlined real mistakes stay. Click a token to see d − b̂ worked out.
3. **Break cross-fitting.** Turn on in-sample estimation with no smoothing. About half of each real
   correction is now subtracted, because rare tokens predict themselves.
4. **A pickier teacher.** Double the style taste. The correction helps but under-corrects (critique point 5).
5. **Discussion question.** Turn on the recurring mistake and watch the "clearly" row in the token-lookup chart.

**Controls:** style strength, cache size, token and context lookups, cross-fitting, folds K, smoothing λ,
and the recurring-mistake switch. **Outputs:** colored token view, worked calculation, four metrics,
a live version of Figure 3, and the learned token table vs. the true taste.

### Discussion question

> The student has a bad habit: across many different problems, it writes **"clearly"** right before a
> step it hasn't justified. A teacher-consistent grader objects every time. **What does Lightning OPD 2.0
> do with that correction, and how would you change the method to protect it?**

<details>
<summary>Answer</summary>

**The correction gets partly erased.** The tutor complains about "clearly" in almost every answer. So the method
learns that "clearly" always gets complained about, and treats it as a style habit instead of a real mistake. It then
subtracts that complaint. With both style guesses turned on, about half the correction disappears. With only the
word-based guess, almost all of it disappears.

**The lesson:** the method assumes that anything that repeats a lot is just style. That's usually true, but not when
the student keeps making the same real mistake.

**Ways to fix it:**
* **Only learn "style" from correct answers.** If an answer got the right result, complaints that repeat there are more
  likely just the tutor's taste.
* **Put a limit on how much the method can subtract**, so it can never fully erase a strong complaint.
* **Use a checker to spot real mistakes.** If a separate tool flags a step as wrong, don't subtract the complaint on
  that step.
</details>

---

## 7. Run the code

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
| `figures/toy/` | Generated figure and results tables |

To use the function on real data: score each cached rollout with both models, then pass the
flat per-token arrays (`l_T, l_R, token, t, length, prompt_id`) to `style_residualize`, and use
`l_T_eff` in place of the teacher score in your OPD loss.

![Toy threshold curve](figures/toy/threshold_curve.png)

---

## 8. References

* **Wu, Y., Han, S., & Cai, H. (2026).** *Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models.* NVIDIA. arXiv:2607.28449. Code: https://github.com/jet-ai-projects/Lightning-OPD. *The paper this repository explains.*
* **Wu, Y., Han, S., & Cai, H. (2026).** *Lightning OPD: Efficient post-training for large reasoning models with offline on-policy distillation.* arXiv:2604.13010. *The earlier version of this method. It introduced saving the tutor's grades ahead of time, and found the "same teacher" problem that Lightning OPD 2.0 fixes.*
* **Lu, K., & Thinking Machines Lab (2025).** *On-Policy Distillation.* Connectionism blog. https://thinkingmachines.ai/blog/on-policy-distillation. *The easiest introduction to on-policy distillation. It explains why having a tutor grade every word the student writes works better than just copying the tutor's answers.*
