# Explaining Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models

A learning resource for
*Lightning OPD 2.0: Mitigating Style Bias in Cross-Teacher On-Policy Distillation for Large Reasoning Models*
(Wu, Han & Cai, NVIDIA, 2026, [arXiv:2607.28449](https://arxiv.org/abs/2607.28449)).

**Interactive experience:** **https://eleni-z.github.io/lightning-opd-2-explained/**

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

### Term list

| Term | Definition |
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

Two models shape the student in OPD: the **data generator** (π<sub>G</sub>), which wrote the examples the student
first learned from, and the **teacher** (π<sub>T</sub>), which grades the student's answers. The first Lightning OPD
paper ([Wu et al., 2026](#8-references)) found that OPD works well only when these are **the same model**, a
requirement it calls **teacher consistency**. In practice that's often impossible: public datasets mix
answers from many AIs, regenerating data for every teacher is expensive, and the best writer isn't always
the best grader.

When the two models differ (**cross-teacher OPD**), even a stronger teacher barely helps:

![Figure 1](figures/paper/Figure1_main_results.png)

*Each bar is an average score. Light gray is the student before distillation, dark gray is the old method,
and red is the new method. For the Klear-8B student on math (right chart), the student starts at 73.6 and the
old method also ends at 73.6: no gain. The new method reaches 74.6.*

**Why it fails.** For every token, OPD measures how much the teacher and the student's starting model disagree:

$$d_{it} = \ell^T_{it} - \ell^R_{it}$$

ℓ<sup>T</sup> and ℓ<sup>R</sup> are how likely the teacher and the starting model think the token is. A very negative d
pushes the student away from that token. But d mixes two kinds of disagreement:

| Type | Example | Useful? | Repeats in every answer? |
|---|---|---|---|
| **Reasoning** | "This step is wrong." | Yes | No |
| **Style** | "I'd say *However*, not *But*." | No | Yes |

The style penalties pile up across every answer and drown out the useful corrections.

### What this paper adds

| Approach | What it does | What's missing |
|---|---|---|
| On-policy distillation (Lu & Thinking Machines Lab, 2025) | Teacher grades the student's own answers, word by word | Teacher must run during all of training |
| **Lightning OPD** (Wu et al., 2026) | Saves the teacher's grades once and trains from the saved copy | Needs teacher consistency |
| IW-OPD / TA-OPD (2026; compared in the paper) | Reweight words, or skip feedback that seems unlearnable | Don't target style |
| **Lightning OPD 2.0** (this paper) | Estimates the repeating (style) part of the disagreement and subtracts it | Removes the need for teacher consistency |

---

## 3. How it works

Lightning OPD 2.0 adds **one step before training**: for each token, estimate how much of the teacher's
disagreement is predictable style, and subtract it.

![Figure 2](figures/paper/Figure2_method_overview.png)

**Step 1: Assume the disagreement has two parts (Eq. 5).**

$$d_{it} = \underbrace{b(z_{it})}_{\text{repeats across answers: style guess}} + \underbrace{v_{it}}_{\text{specific to this answer: kept}}$$

This is a working assumption, not a guarantee (see critique point 4).

**Step 2: Measure what repeats, in two ways (Eq. 6).**
* **By word** (token table): the average disagreement for each word, such as every "Alternatively," across all answers.
* **By context** (context table): the average for tokens with a similar **position in the answer**,
  $p_{it} = \lfloor B_{pos}(t-1)/L_i \rfloor$, and a similar **surprise to the starting model**,
  $r_{it} = \min\{B_{ref}-1, \lfloor B_{ref}\,\xi_{it}/\xi_{max}\rfloor\}$ with $\xi_{it} = -\ell^R_{it}$.

Whole sentences never repeat, so simple groupings like these are needed to get averages at all.

**Step 3: Don't let an answer grade itself (cross-fitting, Eq. 7).** The answers are split into K = 5 groups
(folds). A token's style estimate uses **only the other folds**:

$$\hat b_{it} = \tfrac12\, m^{(-k)}_{tok}(z^{tok}_{it}) + \tfrac12\, m^{(-k)}_{ctx}(z^{ctx}_{it})$$

Without this, a rare word with a real mistake would partly "predict itself" and get subtracted.
Every answer counts equally, rare words are pulled toward the overall average, and unseen words get the overall average.

**Step 4: Subtract and train as usual (Eq. 9–10).**

$$d^*_{it} = d_{it} - \hat b_{it}, \qquad A^{res}_{it}(\theta) = \ell^T_{it} - \hat b_{it} - \log\pi_\theta(y_{it}\mid h_{it})$$

The **advantage** A tells the student how much to raise or lower each token's probability. The only change from
Lightning OPD is that the teacher's score ℓ<sup>T</sup> becomes ℓ<sup>T</sup> − b̂, computed once before training.

**Worked example (illustrative numbers):**

| Token | d | m<sub>tok</sub> | m<sub>ctx</sub> | b̂ | d* | Outcome |
|---|---|---|---|---|---|---|
| "Alternatively," (style) | −2.6 | −2.3 | −1.1 | −1.7 | **−0.9** | Penalized everywhere, so mostly removed |
| "431." (wrong number) | −3.2 | −0.3 | −0.4 | −0.35 | **−2.85** | Appears once, so the correction is kept |

Click any token in the [sandbox](#6-interactive-sandbox-and-discussion-question) to see this calculation live.

### Pseudocode

Full version with notation: [`pseudocode.md`](pseudocode.md). Runnable code: [`src/residualize.py`](src/residualize.py).

```text
1  for each prompt q_i: sample one answer from π_R; cache ℓ^R_it and ℓ^T_it for every token
2  d_it ← ℓ^T_it − ℓ^R_it ;  p_it, r_it ← position bin, surprise bin
3  split prompts into K folds
4  for k = 1..K:                                         # new step
5      build m_tok and m_ctx from folds ≠ k
6      for tokens in fold k:  b̂_it ← ½ m_tok(y_it) + ½ m_ctx(p_it, r_it)
7  ℓ̃^T_it ← ℓ^T_it − b̂_it                                # fixed for all of training
8  π_θ ← π_R;  repeat: A_it ← ℓ̃^T_it − log π_θ(y_it | h_it); update π_θ as in Lightning OPD
```

Settings the paper doesn't report, chosen by me in the code: 8 position bins, 8 surprise bins, a surprise
cap of 10 nats, and smoothing λ = 5.

### Connection to the transformer

```mermaid
flowchart LR
    P["prefix h_it<br/>(prompt + tokens so far)"] --> TR["Reference transformer π_R"]
    P --> TT["Teacher transformer π_T"]
    TR --> LR["log-softmax at LM head<br/>→ ℓ^R_it"]
    TT --> LT["log-softmax at LM head<br/>→ ℓ^T_it"]
    LR --> D["d = ℓ^T − ℓ^R"]
    LT --> D
```

* **Every number is a transformer output:** the log-probability that each model's final layer gives the token that was actually written.
* **Causal attention** means one forward pass scores a whole answer, which is why saving all the scores up front is cheap.
* **Both models need the same tokenizer**, since they're compared token by token. All the paper's models are Qwen-family.
* **Style bias comes from next-token training:** each model absorbs the habits of the text it learned from.
* **Only the advantage changes**, not the architecture or the loss, so the method plugs into any OPD setup.

---

## 4. Results

**Setup.** The teacher is Qwen3-30B-A3B-Thinking. There are two students, each trained on data from a different model:
**Qwen3-4B-SFT** (data by Qwen3-8B) and the stronger **Klear-Reasoner-8B-SFT** (data by DeepSeek-R1). They were
tested on math (AIME 2024/2025, HMMT 2025) and code (LiveCodeBench v5/v6). The score is Pass@1, the % of problems solved on the first try.

**Main result.** Average scores (%):

| | Before | Old method | IW-OPD | TA-OPD | **New method** |
|---|---|---|---|---|---|
| Qwen3-4B, math | 48.3 | 48.6 | 48.2 | 45.6 | **51.7** |
| Qwen3-4B, code | 32.6 | 34.3 | 35.5 | 33.1 | **35.7** |
| Klear-8B, math | 73.6 | 73.6 | 73.9 | 73.9 | **74.6** |
| Klear-8B, code | 54.9 | 57.1 | 57.4 | 57.6 | **58.5** |

The new method is best on average in every row, by about +1 to +3 points over the old one. It doesn't win every
individual test, but it reaches **82.4% on AIME 2024** and **63.0% on LiveCodeBench v5**. Full per-test numbers:
[Table 1](figures/paper/Table1_benchmark_results.png).

**Evidence that it removes style.** For the 4B student, the "correct" signal is known, since Qwen3-8B wrote its data:

![Figure 3](figures/paper/Figure3_deviation_threshold.png)

*Each curve shows the % of tokens that are more than τ away from the correct signal. Lower is better.* At τ = 1,
badly-off tokens fall from **8.14% to 3.85%** for the 4B student and from **7.19% to 2.02%** for Klear (using a stand-in reference).

![Figure 4](figures/paper/Figure4_token_examples.png)

*Red = far from the correct signal, green = close.* Before correction (left), the red words are style words like
*But, Since, However*. After correction (right), most turn green.

**Which parts matter (Table 2, AIME 2024 / HMMT 2025):**

| Version | Qwen3-4B | Klear-8B |
|---|---|---|
| Old method (no correction) | 59.6 / 34.6 | 80.6 / 62.9 |
| Context table only | 61.5 / 36.6 | 82.3 / 62.6 |
| Word table only | 61.3 / 35.4 | 82.1 / 61.8 |
| No cross-fitting | 62.7 / **36.7** | 81.8 / 63.1 |
| **Full method** | **63.5 / 36.7** | **82.4 / 63.8** |

Each part helps, but many differences are under 1 point.

---

## 5. Critique and open questions

### What the evidence supports
* The **problem's explanation** is convincing. Figure 1 shows that even a smart tutor does not help much when it's a different
  AI from the student's original teacher. Figures 3 & 4 highlight that the marks the new method removes are
  mostly on writing-style words like "But" and "Wait," not real mistakes.
* The **gains are consistent**. The new method was tested in four situations (two students, each on math and code), and it beat
  the old method in all four. The improvements are small (only about 1–3 points), but none of them went down. This makes it less likely
  that the results are just luck, though not impossible (see point 2 below).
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

This interactive experience simulates a cache of graded rollouts where the truth is known:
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
* **Wu, Y., Han, S., & Cai, H. (2026).** *Lightning OPD: Efficient post-training for large reasoning models with offline on-policy distillation.* arXiv:2604.13010. *The earlier version of this method; it introduced saving the tutor's grades ahead of time, and found the "same teacher" problem that Lightning OPD 2.0 fixes.*
* **Lu, K., & Thinking Machines Lab (2025).** *On-Policy Distillation.* Connectionism blog. https://thinkingmachines.ai/blog/on-policy-distillation. *An easy introduction to on-policy distillation, it explains why having a tutor grade every word the student writes works better than just copying the tutor's answers.*
