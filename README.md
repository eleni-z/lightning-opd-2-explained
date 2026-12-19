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

Besides the student, two models matter in on-policy distillation:
* the **data generator** (π<sub>G</sub>): the model that wrote the examples the student first learned from, and
* the **teacher** (π<sub>T</sub>): the model that grades the student's answers during distillation.

The first Lightning OPD paper ([Wu et al., 2026](#8-references)) found that OPD works well only when
**these two are the same model**. The paper calls this **teacher consistency**. In practice, it's often hard to achieve:

* **The data's origin is often unknown.** Many public training datasets mix answers written by several different AIs.
* **Redoing the data is expensive.** Generating new examples with each possible teacher, then retraining the student, costs a lot.
* **The best writer isn't always the best grader.** The model that writes the best examples may not be the best one to grade.

When the two models are different, the paper calls it **cross-teacher OPD**. In this setting, even a
much stronger teacher barely helps:

![Figure 1](figures/paper/Figure1_main_results.png)

*How to read Figure 1:* each bar is the average score (% of problems solved) after training. Light gray is the
student before distillation, dark gray is the old method (Lightning OPD), blue and pink are two other recent
fixes (IW-OPD, TA-OPD), and red is the new method.
For the Klear-8B student on math, the old method goes from **73.6 to 73.6**: no improvement at all.

**Why it fails.** For every token (word) the student writes, OPD measures how much the teacher and the
student's starting model disagree:

$$d_{it} = \ell^T_{it} - \ell^R_{it}$$

* ℓ<sup>T</sup> is how likely the **teacher** thinks that token is (its log-probability).
* ℓ<sup>R</sup> is how likely the **student's starting model** (the SFT reference) thinks it is.
* If d is very negative, the teacher dislikes the token much more than the student does, so training pushes the student away from it.

The problem is that this disagreement mixes two very different things:

| Type of disagreement | Example | Useful? | Repeats in every answer? |
|---|---|---|---|
| **Reasoning** | "This step is wrong." | ✅ Yes, it fixes real mistakes | No, it depends on the problem |
| **Style** | "I'd have said *However*, not *But*." | ❌ No, it just changes the student's voice | Yes, the same words show up everywhere |

Because style disagreement shows up in every answer, its penalties pile up and drown out the useful
reasoning corrections. Standard OPD can't tell the two apart.

### What this paper adds

| Approach | What it does | What's missing |
|---|---|---|
| Knowledge distillation | The student copies the teacher's answers | The student never practices fixing its *own* mistakes |
| On-policy distillation (Lu & Thinking Machines Lab, 2025) | The teacher grades the student's *own* answers, word by word | The teacher has to run during the whole training process, which is expensive |
| **Lightning OPD** (Wu et al., 2026) | Saves all the teacher's grades once, then trains from the saved copy | Only works well with **teacher consistency** |
| IW-OPD / TA-OPD (2026; compared in the paper) | Give some words more weight, or skip feedback that seems unlearnable | Don't target the style problem; little gain cross-teacher |
| **Lightning OPD 2.0** (this paper) | Estimates the part of the disagreement that repeats across answers (style) and subtracts it | Removes the need for teacher consistency |

**In short, the paper makes three contributions:**
1. It **names the cross-teacher problem** and shows that the standard method breaks down in it.
2. It shows that part of the teacher's disagreement **repeats predictably** across answers, and that this part is mostly about style.
3. It **removes that part** before training, which consistently improves results over Lightning OPD.

---

## 3. How it works

**The big picture:** Lightning OPD 2.0 adds one step before training. For every token, it estimates how
much of the teacher's disagreement is just predictable style, and subtracts it. Everything else stays the same.

![Figure 2](figures/paper/Figure2_method_overview.png)

*How to read Figure 2:* **left**, the student writes answers and both models score every token.
**Middle**, the method estimates the style part using averages from *other* answers. **Right**, it
subtracts that estimate and trains the student as usual.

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

### Step 1: Split the disagreement into two parts (Eq. 5)

$$d_{it} = \underbrace{b(z_{it})}_{\text{repeats across answers (style guess)}} + \underbrace{v_{it}}_{\text{specific to this answer (kept)}}$$

* **b** is the part of the disagreement that can be predicted from simple features of the token. This is the style guess, and it gets removed.
* **v** is everything else, the part that depends on this specific answer. It's kept, because that's where real reasoning corrections live.

The authors are clear that this is a **working assumption**, not a guarantee: not everything predictable is
style (see critique point 4).

### Step 2: Decide what counts as "repeating" (Eq. 6)

To find what repeats, the method groups tokens in **two separate ways** and averages the disagreement within each group:

1. **By the word itself** (token table, $z^{tok}_{it} = y_{it}$). For example, it looks at every "Alternatively," across all
   answers. If the teacher always dislikes it, that's probably style.
2. **By its context** (context table, $z^{ctx}_{it} = (p_{it}, r_{it})$). This is made of two coarse features:
   * **Position in the answer:** $p_{it} = \lfloor B_{pos}\,(t-1)/L_i \rfloor$. The answer is divided into
     B<sub>pos</sub> equal chunks (beginning → end), and p is the chunk the token falls in. Here t is the token's position and L<sub>i</sub> is the answer's length.
   * **How surprising the token was to the student's starting model:** $r_{it} = \min\{B_{ref}-1, \lfloor B_{ref}\,\xi_{it}/\xi_{max}\rfloor\}$,
     where $\xi_{it} = -\ell^R_{it}$ is the surprise. The range of surprise is divided into B<sub>ref</sub> buckets, and r is the bucket.

**Why not group by the whole sentence?** An exact sentence almost never repeats, so there would be nothing
to average. It would also capture real reasoning, which is exactly what should be kept. Using two simple
tables instead of one combined table keeps each group large enough to give reliable averages.

### Step 3: Build the lookup tables without "cheating" (Eq. 7)

The answers are split into **K groups called folds** (K = 5 in the paper). Answers to the same question
always stay in the same fold. To estimate style for a token in fold k, the method uses **only the other
K − 1 folds**:

$$\hat b_{it} = \tfrac12\, m^{(-k)}_{tok}(z^{tok}_{it}) + \tfrac12\, m^{(-k)}_{ctx}(z^{ctx}_{it})$$

* **m<sub>tok</sub>** is the average disagreement for this word, from the token table.
* **m<sub>ctx</sub>** is the average disagreement for this position and surprise bucket, from the context table.
* The **(−k)** means both averages are computed *without* fold k.
* **b̂** ("b-hat") is the final style estimate: half of each table's value.

Three details keep the averages fair:
* **Every answer counts equally**, so long answers don't dominate.
* **Rare words are pulled toward the overall average**, so a word seen only once doesn't get a big, unreliable correction.
* **Words never seen before get the overall average.**

**Why leave out the token's own fold?** This is called **cross-fitting**. It's like not letting a student
grade their own exam. If an answer helped build its own averages, a rare word with a real mistake would
partly "predict itself", and the method would subtract the very correction it should keep.

### Step 4: Subtract the style estimate and train (Eq. 9–11)

$$d^*_{it} = d_{it} - \hat b_{it}$$

**d\*** is the corrected disagreement: the raw disagreement minus the style estimate. Training then uses
the **advantage**, the number that tells the student how much to increase or decrease the probability of each token:

$$A^{res}_{it}(\theta) = \ell^T_{it} - \hat b_{it} - \log\pi_\theta(y_{it}\mid h_{it})$$

* ℓ<sup>T</sup> − b̂ is the teacher's score with the style part removed.
* log π<sub>θ</sub>(y<sub>it</sub> | h<sub>it</sub>) is the current student's own score for the token.
* A positive advantage means "do more of this"; a negative one means "do less of this."

The training goal is to raise the total advantage across each answer:

$$J_{res}(\theta) = \mathbb E\Big[\textstyle\sum_t A^{res}_{it}(\theta)\Big]$$

**The only real change from Lightning OPD:** the teacher's score ℓ<sup>T</sup> is replaced with a corrected
score $\tilde\ell^T = \ell^T - \hat b$. This is calculated **once, before training**, and then stays fixed.
The rest of training is identical. (At the very start, when the student equals its starting model, the advantage is exactly d\*.)

### Worked example (illustrative numbers)

| Token | d (raw) | m<sub>tok</sub> | m<sub>ctx</sub> | b̂ | d* = d − b̂ | Outcome |
|---|---|---|---|---|---|---|
| "Alternatively," (style) | −2.6 | −2.3 (penalized everywhere) | −1.1 | −1.7 | **−0.9** | Mark mostly removed |
| "431." (a wrong number) | −3.2 | −0.3 (never seen elsewhere → global mean) | −0.4 | −0.35 | **−2.85** | Correction kept |

* **"Alternatively,"**: the teacher dislikes this word in almost every answer, so its word average is very
  negative (−2.3). The style estimate is large, and most of the penalty is removed.
* **"431."**: this wrong number appears only in this answer, so there is no repeated pattern to subtract.
  The style estimate is small, and the real correction stays strong.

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

**How to read it:**
* **Lines 1–2:** the student writes one answer per question, both models score every token, and the disagreement d is computed.
* **Lines 3–7:** the new part. Split into folds, build the two tables from the other folds, and subtract the style estimate.
* **Lines 8–11:** normal Lightning OPD training, unchanged, using the corrected scores.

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

* **Every number comes from a transformer.** Both the teacher and the student are transformers. At each
  position, a transformer reads all the earlier tokens and outputs a probability for every possible next
  token (the softmax at its final layer, the "LM head"). The method takes the log-probability of the token
  that was actually written. Those values are ℓ<sup>T</sup> and ℓ<sup>R</sup>.
* **One pass scores a whole answer.** Transformer attention is causal: each position only looks at earlier
  tokens. So a single forward pass scores every token in an answer at once. That's why saving all the scores
  ahead of time (Lightning OPD) is cheap.
* **Both models must split text the same way.** d compares the two models token by token, so they need the
  same tokenizer (vocabulary). All the models in the paper are from the Qwen family.
* **Style bias comes from how transformers learn.** A transformer trained to predict the next token picks
  up the habits of the text it learned from, such as "Wait," or "Let me think." A different teacher has
  different habits, and that difference is the style bias. The surprise value −ℓ<sup>R</sup> is the same per-token
  quantity used to compute perplexity.
* **Training changes only the advantage.** Each token's log-probability in the student is pushed up or down
  by its advantage. Lightning OPD 2.0 only changes the advantage, not the transformer architecture or the
  training loss, so it can be added to any OPD setup.

**Why this matters for your own work:** whenever you train on one model's judgments of another
model's text (distillation, LLM-as-judge rewards, reward models), part of the signal is the judge's
*taste*. Checking whether a signal is predictable from surface features is a cheap way to find that bias.

---

## 4. Results

### What was tested

* **Teacher:** Qwen3-30B-A3B-Thinking-2507, a large reasoning model.
* **Two students**, each originally trained on data from a *different* model than the teacher:

| Student | Its training data was written by | Why it's included |
|---|---|---|
| **Qwen3-4B-SFT** (smaller) | Qwen3-8B | The data's origin is known, so the "correct" teacher is known |
| **Klear-Reasoner-8B-SFT** (stronger) | DeepSeek-R1-0528 | Tests whether the method works on a different, stronger student |

* **Training data:** DAPO-Math-17k (17,000 math problems) and KlearReasoner-CodeSub-15K (15,000 coding problems).
  One saved answer per problem, 5 folds, 150 training steps (PPO clip 0.2).
* **Tests:** math competitions (AIME 2024, AIME 2025, HMMT Feb 2025) and coding (LiveCodeBench v5 and v6).
* **Score:** Pass@1, the % of problems solved on the first try, averaged over 64 tries per math problem and 8 per coding problem.

### Main result: higher scores

![Table 1](figures/paper/Table1_benchmark_results.png)

Average scores (%) by method:

| Average Pass@1 | SFT (before) | Lightning OPD (old) | IW-OPD | TA-OPD | **2.0 (new)** |
|---|---|---|---|---|---|
| Qwen3-4B, math | 48.3 | 48.6 | 48.2 | 45.6 | **51.7** |
| Qwen3-4B, code | 32.6 | 34.3 | 35.5 | 33.1 | **35.7** |
| Klear-8B, math | 73.6 | 73.6 | 73.9 | 73.9 | **74.6** |
| Klear-8B, code | 54.9 | 57.1 | 57.4 | 57.6 | **58.5** |

* **The new method has the best average in all four rows.** Compared with the old method, it adds
  +3.1 (math) and +1.4 (code) for the smaller student, and +1.0 (math) and +1.4 (code) for the stronger student.
* **It doesn't win every single test.** TA-OPD is slightly better on Klear's AIME 2024 (82.7 vs 82.4), and
  IW-OPD on one coding test for the smaller student (37.2 vs 36.9).
* **The other fixes didn't help much.** TA-OPD even lowered the smaller student's math score (48.3 → 45.6).
* **Best scores:** **82.4% on AIME 2024** and **63.0% on LiveCodeBench v5**, both from the stronger student.

### Evidence that it removes style, not real feedback

For the smaller student, the "correct" signal is known: the grading the original data writer (Qwen3-8B)
would have given. The authors check how many tokens' training signal is far off from that correct signal:

![Figure 3](figures/paper/Figure3_deviation_threshold.png)

*How to read Figure 3:* the x-axis (τ) is how far off a token has to be to count as "badly off." The
y-axis is the % of tokens that are at least that far off. **Lower is better.** Gray is before the
correction, and teal is after.

* At τ = 1, badly-off tokens drop from **8.14% to 3.85%** for the smaller student, about half.
* They drop from **7.19% to 2.02%** for the stronger student, about 72% fewer. This student has no exact "correct" teacher, so a stand-in model is used.
* The "after" line is lower at every threshold.

![Figure 4](figures/paper/Figure4_token_examples.png)

*How to read Figure 4:* each row is one student answer, before correction (left) and after (right).
**Red** words are far off from the correct signal (darker = further), and **green** words are close.
Before correction, the red words are style words like *But, Since, However, Alternatively, think, again*.
After correction, most of them turn green.

### Which parts of the method matter (Table 2)

The authors removed one part at a time and retested on two math benchmarks (AIME 2024 / HMMT 2025):

| Version | What's removed | Qwen3-4B | Klear-8B |
|---|---|---|---|
| Lightning OPD (old) | the whole correction | 59.6 / 34.6 | 80.6 / 62.9 |
| Context table only | the word table | 61.5 / 36.6 | 82.3 / 62.6 |
| Word table only | the context table | 61.3 / 35.4 | 82.1 / 61.8 |
| No cross-fitting | cross-fitting | 62.7 / **36.7** | 81.8 / 63.1 |
| **Full method** | nothing | **63.5 / 36.7** | **82.4 / 63.8** |

* The full method scores the highest, or tied for highest, in every column, so **each part helps**.
* Many differences are small (about half are under 1 point), so this evidence is moderate, not strong.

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
