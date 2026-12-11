# Algorithm Choices for Intent-to-Code Mapping

> **Scope.** This document explains the algorithmic choices for training a model that maps a natural-language *intent* ("return the median of a list, ignoring `None`") to *executable, verifiable* Python, using only public data such as The Stack / The Stack v2 and public benchmarks such as HumanEval. It is the design rationale behind this repository's pipeline: what each training signal buys you, what it costs, how it fails, and in which order to build things for a first 7B model.
>
> **Conventions.** All code snippets are Python ≥ 3.10, standard-library only unless noted, and are written to be readable rather than production-hardened. Anything that executes model-generated code is marked **⚠ untrusted execution** — see [§1.4](#14-execution-safety-read-this-before-running-anything) before running it on real model outputs. Numbers quoted from papers are cited; any other numbers are labelled *illustrative*.

---

## Contents

0. [Summary of decisions](#0-summary-of-decisions)
1. [Next-token cross-entropy vs. execution-based reward](#1-next-token-cross-entropy-vs-execution-based-reward-rl-on-test-pass-signals)
2. [Best-of-N with a verifier vs. process supervision](#2-best-of-n-sampling-with-a-verifier-vs-process-supervision)
3. [SFT on docstring→function pairs filtered by compilation and Semgrep](#3-supervised-fine-tuning-on-docstring-to-function-pairs-filtered-by-compilation-and-semgrep)
4. [Intermediate intent as a human-editable plan layer](#4-intermediate-intent-as-a-human-editable-plan-layer)
5. [The self-instruct loop](#5-the-self-instruct-loop-generate-questions-generate-solutions-filter-by-passing-tests)
6. [SwallowCode's transform-and-retain vs. exclusionary filtering](#6-swallowcodes-transform-and-retain-philosophy-vs-exclusionary-filtering)
7. [Recommended pipeline order for a first build (7B + HumanEval)](#7-recommended-pipeline-order-for-a-first-build-7b-model--humaneval-sanity-check)
8. [References](#8-references)

---

## 0. Summary of decisions

| Question | Choice for the first build | Why |
|---|---|---|
| Primary training signal early on | Next-token cross-entropy (SFT) | Dense, stable, cheap; gets the model into the "emits runnable code in the right format" regime that RL needs as a starting point. |
| Signal once the model is competent | Execution-based reward (test pass rate), optimized with a group-baseline policy gradient (GRPO / RLOO) + KL to the SFT policy | Rewards *behaviour*, not surface form; credits every correct implementation equally. |
| Inference-time compute | Best-of-N filtered by executing available tests, tie-broken by agreement/ORM | Cheapest reliable gain; no extra training needed beyond an optional ORM. |
| Process supervision (PRM) | Deferred until outcome RL saturates | Step labels are expensive and noisy for code; most of the gain is available from outcome signals first. |
| First SFT corpus | Docstring→function pairs mined from The Stack (v2), `compile()`-checked, Semgrep-screened, deduplicated, decontaminated | High precision, free labels, and the format matches HumanEval prompts. |
| Intent representation | An explicit, **human-editable plan** (`plan.md` / `plan` field) between intent and code: `(intent, plan, code)` triples, plans kept only if a plan-only re-derivation passes tests, plus training on edited plans so edits are obeyed; pipeline pauses after the plan at inference (**§4**) | The jump from free text to code hides coupled design decisions (types, edge cases, libraries) inside syntax; a plan makes them visible, checkable and editable without restating the intent. |
| Second SFT corpus | Self-instruct / OSS-Instruct style synthetic problems, kept only if solutions pass independently generated tests | Closes the "docstring ≠ user intent" distribution gap. |
| Raw-code curation philosophy | Exclude only what is invalid (doesn't parse, unsafe, license, contaminated); *transform and retain* the rest where budget allows | Low-quality-but-valid code often carries rare algorithms; rewriting keeps them. |
| Sanity check | HumanEval `pass@1` (greedy) and `pass@10` (sampled), decontaminated, plus HumanEval+ | Small, standard, format-compatible; HumanEval+ exposes test-overfitting. |

---

## 1. Next-Token Cross-Entropy vs. Execution-Based Reward (RL on Test-Pass Signals)

### 1.1 The two objectives

**Teacher-forced maximum likelihood (MLE / next-token cross-entropy).** Given an intent $x$ and a single reference program $y^{\star} = (y_1, \dots, y_T)$:

$$
\mathcal{L}_{\text{CE}}(\theta) = -\sum_{t=1}^{T} \log p_\theta\!\left(y_t \mid x, y_{<t}\right)
$$

Every position receives a gradient, conditioned on the *ground-truth* prefix $y_{<t}$. This is dense, low-variance supervision and is why SFT is cheap and stable.

**Execution-based reward (RL).** Sample a program $\hat y \sim \pi_\theta(\cdot \mid x)$, run it against unit tests $\mathcal{T}(x)$, and maximize expected reward with a KL leash to a reference policy (usually the SFT checkpoint):

$$
J(\theta) = \mathbb{E}_{x}\,\mathbb{E}_{\hat y \sim \pi_\theta(\cdot\mid x)}\big[ R(x, \hat y) \big] \;-\; \beta\, \mathbb{E}_x\, \mathrm{KL}\!\left(\pi_\theta(\cdot\mid x)\,\|\,\pi_{\text{ref}}(\cdot\mid x)\right)
$$

with, for example, $R = \mathbb{1}[\text{all tests pass}]$ (binary) or $R = \tfrac{\#\text{passed}}{|\mathcal{T}|}$ (partial credit), plus penalties for syntax errors / timeouts. The policy-gradient estimator is

$$
\nabla_\theta J \approx \frac{1}{G}\sum_{i=1}^{G} A_i \,\nabla_\theta \log \pi_\theta(\hat y_i \mid x), \qquad A_i = R_i - b
$$

Choice of baseline $b$ defines the algorithm family:

| Algorithm | Baseline / advantage | Needs a value network? | Notes |
|---|---|---|---|
| REINFORCE | moving average of $R$ | No | High variance. |
| PPO (Schulman et al., 2017) | learned critic $V_\phi$, GAE, clipped ratio | Yes | Strong but heavy: a second 7B-scale model in memory. |
| RLOO (Ahmadian et al., 2024) | leave-one-out mean of the other $G-1$ samples for the same prompt | No | Unbiased; simple. |
| GRPO (Shao et al., 2024) | $(R_i - \text{mean}(R_{1..G})) / \text{std}(R_{1..G})$ over a group of $G$ samples per prompt, PPO-style clipping, KL term | No | The pragmatic default for verifiable rewards. |
| CodeRL (Le et al., 2022) | actor-critic with a learned critic predicting test outcomes | Yes | Early demonstration of test-based RL for code. |

Group-relative baselines matter specifically for code: with binary rewards, a prompt where all $G$ samples pass (or all fail) contributes **zero** advantage — it carries no learning signal. Curate RL prompts so that the SFT model's pass rate is neither ~0 nor ~1 (see §7, Stage 4).

```python
# Group-relative advantages (GRPO-style) and leave-one-out (RLOO-style).
from statistics import mean, pstdev

def grpo_advantages(rewards: list[float], eps: float = 1e-6) -> list[float]:
    mu, sd = mean(rewards), pstdev(rewards)
    return [(r - mu) / (sd + eps) for r in rewards]

def rloo_advantages(rewards: list[float]) -> list[float]:
    g, total = len(rewards), sum(rewards)
    return [r - (total - r) / (g - 1) for r in rewards]

print(grpo_advantages([1, 0, 0, 1]))   # [~1.0, ~-1.0, ~-1.0, ~1.0]
print(grpo_advantages([1, 1, 1, 1]))   # [0.0, 0.0, 0.0, 0.0]  -> no signal from this prompt
print(rloo_advantages([1, 0, 0, 0]))   # [1.0, -0.333.., -0.333.., -0.333..]
```

### 1.2 Toy example: same semantics, divergent tokens

Intent: *"Return the sum of the squares of the even numbers in a list."*

```python
# Reference solution y* (what happens to be in the training data)
def sum_even_squares(nums):
    total = 0
    for n in nums:
        if n % 2 == 0:
            total += n * n
    return total
```

```python
# Model sample ŷ (a different, equally correct implementation)
def sum_even_squares(xs):
    return sum(x ** 2 for x in xs if not x & 1)
```

These two functions agree on every integer list (we checked 10,000 random lists including negatives and the empty list: `-3 & 1 == 1`, and `not x & 1` parses as `not (x & 1)`). Yet at the token level they barely overlap. Using Python's own `tokenize` module (ignoring whitespace/indent tokens):

| | Reference | Sample |
|---|---|---|
| Lexical tokens | 28 | 22 |
| Tokens in longest common alignment (`difflib`) | 8 | 8 |
| `difflib` similarity ratio | 0.32 | 0.32 |
| First divergent position | index 3: `nums` vs `xs` | |

(Sub-word BPE tokens of a real model will give different counts, but the same qualitative picture.)

**What cross-entropy does with this.** Teacher forcing only ever scores the reference. If the model "prefers" the generator style, then at position 3 it puts most of its mass on `xs`, and $-\log p_\theta(\texttt{nums}\mid\dots)$ is large. Worse, the loss pushes probability *away from* the correct alternative: the gradient of CE w.r.t. the logits is $p_\theta - \mathbb{1}_{y^{\star}}$, so every non-reference token — including `xs`, `sum`, `**` — gets pushed down. Illustratively: if the model assigns 0.7 to the generator-style continuation at each of the ~5 style-determining branch points (parameter name, `return sum(` vs `total = 0`, `**` vs `*`, `&` vs `%`, …) and 0.3 to the reference style, the sequence-level CE penalty versus a model that already matched the reference is about $5 \cdot \log(0.7/0.3) \approx 4.2$ nats — for a program that is *correct*. With a single reference per intent, MLE conflates "wrong" with "different".

**What execution reward does with this.** Both programs pass the tests:

```python
tests = [
    "assert sum_even_squares([]) == 0",
    "assert sum_even_squares([1, 2, 3, 4]) == 20",
    "assert sum_even_squares([-2, -3, 5]) == 4",
    "assert sum_even_squares([0, 7]) == 0",
]
# execution_reward(reference_src, tests) -> 1.0
# execution_reward(sample_src, tests)    -> 1.0
```

The reward is invariant to identifier names, control-flow style, and idiom, so RL does not fight the model's (valid) stylistic prior. Conversely, a *one-token* change that breaks semantics (`n % 2 == 1`) gets CE loss on a single position but reward 0 — execution reward is sensitive exactly where CE is not.

### 1.3 Trade-offs

| Property | Cross-entropy (SFT) | Execution reward (RL) |
|---|---|---|
| Signal density | Every token | One scalar per sample (sparse) |
| Variance | Low | High; needs group baselines, many samples |
| Credit for alternative correct programs | None (actively penalized) | Full |
| Exposure bias (train on gold prefixes, test on own prefixes; Ranzato et al., 2015) | Present | Absent — trains on its own samples |
| Requires tests | No | Yes, and their quality bounds what is learned |
| Reward hacking risk | None | Real: special-casing visible test inputs, `sys.exit(0)`, monkey-patching `assert`/`==`, catching all exceptions, printing expected strings |
| Cold start | Works from a base model | Needs a policy that already passes *sometimes* |
| Compute | One forward/backward per example | $G$ generations + $G$ sandboxed executions + backward |

**Reward hacking mitigations** (implement all of them before scaling RL):

- Run tests in a *separate* process from the candidate's top-level code where possible; hide test inputs (split tests into visible-in-prompt and hidden-for-reward sets).
- Reject candidates that import `os`, `sys`, `subprocess`, `builtins`, `inspect`, `unittest.mock`, or touch `__eq__` on builtins (static check before execution).
- Penalize/timeout infinite loops; give syntax errors a reward strictly below "runs but fails".
- Track pass rate on held-out tests (HumanEval+ style augmented tests; Liu et al., 2023) and stop when train reward rises but held-out pass rate does not.
- Keep the KL coefficient $\beta > 0$ so the policy stays close to fluent, idiomatic SFT behaviour.

### 1.4 Execution safety (read this before running anything)

`exec` on model output is arbitrary code execution. The reward function below uses a **child process + wall-clock timeout + resource limits**, which protects the trainer from crashes and hangs — **it is not a security sandbox**. For any real training run, execute inside a container or microVM with no network, read-only filesystem, a non-root user, and cgroup CPU/memory limits (e.g. Docker with `--network none --read-only --memory ... --pids-limit ...`, gVisor, or Firecracker), and treat all generated code as hostile.

### 1.5 Snippet: an execution-based reward function

```python
# ⚠ untrusted execution — see §1.4. POSIX only (uses `resource`).
import multiprocessing as mp

def _worker(candidate_src: str, tests: list[str], conn) -> None:
    import resource
    # Soft resource limits for the child (not a sandbox).
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))   # 1 GiB address space
    resource.setrlimit(resource.RLIMIT_CPU, (5, 5))              # 5 s CPU
    ns: dict = {"__name__": "__candidate__"}
    try:
        exec(compile(candidate_src, "<candidate>", "exec"), ns)
    except SyntaxError:
        conn.send(("syntax_error", 0)); return
    except BaseException:
        conn.send(("load_error", 0)); return
    passed = 0
    for t in tests:
        try:
            exec(t, ns)          # each test is an assert statement
            passed += 1
        except BaseException:
            pass
    conn.send(("ok", passed))

def execution_reward(candidate_src: str, tests: list[str], timeout_s: float = 6.0,
                     partial_credit: bool = True) -> float:
    """Reward in [-0.2, 1.0]:
       -0.2  syntax error   (worse than a runnable-but-wrong program)
       -0.1  timeout / crash on import
        p    fraction of tests passed (partial credit) or 1[all passed]
    """
    parent, child = mp.Pipe(duplex=False)
    proc = mp.get_context("fork").Process(target=_worker, args=(candidate_src, tests, child))
    proc.start()
    proc.join(timeout_s)
    if proc.is_alive():
        proc.kill(); proc.join()
        return -0.1
    if not parent.poll():
        return -0.1                       # killed by rlimit, segfault, etc.
    status, passed = parent.recv()
    if status == "syntax_error":
        return -0.2
    if status != "ok":
        return -0.1
    frac = passed / max(len(tests), 1)
    return frac if partial_credit else float(passed == len(tests))

if __name__ == "__main__":
    ref = ("def sum_even_squares(nums):\n    total = 0\n    for n in nums:\n"
           "        if n % 2 == 0:\n            total += n * n\n    return total\n")
    alt = "def sum_even_squares(xs):\n    return sum(x ** 2 for x in xs if not x & 1)\n"
    bug = "def sum_even_squares(xs):\n    return sum(x ** 2 for x in xs if x & 1)\n"
    loop = "def sum_even_squares(xs):\n    while True: pass\n"
    tests = ["assert sum_even_squares([]) == 0",
             "assert sum_even_squares([1, 2, 3, 4]) == 20",
             "assert sum_even_squares([-2, -3, 5]) == 4",
             "assert sum_even_squares([0, 7]) == 0"]
    for name, src in [("ref", ref), ("alt", alt), ("bug", bug), ("loop", loop)]:
        print(name, execution_reward(src, tests, timeout_s=2.0))
    # ref 1.0 | alt 1.0 | bug 0.25 | loop -0.1
```

Note the design choices: **partial credit** densifies the reward early in RL but is easier to game (pass the trivial tests, ignore the hard ones); switch to the binary reward once the policy's pass rate on the RL prompt set is comfortably above zero. Note also that the `bug` variant gets 0.25 because `sum_even_squares([]) == 0` holds vacuously — a reminder that weak tests leak reward.

---
## 2. Best-of-N Sampling with a Verifier vs. Process Supervision

Both approaches spend extra compute to choose *better* programs from the same model. They differ in **what is scored** (whole program vs. each step) and **when** (after generation vs. during it).

### 2.1 Best-of-N with an outcome verifier

Sample $N$ candidates $\{\hat y_i\}_{i=1}^N \sim \pi_\theta(\cdot \mid x)$ at temperature $T>0$ and return

$$
\hat y^{\star} = \arg\max_i \; V(x, \hat y_i)
$$

for some verifier $V$. Options, roughly in order of how much you should trust them:

1. **Execution against tests available at inference time** — e.g. the examples embedded in the docstring (HumanEval prompts usually contain some). Cheap, exact on what it checks, but those tests are few.
2. **Agreement / consensus.** Execute all candidates on a shared pool of inputs (possibly model-generated) and cluster by output behaviour; prefer large clusters. AlphaCode used behavioural clustering to choose submissions (Li et al., 2022); CodeT scores candidates by "dual execution agreement" with model-generated tests (Chen et al., 2022). This is the code analogue of majority voting / minimum-Bayes-risk decoding.
3. **Learned outcome reward model (ORM).** A classifier $V_\phi(x, \hat y) \approx P(\text{correct} \mid x, \hat y)$ trained on execution-labelled samples (in the spirit of Cobbe et al., 2021). Useful when no tests exist at inference time; vulnerable to being exploited by the policy if also used as an RL reward.

Selection quality is bounded by $\text{pass@}N$ (the oracle) from above and by $\text{pass@}1$ from below; a good verifier closes a large fraction of that gap. Scaling $N$ is embarrassingly parallel and requires **no training** — this is why it comes first among inference-time methods.

**Failure modes:** verifier and policy share blind spots (an ORM trained on the policy's own samples may rate a plausible-looking wrong program highly); with very large $N$, an imperfect verifier increasingly picks *adversarially good-looking* wrong answers; consensus fails when the majority is wrong in the same way (e.g. a common off-by-one).

### 2.2 Snippet: a Best-of-N selector

```python
# ⚠ untrusted execution — reuses execution_reward() from §1.5.
from collections import Counter
from typing import Callable, Optional

def behaviour_signature(src: str, fn_name: str, probe_inputs: list[tuple]) -> Optional[tuple]:
    """Outputs of the candidate on probe inputs; None if it fails to load.
    (Run this inside the same sandbox as execution_reward in real use.)"""
    ns: dict = {}
    try:
        exec(src, ns)
        f = ns[fn_name]
    except BaseException:
        return None
    outs = []
    for args in probe_inputs:
        try:
            outs.append(repr(f(*args)))
        except BaseException as e:
            outs.append(f"<{type(e).__name__}>")
    return tuple(outs)

def best_of_n(candidates: list[str], visible_tests: list[str], fn_name: str,
              probe_inputs: list[tuple],
              orm_score: Callable[[str], float] = lambda s: 0.0) -> str:
    """Rank by (visible-test pass rate, behavioural-cluster size, ORM score)."""
    sigs = [behaviour_signature(c, fn_name, probe_inputs) for c in candidates]
    cluster_size = Counter(s for s in sigs if s is not None)
    def key(i: int):
        exec_score = execution_reward(candidates[i], visible_tests, partial_credit=True)
        agree = cluster_size[sigs[i]] if sigs[i] is not None else 0
        return (exec_score, agree, orm_score(candidates[i]))
    return candidates[max(range(len(candidates)), key=key)]

if __name__ == "__main__":
    cands = [
        "def f(xs):\n    return sum(x*x for x in xs if x % 2 == 0)\n",
        "def f(xs):\n    return sum(x*x for x in xs if x % 2)\n",            # wrong
        "def f(xs):\n    t = 0\n    for x in xs:\n        t += x*x * (x % 2 == 0)\n    return t\n",
        "def f(xs):\n    return sum(x*x for x in xs)\n",                    # wrong
    ]
    visible = ["assert f([]) == 0"]                                         # weak on purpose
    probes = [([1, 2, 3, 4],), ([-2, 5],), ([0],)]
    print(best_of_n(cands, visible, "f", probes))
    # All four pass the weak visible test; the two correct candidates form the
    # largest behavioural cluster (size 2), so one of them is selected.
```

### 2.3 Process supervision (PRMs)

A **process reward model** scores each intermediate step $s_k$ of a solution, $r_k = \text{PRM}(x, s_{1..k}) \approx P(\text{prefix } s_{1..k} \text{ can still lead to a correct solution})$. The outcome-vs-process comparison was studied by Uesato et al. (2022) and, at scale with human step labels, by Lightman et al. (2023, "Let's Verify Step by Step"), who found process supervision outperformed outcome supervision for selecting solutions on MATH. Math-Shepherd (Wang et al., 2023) replaced human labels with **Monte-Carlo rollouts**: a step's label is the fraction of completions from that prefix that reach a correct final answer — an idea that transfers directly to code, where "correct" = "passes tests".

What counts as a "step" in code is a design decision: a line, a statement, a logical block (e.g. "parse input", "sort", "handle even case"), or a step of a natural-language plan preceding the code. Logical blocks work better than lines; lines are too fine for the PRM to judge.

PRM scores can be used for (a) **reranking** completed candidates (aggregate by `min` or product of step scores), (b) **step-level beam search / MCTS**, expanding only prefixes with high $r_k$, and (c) **dense RL rewards**.

### 2.4 Worked example: intermediate-step rewards

Intent: *"Return the median of a list of numbers. For an even-length list, return the mean of the two middle values."* Hidden tests: `median([1, 3, 3, 6]) == 3.0`, `median([1, 2, 2, 9]) == 2.0`, `median([1, 1, 5, 7]) == 3.0`, `median([2, 2, 2]) == 2`.

The model builds the solution in five logical steps. Step 1 contains an early, subtle bug: `set()` silently deduplicates.

| Step | Code added | Locally plausible? | **ORM** (outcome only) | **PRM** score *(illustrative)* | MC-rollout estimate: P(pass \| prefix) *(illustrative, 16 rollouts)* |
|---|---|---|---|---|---|
| 1 | `s = sorted(set(xs))` | Yes | — | **0.18** ← flagged | 3/16 ≈ 0.19 (only completions that discard `s` and re-sort `xs` recover) |
| 2 | `n = len(s)` | Yes | — | 0.17 | 2/16 |
| 3 | `mid = n // 2` | Yes | — | 0.16 | 2/16 |
| 4 | `if n % 2: return s[mid]` | Yes | — | 0.15 | 2/16 |
| 5 | `return (s[mid - 1] + s[mid]) / 2` | Yes | **0** | 0.14 | 0/1 (terminal: tests fail) |

Execution of the finished program against the hidden tests: `median([1, 3, 3, 6])` → `s = [1, 3, 6]`, returns `3` (accidentally right, `3 == 3.0`); `median([1, 2, 2, 9])` → `s = [1, 2, 9]`, returns `2` (accidentally right again); `median([1, 1, 5, 7])` → `s = [1, 5, 7]`, returns `5`, expected `3.0` — **fails**; `median([2, 2, 2])` → `s = [2]`, returns `2` — passes. Three of four tests pass: a textbook *subtle* bug that a weaker test suite would have missed entirely.

- **ORM view:** one terminal label, `0` (or 0.75 with partial credit). It says *that* the program is wrong, not *where*. Steps 2–5 — which are all correct given their input — receive the same blame as step 1 in an outcome-RL update.
- **PRM view:** the score collapses at step 1 and stays low; under the "first error" labelling convention used by Lightman et al., step 1 is labelled negative and later steps are not further evaluated. The gradient (or the search) is targeted at the one decision that matters. A step-level beam search would have pruned the `set()` prefix and expanded `s = sorted(xs)` instead.

The corrected step 1 (`s = sorted(xs)`) yields MC estimates near 1.0 for every subsequent step, and the same steps 2–5 then pass all tests — showing that steps 2–5 were never the problem.

### 2.5 Snippet: Monte-Carlo step labels and PRM-guided selection

```python
from typing import Callable

def mc_step_values(steps: list[str], complete: Callable[[str, int], list[str]],
                   reward: Callable[[str], float], k: int = 16) -> list[float]:
    """Math-Shepherd-style labels: value of prefix s_1..s_j = mean reward of k
    completions sampled from that prefix. `complete(prefix, k)` samples k full
    programs that start with `prefix`; `reward(program)` executes the tests."""
    values = []
    for j in range(1, len(steps) + 1):
        prefix = "\n".join(steps[:j])
        rollouts = complete(prefix, k)
        values.append(sum(reward(p) for p in rollouts) / len(rollouts))
    return values

def first_error_labels(values: list[float], threshold: float = 0.5) -> list[int]:
    """Binary PRM training labels: 1 until the first step whose value drops
    below threshold, 0 at that step, then stop (truncate) — 'first error' convention."""
    labels = []
    for v in values:
        labels.append(int(v >= threshold))
        if v < threshold:
            break
    return labels

def prm_aggregate(step_scores: list[float], how: str = "min") -> float:
    if how == "min":
        return min(step_scores)
    prod = 1.0
    for s in step_scores:
        prod *= s
    return prod

# With the worked example above:
values = [3/16, 2/16, 2/16, 2/16, 0.0]
print(first_error_labels(values))             # [0]  -> step 1 is the first error
print(prm_aggregate([0.18, 0.17, 0.16, 0.15, 0.14]))   # 0.14 (min)
```

### 2.6 Comparison

| | Best-of-N + outcome verifier | Process supervision (PRM) |
|---|---|---|
| Label cost | Free with tests (execution) / cheap for ORM | Expensive: human step labels, or $k$ rollouts *per step* for MC labels |
| Credit assignment | Whole program | Per step; localizes the error |
| Inference cost | $N$ full generations | Can be *lower* than BoN at equal accuracy if search prunes early, but needs PRM calls per step |
| Robustness | Exact when tests exist; ORM is hackable | PRM is a learned model: also hackable; MC labels are noisy (a bad prefix can be rescued by a lucky rollout, as in step 1 above) |
| Code-specific wrinkle | Execution is a near-perfect verifier when good tests exist | "Step" boundaries are ambiguous in code; many bugs are only visible at runtime |
| When to use | Always, first | After outcome RL plateaus; for long, multi-function or multi-file tasks |

**Recommendation:** for single-function intent→code at 7B scale, execution-filtered Best-of-N captures most of the available inference-time gain. Invest in a PRM only once outcome RL has saturated and failures are dominated by long programs where an early design decision dooms the rest.

---

## 3. Supervised Fine-Tuning on Docstring-to-Function Pairs Filtered by Compilation and Semgrep

### 3.1 Why docstring→function pairs

Public code already contains millions of human-written (intent, implementation) pairs: a function's docstring is a natural-language statement of intent, and its body is the implementation. HumanEval prompts are *exactly* a signature plus docstring (Chen et al., 2021), so this format aligns training with the evaluation interface. Labels are free; precision is high once filtered.

### 3.2 Extraction from The Stack

The Stack (Kocetkov et al., 2022) and The Stack v2 (Lozhkov et al., 2024) are permissively licensed, deduplicated source-code corpora from BigCode. Respect their terms of use, license metadata and opt-out process; keep provenance (repo, path, license) for every extracted pair.

Pipeline for each Python file:

1. `ast.parse` the file (drop on failure — this also catches Python 2 code).
2. For each `FunctionDef` / `AsyncFunctionDef` with a docstring: extract `signature`, `docstring`, `body` (body with docstring removed), and the names the body references.
3. Heuristic filters: docstring has ≥ ~5 words and isn't boilerplate (`"""TODO"""`, auto-generated Sphinx stubs); body isn't `pass` / `raise NotImplementedError`; body length within bounds; body doesn't rely on `self` (or keep methods but include the class context); body's free names are resolvable from builtins/stdlib imports in the file (self-containedness).
4. **Compilation check:** the reconstructed function compiles standalone (`compile(src, ..., "exec")`).
5. **Semgrep check:** drop functions with security findings (see §3.4).
6. **Deduplication:** exact (hash of normalized AST dump) then near-duplicate (MinHash/LSH over token shingles).
7. **Decontamination:** drop pairs whose docstring or body has high n-gram overlap with HumanEval / MBPP / HumanEval+ prompts and canonical solutions (HumanEval-style problems and their solutions *are* on GitHub).

### 3.3 Snippet: extraction + compilation filter

```python
import ast, copy, hashlib

def extract_pairs(file_src: str) -> list[dict]:
    try:
        tree = ast.parse(file_src)
    except (SyntaxError, ValueError):
        return []
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        doc = ast.get_docstring(node, clean=True)
        if not doc or len(doc.split()) < 5:
            continue
        body = node.body[1:]                                  # drop the docstring expr
        if not body or all(isinstance(s, ast.Pass) for s in body):
            continue
        if any(isinstance(s, ast.Raise) for s in body) and len(body) == 1:
            continue                                          # NotImplementedError stubs
        stub = copy.copy(node)                                # shallow copy, then strip
        stub.body, stub.decorator_list = [ast.Pass()], []
        signature = ast.unparse(stub).splitlines()[0]         # 'def f(a: int) -> int:'
        body_src = "\n".join("    " + line
                             for s in body for line in ast.unparse(s).splitlines())
        full = f'{signature}\n    """{doc}"""\n{body_src}\n'
        try:
            compile(full, "<pair>", "exec")                   # compilation filter
        except SyntaxError:
            continue
        out.append({
            "signature": signature, "docstring": doc, "body": body_src,
            "ast_hash": hashlib.sha256(ast.dump(ast.parse(full)).encode()).hexdigest(),
        })
    return out
```

`ast.unparse` normalizes formatting and drops comments; if comments matter for your corpus, slice the original source with `ast.get_source_segment` instead. Note that `compile()` only proves *syntactic* validity; `from foo import bar` that does not exist, or a call to an undefined helper, still compiles. That is why step 3's free-name check exists, and why §5 adds execution.

### 3.4 Semgrep as a static-analysis filter

[Semgrep](https://semgrep.dev) runs pattern-based rules over source. As a *data* filter it removes training examples that would teach the model insecure or poor idioms: `eval`/`exec` on inputs, `pickle.loads` on untrusted data, `subprocess(..., shell=True)`, `yaml.load` without a safe loader, hard-coded secrets, weak hashes for security purposes, SQL built by string formatting, `requests` with `verify=False`, and so on (the community Python rulesets map many rules to CWE identifiers). Choose rulesets deliberately (e.g. `p/python`, `p/security-audit`), pin their versions, and log which rule dropped each sample so the filter's effect is auditable.

```python
# Requires the `semgrep` CLI (pip install semgrep). Batch many files per call in practice.
import json, os, subprocess, tempfile

def semgrep_findings(sources: dict[str, str], config: str = "p/python") -> dict[str, list[str]]:
    """Map sample-id -> list of Semgrep rule ids that fired."""
    with tempfile.TemporaryDirectory() as d:
        for sid, src in sources.items():
            with open(os.path.join(d, f"{sid}.py"), "w") as fh:
                fh.write(src)
        proc = subprocess.run(
            ["semgrep", "scan", "--config", config, "--json", "--quiet", "--metrics=off", d],
            capture_output=True, text=True, check=False)
        report = json.loads(proc.stdout or "{}")
    hits: dict[str, list[str]] = {sid: [] for sid in sources}
    for r in report.get("results", []):
        sid = os.path.splitext(os.path.basename(r["path"]))[0]
        if r.get("extra", {}).get("severity") in {"ERROR", "WARNING"}:
            hits[sid].append(r["check_id"])
    return hits

def keep(sample_id: str, hits: dict[str, list[str]]) -> bool:
    return not hits.get(sample_id)
```

### 3.5 Snippet: minimal SFT data formats

Completion-style (matches HumanEval's "complete this function" interface; loss only on the completion):

```json
{"prompt": "def running_max(xs: list[int]) -> list[int]:\n    \"\"\"Return a list whose i-th element is the maximum of xs[:i+1].\n    >>> running_max([1, 3, 2, 5])\n    [1, 3, 3, 5]\n    \"\"\"\n", "completion": "    out, cur = [], float(\"-inf\")\n    for x in xs:\n        cur = max(cur, x)\n        out.append(cur)\n    return out\n", "meta": {"source": "the-stack-v2", "repo": "<owner>/<repo>", "path": "<path>", "license": "<spdx-id>"}}
```

Chat-style (for an instruction-following model; the intent is rephrased away from docstring conventions — see §5):

```json
{"messages": [{"role": "system", "content": "You write correct, self-contained Python."}, {"role": "user", "content": "Write running_max(xs) that returns the running maximum of a list of ints."}, {"role": "assistant", "content": "```python\ndef running_max(xs: list[int]) -> list[int]:\n    out, cur = [], float(\"-inf\")\n    for x in xs:\n        cur = max(cur, x)\n        out.append(cur)\n    return out\n```"}]}
```

```python
# Building the completion-style record from an extracted pair; mask the prompt in the loss.
def to_sft_record(pair: dict) -> dict:
    doc = pair["docstring"].replace("\n", "\n    ")
    prompt = f'{pair["signature"]}\n    """{doc}\n    """\n'
    return {"prompt": prompt, "completion": pair["body"] + "\n"}

# Loss masking (framework-agnostic): labels = [-100]*len(prompt_ids) + completion_ids
```

### 3.6 Strengths and failure modes

**Strengths:** free, abundant, human-written labels; high precision after compile + Semgrep + dedup; exactly the HumanEval interface; cheap (no generation, no execution); teaches idiomatic library usage.

**Failure modes:**

- **Distribution shift — docstrings are not user intents.** Docstrings are written by the implementer, after the fact, often describing *how* ("Iterates over the cache and evicts stale keys") or restating the name ("Gets the user."). Real users state *what*, underspecify, and mix in constraints. A model trained only here does well on HumanEval-style prompts and worse on conversational requests.
- **Recall loss.** Requiring docstrings + self-containedness + clean Semgrep discards the vast majority of functions — including undocumented but algorithmically rich code. (§6 addresses this.)
- **No correctness signal.** Compiling ≠ working. Repos contain buggy functions with confident docstrings.
- **Semgrep is a pattern matcher.** It has false positives (dropping fine code, e.g. `eval` in a sandboxed calculator) and false negatives (it does not prove absence of vulnerabilities). Treat it as a quality prior, not a guarantee.
- **Contamination.** HumanEval-like problems are common on GitHub; skipping decontamination inflates the sanity check.
- **Context dependence.** Methods referencing `self.*` or module-level helpers produce completions that cannot be understood from the prompt alone; either include context or drop them.

### 3.7 Illustrative anchors: five real pairs from The Stack v2

> **Samples file:** [`samples/stack-v2-docstring-pairs.jsonl`](../samples/stack-v2-docstring-pairs.jsonl) — five docstring→function pairs, one JSON object per line with the fields `docstring`, `function`, `source_repo` and `license`.
>
> These five pairs are **illustrative anchors, not the training corpus.** They exist to make the record format and the "short, self-contained, compiles on Python 3.10" bar concrete. Training uses the full filtered extraction described in §3.2.

How the samples were obtained: file lists (blob ids, repository names, detected licenses) came from [`HuggingFaceTB/stack-edu`](https://huggingface.co/datasets/HuggingFaceTB/stack-edu) (Python config), which is filtered from The Stack v2. The file contents were then fetched from the Software Heritage S3 bucket (`https://softwareheritage.s3.amazonaws.com/content/<blob_id>`), and each blob's SHA-1 was checked against its `blob_id`. The functions are copied verbatim from those blobs. The `bigcode/the-stack-v2*` datasets are gated and were not used. Each sample's `license` is the single SPDX identifier Stack-Edu's license detection reported for that file; this is detection metadata, not legal advice.

Selection constraints: top-level functions with a docstring of at least six words, fewer than 15 lines, no decorators, and only stdlib dependencies. Each function was checked with `compile()`, parsed with `ast.parse(..., feature_version=(3, 10))`, executed in an empty namespace, and checked to have no free names beyond builtins, its parameters and its own imports. All five also passed under CPython 3.10.22. Samples were picked to cover numeric code, string manipulation, data structures, edge-case handling and stdlib use. Docstrings can be imperfect descriptions of behaviour — the stdlib-using sample (`lower_list`) also strips punctuation, which its docstring does not mention — exactly the docstring-vs-intent gap discussed in §3.6.

```python
import json

with open("samples/stack-v2-docstring-pairs.jsonl") as fh:
    for line in fh:
        pair = json.loads(line)
        compile(pair["function"], "<sample>", "exec")          # every sample compiles
        print(pair["source_repo"], pair["license"], "->", pair["docstring"].splitlines()[0])
```

---

## 4. Intermediate Intent as a Human-Editable Plan Layer

§3 trains the model on `(docstring → code)`. That interface hides a lot of decisions inside the code tokens. This section adds an explicit, *editable* intermediate representation between the user's intent and the program, and describes how to synthesize supervision for it, how to filter that supervision, and what it changes in training and at inference time.

### 4.1 Why the jump from free-text intent to code is too large

Take the intent *"Return the median of a list of numbers."* A model that emits code directly must silently settle, inside the first few tokens and then consistently for the rest of the program:

| Decision | Options hidden in the code |
|---|---|
| Input contract | `list[int]` only, or any `Iterable[float]`? mutate the input or copy? |
| Edge cases | empty list → raise `ValueError`, return `None`, or return `0.0`? NaNs? one element? |
| Output schema | `float` always, or `int` when the median is integral? |
| Error handling | validate types, or let `TypeError` propagate? |
| Library choices | `statistics.median`, `numpy.median`, or manual sort (stdlib-only constraint)? |

These choices are **coupled** (library choice determines edge-case behaviour: `statistics.median([])` raises `StatisticsError`, `numpy.median([])` returns `nan` with a warning) and **entangled with syntax** (the decision to return `None` for empty input is a single `return` statement the user can only discover by reading code). Under cross-entropy (§1), the loss on those tokens is also indistinguishable from loss on cosmetic tokens, so the model gets no explicit pressure to represent the decision as a decision. Underspecified intent plus one-shot emission therefore yields a plausible-but-arbitrary resolution of each ambiguity, and the user can only correct it by re-prompting and hoping the model resolves the others the same way.

An explicit intermediate representation **separates *what is being decided* from *how it is expressed in syntax***. Ambiguity becomes visible as a line of text; resolution of that ambiguity becomes something that can be checked, changed, and logged.

### 4.2 Plan-then-code generation (and how it differs from a hidden scratchpad)

Let $x$ be the intent, $z$ the plan and $c$ the code. Direct generation models $p_\theta(c \mid x)$. Plan-then-code introduces $z$ as a latent variable and factorizes

$$
p_\theta(c \mid x) \;=\; \sum_{z} p_\theta(z \mid x)\, p_\theta(c \mid x, z) \;\approx\; p_\theta(\hat z \mid x)\, p_\theta(c \mid x, \hat z), \qquad \hat z \sim p_\theta(\cdot \mid x)
$$

In practice this is **two-stage decoding** $x \to \hat z \to c$: decode the plan (greedy or sampled), then decode the code conditioned on both. The sum over $z$ is never computed; the single-sample approximation is exactly what makes the plan a *stable object* that can be shown to a human and edited. Prompt-only plan-then-implement was studied for code by Jiang et al. (2023, "Self-planning Code Generation with Large Language Models"); here the plan is a trained, first-class output.

The plan is **plain text emitted before the code block**, in a fixed, parseable layout (headings for inputs / output / edge cases / libraries / steps, one bullet per decision). Two contrasts:

| | Hidden / ephemeral scratchpad | Plan as an artifact |
|---|---|---|
| Visibility | Discarded or hidden from the user | Shown; stored next to the example |
| Editability | None; regeneration re-samples the reasoning | Edit any bullet, regenerate code from it |
| Faithfulness | Not enforced; can be post-hoc rationalization | Measured and filtered (§4.4) |
| Training signal | Usually only the final answer is supervised | Plan tokens and code tokens are both supervised, separately masked (§4.5) |
| Cost | Reasoning tokens | Plan tokens, kept short (tens of lines), plus an optional human pause |

Plans are *decision records*, not step-by-step code in prose. A plan that restates every line of code adds length without adding information and defeats the purpose (the filter in §4.4 measures this).

### 4.3 Human editability as a first-class design goal

The plan must live as a **separate artifact**, e.g. a `plan.md` file or a structured `plan` field in the JSONL record, not in code comments and not in hidden tokens:

- **Comments are attached to code**, so editing them means editing code, which defeats the point; they also get stripped by formatters, linters and our own `ast.unparse` normalization (§3.3).
- **Hidden tokens cannot be shown or edited.** If the user cannot see the decision, they cannot change it.
- **A separate artifact is diffable and versionable.** Plan edits can be reviewed like any other text change, stored with the generated code, and reused as training data (§4.5).
- **It is the contract.** Tests, reviews and later regeneration can all refer to the plan rather than to the original free-text request.

Human-in-the-loop workflow:

1. The user submits the intent: *"Return the median of a list of numbers."*
2. The model emits a plan and **pauses**. The user sees: inputs `xs: list of int/float`; output `float`; edge case `empty list: raise ValueError`; library `none (sort manually)`.
3. The user edits two bullets: edge case → `empty list: return None`; library → ``statistics.median`` from the stdlib; and updates the dependent step.
4. The model regenerates code **from the revised plan alone**. The original intent need not be restated; if it is included, it may now be stale in places, and the model must prefer the plan wherever the two disagree (§4.5).

Because only the changed bullets differ, the user has expressed a precise change in two lines rather than rewriting a prompt and hoping everything else stays put.

### 4.4 Data synthesis: plans from existing `(docstring, code)` pairs

The pairs from §3 already contain the intent (docstring) and the implementation (code). Plan supervision is obtained by **back-filling the middle**:

1. **Generate.** Prompt a strong model with `(docstring, code)` and ask for a plan in the fixed layout: decisions the code *makes* (input types, edge-case behaviour that actually appears in the code, output schema, imports used, key steps) — described in prose, without pasting code. Ask it to flag behaviour that the docstring does not specify but the code fixes.
2. **Filter for plan faithfulness.** A plan generated *after seeing the code* can be a post-hoc rationalization: vague, wrong about what the code does, or silent on a decision that matters. Test it with a **plan-only re-derivation**: give a code generator *only* the plan and the signature (not the original code, and not the docstring), sample $k$ programs, and execute them against tests. Keep the record if the programs reproduce the original code's behaviour.
3. **Where the tests come from.** Existing unit tests if the repository has them; otherwise differential testing: run the original function on probe inputs (from a type-driven or model-written input generator, plus edge cases) and use its outputs as the oracle. Because the original code defines the oracle, a faithful plan must pin down *its* edge-case behaviour — which is exactly what makes the plan useful as an editable decision record.
4. **Reject plans that leak the answer.** If a plan reproduces long verbatim runs of the code, trivial pass rates say nothing; measure n-gram overlap between plan and code and drop high-overlap plans.
5. **Log** pass rate, copy ratio, and plan length in `meta` for ablation and weighting.

```python
# ⚠ untrusted execution — reuses execution_reward() from §1.5 (sandbox it, see §1.4).
import re
from typing import Callable

LLM = Callable[[str], str]

def ngram_overlap(plan_md: str, code: str, n: int = 6) -> float:
    """Fraction of the code's token n-grams that also appear verbatim in the plan."""
    tok = lambda t: re.findall(r"\w+|\S", t)
    pt, ct = tok(plan_md), tok(code)
    grams = lambda t: {tuple(t[i:i + n]) for i in range(len(t) - n + 1)}
    cg = grams(ct)
    return len(cg & grams(pt)) / len(cg) if cg else 0.0

def plan_faithfulness(plan_md: str, signature: str, tests: list[str], gen: LLM,
                      k: int = 8, max_copy: float = 0.3) -> dict:
    """Can a generator that sees ONLY the signature + plan (never the original code or
    docstring) re-derive code that passes the tests that the original code passes?"""
    prompt = f"<plan>\n{plan_md}</plan>\nImplement exactly this plan.\n{signature}\n"
    samples = [gen(prompt) for _ in range(k)]
    passes = [execution_reward(s, tests, partial_credit=False) == 1.0 for s in samples]
    copied = max((ngram_overlap(plan_md, s) for s in samples), default=0.0)
    return {"pass_rate": sum(passes) / k,
            "copy_ratio": copied,                       # high => plan is just code in disguise
            "keep": sum(passes) / k >= 0.5 and copied <= max_copy}
```

What the filter catches: **underspecified plans** (the generator makes a different choice, tests fail), **wrong plans** (the plan describes behaviour the code doesn't have), and **plans that are code in disguise** (high copy ratio). What it does *not* catch: behaviours the tests don't exercise. Test strength matters here exactly as in §5.1, so apply the same mutation-based check to the oracle where tests are generated. Run the same decontamination against HumanEval/MBPP as for every other stage (§3.2), and keep plan synthesis on pairs that already passed the §3 compile and Semgrep filters. Check the frontier model's terms of use before training on its outputs.

### 4.5 Training format and inference UX

**From pairs to triples.** SFT records change from `(intent, code)` to `(intent, plan, code)`. Each triple yields two supervised sequences, with loss only on the completion of each:

| Example | Prompt (no loss) | Completion (loss) | Objective |
|---|---|---|---|
| intent → plan | `<intent>…</intent><plan>` | plan text, `</plan>` | $-\log p_\theta(z \mid x)$ |
| (intent, plan) → code | `<intent>…</intent><plan>…</plan><code>` | code, `</code>` | $-\log p_\theta(c \mid x, z)$ |

Both can be packed into one sequence with a mask over the intent span (and, if desired, no mask over plan and code), which gives $\mathcal{L} = -\log p_\theta(z \mid x) - \log p_\theta(c \mid x, z)$. Keep the plan-token weight modest so that long plans do not dominate the loss.

**Train on edited plans, or the model will ignore edits.** If every training example has a plan that is perfectly consistent with its intent, the cheapest strategy for the model is to attend to the intent and treat the plan as decoration. To make plans *binding*:

- **Synthesize edits.** Take a faithful record, ask a model to apply a realistic edit to the plan (change an edge case, swap a library, add a constraint), regenerate code from the edited plan, and verify it: run the original tests where the edit doesn't affect them, and use tests adjusted for the edit where it does (e.g. `median([]) is None`). Keep only verified `(intent, edited plan, new code)` triples, tagged `meta.edit = true`.
- **Keep the stale intent in some examples.** The original intent now disagrees with the plan; the target code follows the plan. Also include examples with the intent omitted entirely (the regeneration prompt below).
- **Loss on code only for these examples.** The edited plan is a human input, not something the model should learn to produce, so mask it.
- **Measure obedience.** Track the fraction of edited-plan test cases satisfied (edit adherence) alongside HumanEval; a drop on HumanEval with high edit adherence is acceptable at some stages, the reverse is a warning that the plan is being ignored.

**Inference UX.** (1) Generate from `<intent>` until `</plan>`; (2) stop and present `plan.md` for approval or editing; (3) on approval, generate the code with the (possibly edited) plan in the prompt; (4) store `plan.md` next to the code. For non-interactive use (benchmarks, RL rollouts), skip the pause and sample the plan automatically; evaluate HumanEval both ways to show the plan layer is not hurting automatic mode. Because later stages (§1 RL, §2 Best-of-N) score the final program, they apply unchanged to the two-stage output; with a plan present, you can additionally apply Best-of-N over *plans* (cheap to inspect) before sampling code, or a step-level scorer (§2.3) over plan bullets.

### 4.6 Snippet: schema, plan.md rendering and prompt templates

```python
"""Plan-layer data schema + prompt templates (stdlib only; no model calls)."""
import json
from dataclasses import dataclass, field, asdict

PLAN_FIELDS = ("inputs", "output", "edge_cases", "libraries", "steps")   # structured plan keys

@dataclass
class PlanRecord:
    intent: str                                  # free-text request (x)
    plan: dict                                   # structured plan (z): PLAN_FIELDS -> list[str]
    code: str                                    # target program (c)
    meta: dict = field(default_factory=dict)     # provenance, faithfulness score, edit flag, ...

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(line: str) -> "PlanRecord":
        return PlanRecord(**json.loads(line))

def render_plan_md(plan: dict) -> str:
    """The human-editable artifact (plan.md). One bullet per decision, stable headings."""
    parts = []
    for key in PLAN_FIELDS:
        parts.append(f"## {key.replace('_', ' ').title()}")
        parts += [f"- {item}" for item in plan.get(key, [])]
        parts.append("")
    return "\n".join(parts).strip() + "\n"

def parse_plan_md(md: str) -> dict:
    """Inverse of render_plan_md, so a human edit of plan.md round-trips to structured form."""
    plan, key = {k: [] for k in PLAN_FIELDS}, None
    for line in md.splitlines():
        if line.startswith("## "):
            key = line[3:].strip().lower().replace(" ", "_")
        elif line.startswith("- ") and key in plan:
            plan[key].append(line[2:].strip())
    return plan

# ---- prompt templates -------------------------------------------------------
PLAN_PROMPT = "<intent>\n{intent}\n</intent>\n<plan>\n"                       # x -> z
CODE_PROMPT = PLAN_PROMPT + "{plan_md}</plan>\n<code>\n"                     # (x, z) -> c
REGEN_PROMPT = "<plan>\n{plan_md}</plan>\n<code>\n"                          # edited z -> c (no intent)

def training_examples(rec: PlanRecord) -> list[dict]:
    """One triple -> two SFT examples; loss is applied only to `completion`."""
    plan_md = render_plan_md(rec.plan)
    return [
        {"prompt": PLAN_PROMPT.format(intent=rec.intent),
         "completion": plan_md + "</plan>\n", "task": "intent_to_plan"},
        {"prompt": CODE_PROMPT.format(intent=rec.intent, plan_md=plan_md),
         "completion": rec.code + "</code>\n", "task": "plan_to_code"},
    ]

def edited_plan_example(original: PlanRecord, edited_plan: dict, new_code: str,
                        keep_stale_intent: bool = True) -> dict:
    """Train the model to obey the edited plan even when the intent text is now stale."""
    plan_md = render_plan_md(edited_plan)
    prompt = (CODE_PROMPT.format(intent=original.intent, plan_md=plan_md) if keep_stale_intent
              else REGEN_PROMPT.format(plan_md=plan_md))
    return {"prompt": prompt, "completion": new_code + "</code>\n", "task": "edited_plan_to_code"}

if __name__ == "__main__":
    rec = PlanRecord(
        intent="Return the median of a list of numbers.",
        plan={"inputs": ["`xs`: list of int/float"],
              "output": ["float; mean of the two middle values for even length"],
              "edge_cases": ["empty list: raise ValueError"],
              "libraries": ["none (sort manually)"],
              "steps": ["sort a copy of `xs`", "pick middle element(s)", "average if even length"]},
        code=("def median(xs):\n    if not xs:\n        raise ValueError('empty')\n"
              "    s = sorted(xs)\n    n = len(s)\n    mid = n // 2\n"
              "    return float(s[mid]) if n % 2 else (s[mid - 1] + s[mid]) / 2\n"),
        meta={"source": "illustrative", "faithfulness": None})

    # 1. JSONL round-trip and the two training examples
    assert PlanRecord.from_json(rec.to_json()) == rec
    ex_plan, ex_code = training_examples(rec)
    assert ex_plan["prompt"].endswith("<plan>\n") and ex_code["prompt"].endswith("<code>\n")

    # 2. Human edits plan.md: change an edge case and swap the library choice
    md = render_plan_md(rec.plan)
    edited_md = (md.replace("- empty list: raise ValueError", "- empty list: return None")
                   .replace("- none (sort manually)", "- `statistics.median` from the stdlib"))
    edited_plan = parse_plan_md(edited_md)
    assert edited_plan["edge_cases"] == ["empty list: return None"]
    edited_plan["steps"] = ["return `statistics.median(xs)`, or None for an empty list"]  # keep steps consistent
    edited_md = render_plan_md(edited_plan)

    # 3. Regeneration prompt: built from the edited plan only (no need to restate the intent)
    print(REGEN_PROMPT.format(plan_md=render_plan_md(edited_plan)))

    # 4. A code target that satisfies the edited plan, used as an edited-plan training example
    new_code = ("import statistics\n\ndef median(xs):\n    return statistics.median(xs) if xs else None\n")
    ex_edit = edited_plan_example(rec, edited_plan, new_code)
    ns_old, ns_new = {}, {}
    exec(rec.code, ns_old); exec(new_code, ns_new)
    assert ns_old["median"]([3, 1, 2]) == 2.0 and ns_new["median"]([3, 1, 2]) == 2
    assert ns_new["median"]([]) is None
    try:
        ns_old["median"]([])
    except ValueError:
        pass
    else:
        raise AssertionError("original plan requires ValueError")
    print(json.dumps(ex_edit)[:120] + " ...")
    print("OK")
```

The JSONL record produced by `to_json()` for the example looks like this (wrapped for readability; it is one line in the file):

```json
{"intent": "Return the median of a list of numbers.",
 "plan": {"inputs": ["`xs`: list of int/float"], "output": ["float; mean of the two middle values for even length"],
          "edge_cases": ["empty list: raise ValueError"], "libraries": ["none (sort manually)"],
          "steps": ["sort a copy of `xs`", "pick middle element(s)", "average if even length"]},
 "code": "def median(xs):\n    if not xs:\n        raise ValueError('empty')\n    ...",
 "meta": {"source": "illustrative", "faithfulness": null}}
```

### 4.7 Trade-offs and failure modes

| Risk | Detail | Mitigation |
|---|---|---|
| Plan–code inconsistency | The code ignores the plan, or the plan silently contradicts the intent | Faithfulness filter (§4.4); edited-plan training (§4.5); measure edit adherence |
| Post-hoc rationalization | Plans written after seeing code sound plausible but add nothing | Plan-only re-derivation test; drop high-copy plans |
| Over-long plans | Plan tokens dominate loss and latency | Fixed layout, bullet caps, loss weight on plan tokens |
| Plan errors propagate | A wrong plan makes correct code impossible | Sample several plans; show plan to the human; verify downstream with execution (§1.5) |
| Edit synthesis bias | Synthetic edits are easier than real ones | Mix edits from several generator models; audit a sample by hand; later collect real edits from users |
| Added cost | One more generation per example and a human pause | Optional pause; automatic mode for benchmarks and RL |

---

---

## 5. The Self-Instruct Loop (Generate Questions, Generate Solutions, Filter by Passing Tests)

### 5.1 The flywheel

Self-Instruct (Wang et al., 2022) bootstraps instruction data from a model's own generations, seeded by a small pool of examples. For code, the most effective variant seeds from **real code**: OSS-Instruct (Magicoder; Wei et al., 2023) shows the model a random open-source snippet and asks it to invent a problem *inspired by* it, which injects the diversity of real-world code into the synthetic intents. Unlike general self-instruct, code gives us an automatic correctness oracle — execution — so the loop can reject bad samples instead of trusting them.

One iteration:

```
seed snippet (The Stack) ──► [LLM] write a self-contained problem statement (intent)
                                    │
                    ┌───────────────┴────────────────┐
                    ▼                                ▼
     [LLM] sample K candidate solutions   [LLM, separate prompt] write unit tests
                    │                                │
                    └──────────► execute ◄───────────┘
                                    │
          keep (intent, solution) if: tests are non-trivial (kill mutants),
          ≥1 solution passes, solutions agree on behaviour, not contaminated
                                    │
                                    ▼
                     add to SFT pool ──► fine-tune ──► next iteration
```

Key design choices:

- **Generate tests independently of solutions** (separate prompt, ideally before seeing any solution), otherwise tests encode the solution's bugs.
- **Rejection sampling with agreement:** sample $K$ solutions; keep problems where passing solutions also agree with each other on extra probe inputs (CodeT-style dual agreement). Discard problems where *no* solution passes (bad problem or bad tests) and consider down-weighting ones where *all* pass trivially.
- **Test-strength check via mutation:** apply simple mutations to a passing solution (flip a comparison, off-by-one a constant, swap `and`/`or`). If the tests still pass on most mutants, the tests are too weak — discard or regenerate them.
- **Iterate:** after each SFT round, the stronger model produces harder problems and higher pass rates (rejection-sampling fine-tuning / expert iteration). Track diversity each round.

### 5.2 Failure modes

| Failure | Symptom | Mitigation |
|---|---|---|
| Tautological / weak tests | `assert f([]) == []`; tests that call the function but assert nothing; tests copied from the solution's output | Mutation score threshold; require ≥ N asserts with distinct inputs; generate tests before solutions |
| Wrong tests | Correct solutions rejected; incorrect ones accepted when tests and solution share the same misconception | Agreement across multiple independently sampled solutions and test sets; spot-audit a sample by hand |
| Diversity collapse | Problems converge on a few templates (string reversal, Fibonacci, two-sum); embedding clusters shrink each round | Seed from real code (OSS-Instruct); dedup problems by embedding/MinHash; cap per-cluster counts; track topic/library histograms |
| Difficulty collapse | Only easy problems survive the filter (they are the ones the model can solve) | Keep problems with low-but-nonzero pass rate; upweight them |
| Benchmark contamination | The generator reproduces HumanEval/MBPP problems it memorized | n-gram / embedding decontamination against HumanEval, HumanEval+, MBPP (prompts *and* canonical solutions) every round |
| Model-specific bias | Data inherits the generator's style and blind spots | Mix with human-written data (§3); use a different/stronger generator for problems than for solutions when possible |
| Licensing / terms | Synthetic data produced by a model whose terms restrict training use | Check the generator model's license before using its outputs for training |

### 5.3 Snippet: one iteration of the loop

```python
# ⚠ untrusted execution — uses execution_reward() and behaviour_signature() from §1.5 / §2.2.
import ast, copy, re
from typing import Callable

LLM = Callable[[str], str]           # prompt -> text (plug in any inference client)

def ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    toks = re.findall(r"\w+", text.lower())
    return {tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)}

def is_contaminated(text: str, benchmark_ngrams: set, n: int = 13) -> bool:
    return bool(ngrams(text, n) & benchmark_ngrams)

_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
         ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.And: ast.Or, ast.Or: ast.And}

def _sites(tree: ast.AST) -> list[ast.AST]:
    return [n for n in ast.walk(tree)
            if isinstance(n, (ast.Compare, ast.BoolOp))
            or (isinstance(n, ast.Constant) and type(n.value) is int)]

def mutants(src: str) -> list[str]:
    """AST-level mutants: flip one comparison / boolean operator, or bump one int constant."""
    tree, out = ast.parse(src), []
    for k in range(len(_sites(tree))):
        t = copy.deepcopy(tree)
        node = _sites(t)[k]                           # ast.walk order is deterministic
        if isinstance(node, ast.Compare):
            node.ops[0] = _SWAP.get(type(node.ops[0]), type(node.ops[0]))()
        elif isinstance(node, ast.BoolOp):
            node.op = _SWAP[type(node.op)]()
        else:
            node.value += 1
        mutated = ast.unparse(t)
        if mutated != ast.unparse(tree):
            out.append(mutated)
    return out

def mutation_kill_rate(solution: str, tests: list[str]) -> float:
    ms = mutants(solution)
    if not ms:
        return 1.0                                   # nothing to mutate; don't penalize
    killed = sum(execution_reward(m, tests, partial_credit=False) < 1.0 for m in ms)
    return killed / len(ms)

def self_instruct_step(seed_snippet: str, llm: LLM, benchmark_ngrams: set,
                       k_solutions: int = 8, min_kill_rate: float = 0.6,
                       probe_gen: Callable[[str], list[tuple]] | None = None) -> dict | None:
    intent = llm("Here is some real-world code:\n" + seed_snippet +
                 "\nWrite a NEW, self-contained Python programming problem inspired by it. "
                 "Specify the function name and signature. Do not include a solution.")
    if is_contaminated(intent, benchmark_ngrams):
        return None
    test_src = llm("Write 6-10 Python assert statements, one per line, testing a correct "
                   "solution to this problem. Cover edge cases. Do not write the solution.\n" + intent)
    tests = [l.strip() for l in test_src.splitlines() if l.strip().startswith("assert ")]
    if len(tests) < 4:
        return None
    sols = [llm("Solve this problem. Return only Python code.\n" + intent) for _ in range(k_solutions)]
    passing = [s for s in sols if execution_reward(s, tests, partial_credit=False) == 1.0]
    if not passing:
        return None                                   # unsolvable, or tests are wrong
    if mutation_kill_rate(passing[0], tests) < min_kill_rate:
        return None                                   # tests too weak to trust
    m = re.search(r"def\s+(\w+)\s*\(", passing[0])
    if m and probe_gen and len(passing) > 1:          # passing solutions must agree on probes
        probes = probe_gen(intent)                    # e.g. LLM- or type-driven random inputs
        if len({behaviour_signature(s, m.group(1), probes) for s in passing}) > 1:
            return None                               # tests under-determine the behaviour
    best = min(passing, key=len)                      # simple tie-break; prefer concise
    if is_contaminated(best, benchmark_ngrams):
        return None
    fence = "`" * 3
    return {"messages": [{"role": "user", "content": intent},
                         {"role": "assistant", "content": f"{fence}python\n{best.strip()}\n{fence}"}],
            "meta": {"seed_len": len(seed_snippet), "pass_rate": len(passing) / k_solutions,
                     "n_tests": len(tests)}}
```

**Caveat on mutation testing:** some mutants are *semantically equivalent* to the original and can never be killed. In `clamp(x, lo, hi)` written as `if x <= lo: return lo`, flipping `<=` to `<` changes nothing (when `x == lo`, returning `x` or `lo` is identical). So the attainable kill rate is below 1.0 and problem-dependent: calibrate `min_kill_rate` on a few hundred human-checked problems, mutate several passing solutions rather than one, and treat the threshold as a soft filter.

Recording `pass_rate` per problem pays off later: problems with pass rate in roughly $(0, 0.8)$ are the most informative prompts for the RL stage (§1.1), because group-relative advantages are non-zero there.

---

## 6. SwallowCode's Transform-and-Retain Philosophy vs. Exclusionary Filtering

### 6.1 Exclusionary filtering

The dominant approach to curating code pre-training data is to **score and drop**: heuristic rules (line length, alphanumeric fraction, auto-generated markers), perplexity filters, linters, and learned quality classifiers trained on LLM annotations (e.g. the FineWeb-Edu / Stack-Edu family). Whatever falls below threshold is discarded. This is cheap per sample and easy to reason about, but it is lossy in a specific way: "low quality" scores correlate with *style* (no docstrings, bad names, global state, missing type hints) at least as much as with *algorithmic content*. A competent but ugly implementation of, say, a suffix automaton or an interval tree is likely to be thrown away, and with it a rare algorithm the model may see few other examples of.

### 6.2 SwallowCode: transform and retain

SwallowCode (Fujii et al., *Rewriting Pre-Training Data Boosts LLM Performance in Math and Code*, arXiv:2505.02881) frames the alternative explicitly. Its abstract contrasts "prior methods that rely on exclusionary filtering or limited transformations" with a **transform-and-retain** approach that "refines low-quality code, maximizing data utility". Concretely, the pipeline applied to Python files from `the-stack-v2-train-smol-ids` has four stages:

1. **Syntax-error filtering** — discard samples that fail Python's `compile()`.
2. **Pylint-based filtering** — discard samples scoring below 7.0 (on pylint's 0–10 scale), with an additional heuristic penalty for overly verbose comments.
3. **Style-Guided Code Rewriting (SGCR)** — an LLM (Llama-3.3-70B-Instruct) rewrites each snippet to conform to criteria derived from the Google Python Style Guide (descriptive naming, docstrings, type hints, modularity, …).
4. **Self-Contained Optimization Rewriting (SCOR)** — a second LLM pass that makes each snippet self-contained (resolving external dependencies), replaces inefficient algorithms with more efficient ones, and turns trivial snippets into meaningful, executable examples.

The paper reports that applying SGCR and SCOR in a single prompt tended to degrade rewrite quality, hence two separate passes. It also reports that LLM-based *quality-score filtering* (prompting the same 70B model to score snippets 0–10 and dropping low scorers) gave only modest gains over linter filtering (under 1 point on HumanEval/HumanEval+) and was not adopted, whereas rewriting gave the largest gains among the pipeline stages. Per the abstract, the resulting corpus is ≈16.1B tokens, and within a fixed 50B-token continual pre-training budget for Llama-3.1-8B, SwallowCode improved pass@1 by +17.0 on HumanEval and +16.1 on HumanEval+ relative to Stack-Edu. The authors note as a limitation that rewritten data may reflect the rewriter model's own preferences (e.g. naming). The dataset card on Hugging Face (`tokyotech-llm/swallow-code`) notes that a SwallowCode-v2 with an improved rewriting pipeline has since been released.

Two points are important to get right when applying this idea in our repo:

- **SwallowCode is not "no filtering".** It still *excludes* what is invalid (doesn't compile) or far below a lint bar; the transform-and-retain principle applies to the large middle band of valid-but-messy code. The right reading is "exclude only what cannot be repaired cheaply; transform the rest".
- **SCOR intentionally changes semantics at the margin** (e.g. algorithmic optimization, adding examples). SwallowCode targets *pre-training* data, where the goal is high-quality code to learn from, not a faithful copy of the original. If we reuse the rewritten code as (intent, solution) supervision, or want the rewrite to keep the original's behaviour, we need our own **semantic-drift guard** — the differential-testing step below is *our* addition, not part of the published SwallowCode pipeline.

### 6.3 Trade-offs

| | Exclusionary filtering | Transform-and-retain |
|---|---|---|
| Data retained | Small fraction of the raw corpus | Most valid code (after compile/lint exclusion) |
| Long-tail algorithms | Often lost with the "ugly" code | Kept, in cleaned-up form |
| Cost | Cheap (heuristics, small classifier) | Expensive: one or more LLM generations per sample, at corpus scale |
| Risk | Bias toward well-documented, popular-library code | Semantic drift; hallucinated APIs; homogenized style; rewriter's biases and errors baked into the corpus |
| Licensing | Original file, original license | Derived work of the original *and* subject to the rewriter model's output terms (SwallowCode is released under the Llama 3.3 Community License for this reason) |
| Best use | First-pass removal of invalid / unsafe / contaminated data | Turning the retained middle band into high-utility training text |

### 6.4 Snippet: exclusionary drop vs. transform-and-retain with a drift guard

```python
# ⚠ untrusted execution when differential testing. `rewrite` is any LLM call.
import ast
from typing import Callable

def exclusionary_filter(src: str, quality: Callable[[str], float], threshold: float = 7.0) -> str | None:
    try:
        compile(src, "<s>", "exec")
    except SyntaxError:
        return None
    return src if quality(src) >= threshold else None          # below bar -> dropped forever

def top_level_functions(src: str) -> set[str]:
    return {n.name for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}

def transform_and_retain(src: str, rewrite: Callable[[str], str],
                         probe_inputs: dict[str, list[tuple]],
                         min_lint: float, lint: Callable[[str], float]) -> tuple[str | None, str]:
    """Returns (sample, status). Exclude only what is invalid; rewrite the rest;
    keep the rewrite only if it is valid and behaviourally consistent where testable."""
    try:
        compile(src, "<orig>", "exec")
    except SyntaxError:
        return None, "excluded:syntax"                        # irreparable cheaply -> exclude
    new = rewrite(src)                                         # style + self-containment pass
    try:
        compile(new, "<new>", "exec")
    except SyntaxError:
        return src if lint(src) >= min_lint else None, "fallback:rewrite_invalid"
    shared = top_level_functions(src) & top_level_functions(new)
    for fn in shared:                                          # differential test (our addition)
        probes = probe_inputs.get(fn, [])
        if probes and behaviour_signature(src, fn, probes) != behaviour_signature(new, fn, probes):
            return src if lint(src) >= min_lint else None, f"fallback:drift_in_{fn}"
    status = "retained:verified" if any(probe_inputs.get(f) for f in shared) else "retained:unverified"
    return new, status
```

Logging the `status` lets you measure what fraction of the corpus is verified vs. unverified rewrites, and ablate them separately.

**Recommendation for this repo:** use exclusion only for invalid/unsafe/contaminated/licensing reasons; use SwallowCode-style rewriting for the retained middle band *if* the generation budget exists. For a first build, it is far cheaper to **consume the released SwallowCode corpus** (respecting its license) for an optional continual pre-training stage than to rerun rewriting at corpus scale.

---

## 7. Recommended Pipeline Order for a First Build (7B Model + HumanEval Sanity Check)

### 7.1 Ground rules for the sanity check

- **HumanEval** (Chen et al., 2021): 164 hand-written Python problems with hidden tests. Report `pass@1` (greedy decoding, or the unbiased estimator with $n$ samples at low temperature) and `pass@10` (unbiased estimator from $n \ge 20$ samples per problem at a higher temperature; Chen et al. used $T=0.2$ for pass@1 and $T=0.8$ for pass@100).
- Also report **HumanEval+** (EvalPlus; Liu et al., 2023), which adds many more tests per problem; a large gap between HumanEval and HumanEval+ means you are training toward weak tests.
- **It is a sanity check, not a target.** With 164 problems, one problem is ≈0.61 points, and the standard error of a pass rate near 50% is about $\sqrt{0.5 \cdot 0.5 / 164} \approx 3.9$ points. Do not tune hyperparameters on HumanEval; use MBPP (Austin et al., 2021) and a held-out slice of your own execution-verified data as the dev set.
- **Decontaminate every training set** (SFT, self-instruct, RL prompts) against HumanEval, HumanEval+, and MBPP prompts *and* canonical solutions before each stage.

```python
# Unbiased pass@k estimator (Chen et al., 2021): n samples, c correct.
from math import comb

def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)

print(pass_at_k(n=20, c=3, k=1))    # 0.15
print(pass_at_k(n=20, c=3, k=10))   # ~0.89
```

### 7.2 Base model

Start from a **7B-class code-pretrained base** rather than a general chat model: candidates include StarCoder2-7B (trained on The Stack v2, so its data lineage matches this repo's sources), or another openly licensed 7B code base (e.g. from the Qwen-Coder or DeepSeek-Coder families). Check each model's license and published data documentation; prefer one with a documented decontamination policy, and *measure* its HumanEval baseline yourself with your harness rather than relying on reported numbers.

### 7.3 The stages

| # | Stage | What you do | Why it goes here | HumanEval gate before moving on |
|---|---|---|---|---|
| 0 | **Harness & baseline** | Sandboxed executor (§1.4–1.5), pass@k evaluation on HumanEval / HumanEval+ / MBPP, decontamination n-gram index | Everything downstream depends on a trustworthy executor and an uncontaminated eval | Reproduce the base model's pass@1 within noise across two runs; executor handles timeouts/crashes |
| 1 | **Base curation & decontamination** | Python subset of The Stack v2 → license/opt-out filtering → `compile()` → dedup (exact + MinHash) → Semgrep → decontamination. *Optional:* short continual pre-training on curated data or released SwallowCode (§6) | Every later stage mines or seeds from this corpus; contamination introduced here silently inflates every later number | If continual pre-training is done: base pass@1 does not drop; otherwise just confirm 0 overlaps with benchmark n-grams |
| 2 | **Docstring SFT** (§3) | Fine-tune on compile+Semgrep-filtered docstring→function pairs, completion-style, loss on completion only, 1–3 epochs | Cheapest dense signal; teaches the exact signature+docstring→body interface and reliable formatting (no prose, correct indentation, stops at function end) | pass@1 ≥ base; syntax-error rate on HumanEval samples near zero; pass@10 should not collapse |
| 3 | **Self-instruct + execution-filtered SFT** (§5) | Use the Stage-2 model (or a stronger permitted generator) to produce OSS-Instruct-style problems seeded from Stage-1 code; keep only test-passing, mutation-robust, agreed-upon, decontaminated samples; SFT on a mix with Stage-2 data (chat format). *If the plan layer is enabled (§4), synthesize and faithfulness-filter plans for the Stage-2/3 data and train on `(intent, plan, code)` triples plus edited-plan examples.* Record per-problem pass rates | Closes the docstring→user-intent gap; adds a correctness filter that Stage 2 lacks; produces the problem+test pool that RL needs | pass@1 improves over Stage 2 on HumanEval *and* HumanEval+ (gap not widening); MBPP improves; diversity metrics stable across iterations |
| 4 | **Execution-based RL** (§1) | GRPO or RLOO, $G \approx 8$–16 samples per prompt, reward = binary test pass (partial credit only for warm-up), KL to Stage-3 policy, prompts drawn from Stage-3 problems with SFT pass rate in roughly $(0.1, 0.8)$; hidden tests for reward, anti-hacking checks | RL needs a policy that already succeeds sometimes (otherwise all-zero rewards give no gradient) and a large pool of problems with trustworthy tests — both are outputs of Stages 2–3 | pass@1 up; HumanEval+ up by a similar amount (else: reward hacking or weak tests); watch pass@10 — if it falls while pass@1 rises, diversity is collapsing (raise KL/entropy, lower LR, stop earlier) |
| 5 | **Best-of-N inference-time verification** (§2.1–2.2) | Sample $N$ (e.g. 10–50) at $T \approx 0.6$–0.8; filter by docstring examples, cluster by behaviour on probe inputs, tie-break with an ORM trained on Stage-3/4 execution labels | Needs a policy with good pass@N (which RL and SFT provided) and labelled samples to train an ORM; zero training risk to the policy | Selected-answer pass@1 should approach the policy's pass@N; report "BoN@N" separately from model pass@1 — never mix them |
| 6 | **Optional: PRM** (§2.3–2.5) | MC-rollout step labels on failed/partially-correct solutions; train a PRM head; use for step-level beam search or as dense RL reward | Only worthwhile once outcome RL plateaus; expensive to label; most useful for longer programs | Must beat Stage-5 BoN at *equal inference compute*; otherwise keep Stage 5 |

### 7.4 Why this order

- **Cheap and dense before expensive and sparse.** SFT signals (Stages 2–3) shape the output distribution at low cost; RL (Stage 4) then refines what the model can already sometimes do. Running RL from the raw base wastes most rollouts on unparseable or off-format outputs.
- **Each stage manufactures the next stage's inputs.** Stage 1 provides seeds; Stage 2 provides a generator good enough to self-instruct; Stage 3 provides problems with tests and difficulty estimates for RL; Stages 3–4 provide execution-labelled samples for the ORM/PRM.
- **Inference-time methods last.** Best-of-N and PRM search multiply the value of a good policy; they cannot substitute for one, and evaluating them on a moving policy confounds attribution.
- **Gate on HumanEval *and* HumanEval+ every time.** Divergence between the two is the earliest warning of test-overfitting, which every stage after Stage 2 is exposed to.

### 7.5 Minimal stage checklist

```text
[ ] Stage 0  executor sandboxed (no network, rlimits, container); pass@k matches reference implementation
[ ] Stage 1  benchmark n-gram index built; 0 hits in training data; licenses/provenance logged
[ ] Stage 2  SFT on docstring pairs; syntax-error rate ~0; pass@1 >= base
[ ] Stage 3  self-instruct data: tests mutation-checked, decontaminated; pass@1 & HE+ up
[ ] Stage 4  RL: hidden tests, anti-hacking checks, KL>0; pass@1 up, HE+ tracks HE, pass@10 not collapsing
[ ] Stage 5  BoN: report BoN@N separately; approaches policy pass@N
[ ] Stage 6  PRM only if it beats BoN at equal compute
```

---

## 8. References

All arXiv identifiers below were checked against arxiv.org when this document was written.

- Ahmadian, A. et al. (2024). *Back to Basics: Revisiting REINFORCE Style Optimization for Learning from Human Feedback in LLMs.* arXiv:2402.14740. (RLOO)
- Austin, J. et al. (2021). *Program Synthesis with Large Language Models.* arXiv:2108.07732. (MBPP)
- Chen, B. et al. (2022). *CodeT: Code Generation with Generated Tests.* arXiv:2207.10397.
- Chen, M. et al. (2021). *Evaluating Large Language Models Trained on Code.* arXiv:2107.03374. (HumanEval, pass@k)
- Cobbe, K. et al. (2021). *Training Verifiers to Solve Math Word Problems.* arXiv:2110.14168.
- Fujii, K. et al. (2025). *Rewriting Pre-Training Data Boosts LLM Performance in Math and Code.* arXiv:2505.02881. (SwallowCode, SwallowMath). Dataset: `tokyotech-llm/swallow-code` on Hugging Face.
- Jiang, X. et al. (2023). *Self-planning Code Generation with Large Language Models.* arXiv:2303.06689.
- Kocetkov, D. et al. (2022). *The Stack: 3 TB of permissively licensed source code.* arXiv:2211.15533.
- Le, H. et al. (2022). *CodeRL: Mastering Code Generation through Pretrained Models and Deep Reinforcement Learning.* arXiv:2207.01780.
- Li, Y. et al. (2022). *Competition-Level Code Generation with AlphaCode.* arXiv:2203.07814.
- Lightman, H. et al. (2023). *Let's Verify Step by Step.* arXiv:2305.20050.
- Liu, J. et al. (2023). *Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation.* arXiv:2305.01210. (EvalPlus, HumanEval+)
- Lozhkov, A. et al. (2024). *StarCoder 2 and The Stack v2: The Next Generation.* arXiv:2402.19173.
- Ranzato, M. et al. (2015). *Sequence Level Training with Recurrent Neural Networks.* arXiv:1511.06732. (exposure bias)
- Schulman, J. et al. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347.
- Shao, Z. et al. (2024). *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models.* arXiv:2402.03300. (GRPO)
- Uesato, J. et al. (2022). *Solving math word problems with process- and outcome-based feedback.* arXiv:2211.14275.
- Wang, P. et al. (2023). *Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations.* arXiv:2312.08935.
- Wang, Y. et al. (2022). *Self-Instruct: Aligning Language Models with Self-Generated Instructions.* arXiv:2212.10560.
- Wei, Y. et al. (2023). *Magicoder: Empowering Code Generation with OSS-Instruct.* arXiv:2312.02120.
- Semgrep — https://semgrep.dev (static analysis; rule registry at https://semgrep.dev/r).
