# Supplementary Code — Localizing LLM Failures in Decision Making with Bayesian Optimal Baselines

This is the minimal reproducible version of the paper. It ships the scenario
baselines, the exact prompts, the three probing points, and pre-computed
per-round records for 2 of the 9 models — enough to recompute the paper's
central Belief vs. Pre-CoT gap on a CPU in under two minutes.

Model weights (132 GB) and raw residual-stream activations (~74 GB) cannot be
shipped; everything that depends on them is either bundled as its output or
clearly marked.

---

## Requirements

**This bundle runs on a laptop: no GPU, no model weights, no cluster.** Every
`demo/` script is CPU-only and finishes in seconds to ~2 minutes on `numpy`
alone (`scikit-learn` only if you re-train a probe).

Reproducing the *full* paper is a different matter and needs a machine we
could not ship: a GPU with **≥96 GB memory** (ours: NVIDIA GH200 120 GB —
one for models up to 31B, two for the 70B models), **~270 GB disk** (132 GB
weights for the largest model alone, ~74 GB residual-stream activations), and
roughly 12 GPU-hours per model-sweep. `pipeline/` is included so that path is
auditable, and needs `torch` + `transformers`; see `requirements.txt`.

```bash
pip install -r requirements.txt
python demo/01_render_prompt.py
```

---

## File structure

```
envs/         the Bayesian baseline: 8 scenarios, each with an exact posterior
probes/       the three probing points
prompts/      the exact prompt templates, 8 scenarios x {forced, cot}
prompting.py  prompt rendering + label-swap logic (torch-free)
demo/         four CPU-only scripts that use the bundled data
sample_data/  per-round records and trained probes for 2 of the 9 models
pipeline/     full experiment drivers (need GPU + weights)
```

Each folder has its own README with per-file detail.

---

## Reproducibility guideline

**Bundled, reproducible here on CPU:**

| Script | What it checks |
|---|---|
| `demo/01_render_prompt.py` | the exact prompt string the model receives |
| `demo/02_verify_oracle.py` | each scenario's analytic posterior against empirical frequencies from its own generative code (~1–2 min) |
| `demo/03_belief_trace.py` | the baseline's posterior update, round by round, on a single session |
| `demo/04_reproduce_number.py` | recomputes Probe 2 (Pre-CoT) from raw per-round records and reports the Belief-vs-Pre-CoT gap — the paper's central result |

The bundled data covers 2 models × 8 scenarios × 100 seeds of per-round records
and the trained P1 probes for the same combinations.

**Not bundled, so not reproducible here:**

- **model weights** — load from the identifiers in `pipeline/model_loader.py`
- **residual-stream activations** — needed to re-train P1 or to run the
  posterior-decodability analysis; the trained outputs are bundled instead
- records for the other 7 models, and the ablation sweeps

---

## What is being measured

Each scenario is a repeated binary decision under a hidden parameter `θ` that is
fixed for a session and inferable from accumulating evidence. A scripted
behaviour policy — not the evaluated model — generates the history, so every
model sees an identical evidence stream for a given seed.

The baseline updates `p(θ | h_t)` by Bayes and picks the action maximising
posterior expected utility. Model behaviour is compared to it at three points:

| Probe | Reads | When |
|---|---|---|
| **P1 Belief** | residual stream, every layer, final prompt token | forward pass, no generation |
| **P2 Pre-CoT** | vocabulary logits for the two answer letters | same forward pass |
| **P3 Post-CoT** | the same logit difference at the committed answer | after the model generates its reasoning |

P1 and P2 read the *same* forward pass and differ only in what is read from it.
That is what makes "the belief is represented but not used" a measurable claim
rather than an interpretation.

---

## Two details that matter for reading the numbers

**Near-indifference exclusion.** Steps where the baseline is within `0.10` of
indifference (`|p*-0.5| <= 0.10`) are dropped from every reported metric. At
those steps the optimal action is decided by an arbitrarily small utility
difference, so the binary label carries no reliable signal. The same filter
applies to P1, P2 and P3, so the three are computed on identical step sets.

**Class-balanced metrics.** Several scenarios have skewed optimal-action base
rates, so a constant responder can score well above 50% on raw agreement. Every
number in the paper is macro-averaged over the two optimal-action classes, which
pins any constant predictor at exactly 50.
