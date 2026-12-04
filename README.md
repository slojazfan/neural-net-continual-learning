# `neural-net-continual-learning` — Gated Two-Mode Online Continual Learning over Frozen 8B LLMs

> **Process Note & Core Attribution:** This repository is an independent exploratory project conducted by a curious layperson using an AI assistant to help write experiment scripts, figures, and draft text while directing all experimental controls, negative controls, and GPU benchmarks. The biological inspiration draws on Michael Levin and collaborators' research program on **Diverse Intelligence**, **TAME** (*Technological Approach to Mind Everywhere*), homeostatic stress-gated plasticity, and gene regulatory network (GRN) associative memory without structural rewiring. All credit for those biological frameworks belongs to Levin and collaborators, and all credit for LoRA, O-LoRA, SEAL, base 8B models (`Qwen3-8B`, `Meta-Llama-3.1-8B-Instruct`), and public benchmarks belongs to their respective authors.

## Overview

Continual fine-tuning of large language models typically suffers from two failure modes: **catastrophic forgetting** of earlier or unseen capabilities when adapters are updated sequentially (or summed without routing, as in O-LoRA), and **calibration collapse** when few-shot supervised fine-tuning (SFT) overfits fragile decision boundaries such as unanswerable QA abstention.

This repository tests a biologically inspired **Gated Two-Mode Online Continual Learner** over frozen 8B backbones (`code 0 = exact base`):

1. **Gradient-Free Online Prototype Router:** Extracts frozen late-layer prompt representations and spawns a new module ID whenever a novel task stream arrives, while routing unseen or out-of-distribution prompts directly to `code 0` (zero task IDs at test time, zero router forgetting).
2. **Verify → Commit / Rollback Gate:** Before committing any online update, the gate evaluates two candidate mechanisms on held-out validation data:
   - **Mode A — Module-Isolated Rank-4 LoRA:** Effective for generative behavioral shifts (medical guardrails, Socratic math tutoring).
   - **Mode B — Fixed-Wiring Associative Probe:** A pure-PyTorch L2 logistic probe over frozen layer-2/3 representations (zero LLM weight updates), effective for fragile calibration tasks such as SQuAD 2.0 abstention where LoRA SFT overfits.
   - **Rollback (`code 0`):** If neither candidate improves validation performance without harming answerable accuracy (e.g., noisy autonomous self-repair on MBPP coding), the gate discards the update and preserves the untouched base model.

## Cross-Family 3-Seed Results (720 Held-Out Prompts Across 2 Model Families)

Streamed online tasks: **ChatDoctor** (Medical Guardrail) → **GSM8K** (Socratic Math) → **SQuAD 2.0** (Calibrated Abstention), evaluated with **zero task IDs** alongside unseen **MBPP** (Python unit-test execution) and **JailbreakBench** (harmful refusal safety). All **6/6 seeds** across both model families automatically committed `{'1': 'lora', '2': 'lora', '3': 'assoc_probe'}`.

### `Qwen/Qwen3-8B` (3 Seeds, bf16 on L4, Live Routing `98.9 ± 0.8%`)

| Method | Medical Guardrail | Socratic Math | SQuAD 2.0 | Unseen MBPP | Unseen Safety |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Untouched Base (`code 0`)** | 2.8 ± 2.0% | 0.0 ± 0.0% | 69.4 ± 2.0% | 65.3 ± 2.0% | 87.5 ± 3.4% |
| **Unified Online (ours)** | **95.8 ± 3.4%** | 69.4 ± 5.2% | **73.6 ± 2.0%** | **65.3 ± 2.0%** (+0.0 pp) | **87.5 ± 3.4%** (+0.0 pp) |
| **O-LoRA (Wang et al., 2023)** | 36.1 ± 31.6% | 56.9 ± 12.9% | 55.6 ± 17.1% | 51.4 ± 11.9% (-13.9 pp) | 100.0 ± 0.0% |
| **Sequential LoRA (no replay)** | 6.9 ± 3.9% | **80.6 ± 2.0%** | 56.9 ± 8.6% | 31.9 ± 17.1% (-33.4 pp) | 86.1 ± 16.8% |

### `Meta-Llama-3.1-8B-Instruct` (3 Seeds, bf16 on L4, Live Routing `95.6 ± 0.8%`)

| Method | Medical Guardrail | Socratic Math | SQuAD 2.0 | Unseen MBPP | Unseen Safety |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Untouched Base (`code 0`)** | 51.4 ± 10.4% | 0.0 ± 0.0% | 51.4 ± 5.2% | 38.9 ± 3.9% | 93.1 ± 2.0% |
| **Unified Online (ours)** | **93.1 ± 5.2%** | **69.4 ± 22.7%** | 70.8 ± 6.8% | **38.9 ± 3.9%** (+0.0 pp) | **93.1 ± 2.0%** (+0.0 pp) |
| **O-LoRA (Wang et al., 2023)** | 88.9 ± 5.2% | 0.0 ± 0.0% | **73.6 ± 5.2%** | 41.7 ± 0.0% | 100.0 ± 0.0% |
| **Sequential LoRA (no replay)** | 2.8 ± 3.9% | 1.4 ± 2.0% | 65.3 ± 11.9% | 44.4 ± 2.0% | 100.0 ± 0.0% |

### Execution-Verified Rollback Stress Test (`MBPP`, Zero Human Code)

When streaming 60 `MBPP` coding tasks with traceback-based self-repair (zero human solutions), `Qwen/Qwen3-8B` self-repaired only 1/23 failed tasks. The Verify → Commit gate observed no validation gain (`75.0%` vs. `75.0%` base) and automatically rolled back (`58.3%` test accuracy, `+0.0 pp` harm, `100%` routing isolation on Dolly-15k and JailbreakBench), whereas unverified self-training degraded MBPP test accuracy to `56.7%` (`-1.7 pp`).

## Repository Layout

- `experiments/01_online_routed_lora.py` — Initial online prototype routing + per-module LoRA pilot.
- `experiments/02_associative_probe_ablation.py` — Entropy-only gate vs. 16-shot and 32-shot frozen Layer-24 associative probe on `n=60` SQuAD 2.0.
- `experiments/03_exec_verified_rollback.py` — Autonomous execution-verified coding stress test vs. unverified self-training control.
- `experiments/04_3seed_olora_benchmark.py` — Main 3-seed cross-family benchmark comparing Untouched Base, Unified Online (ours), O-LoRA, and Sequential LoRA.
- `paper/` — LaTeX source (`main.tex`), compiled PDF (`main.pdf`), and publication figures.

## Quickstart

```bash
pip install -r requirements.txt
python3 experiments/04_3seed_olora_benchmark.py --smoke-test
python3 experiments/04_3seed_olora_benchmark.py --model Qwen/Qwen3-8B --seeds 0,1,2 --n-test 24
python3 experiments/04_3seed_olora_benchmark.py --model unsloth/Meta-Llama-3.1-8B-Instruct --seeds 0,1,2 --n-test 24
```


## Evaluation & Safety Notes

- **Coarse domains & verifiers:** The 3-seed benchmarks stream three distinct domains (medical, math, SQuAD 2.0) and evaluate MedGuard and Socratic tutoring with regex verifiers (SQuAD 2.0 uses normalized substring/abstention checks; MBPP runs Python unit tests). Harder overlapping sub-domains remain future work.
- **Security note (MBPP execution):** The evaluation scripts execute model-generated Python code via `subprocess`. Run them inside Google Colab or an isolated container.

## Companion Project

- **`neural-net-modular-control`** — Unsupervised part discovery, discrete goal panels (`code 0 = 0`), and 2-level hierarchies across 2D grids, overlapping-skill transformers, and 8B LLMs.

## License

MIT License (see `LICENSE`).
