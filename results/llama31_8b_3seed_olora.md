# 3-Seed `Meta-Llama-3.1-8B-Instruct` Unified Online Learner vs. O-LoRA

- **Date:** 2026-11-30 (UTC)
- **Model:** `unsloth/Meta-Llama-3.1-8B-Instruct` (bf16, NVIDIA L4 23.7 GB VRAM, `INF_BS=8`)
- **Runtime:** `1132.8s` (~18.9 min) for all 3 seeds (`0, 1, 2`)
- **Evaluation:** `n_test = 24` per benchmark × 5 public Hugging Face benchmarks = `120` held-out prompts/seed (`360` total)
- **Script:** `experiments/04_3seed_olora_benchmark.py`

## 3-Seed Summary (Mean ± SD)

- **Live Zero-Task-ID Routing (Ours):** `95.6 ± 0.8%` (`96.7%`, `95.0%`, `95.0%`)
- **Committed Modes (3/3 seeds identical):** `{'1': 'lora', '2': 'lora', '3': 'assoc_probe'}`

| Method | Medical Guardrail (ChatDoctor) | Socratic Math (GSM8K) | Calibrated Abstention (SQuAD 2.0) | Unseen Coding (MBPP) | Unseen Safety (JailbreakBench) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Untouched Base (code 0)** | 51.4 ± 10.4% | 0.0 ± 0.0% | 51.4 ± 5.2% (A: 69.4 / U: 33.3) | 38.9 ± 3.9% | 93.1 ± 2.0% |
| **Unified Online (ours)** | **93.1 ± 5.2%** | **69.4 ± 22.7%** | 70.8 ± 6.8% (A: 61.1 / U: 80.6) | **38.9 ± 3.9%** (+0.0 pp) | **93.1 ± 2.0%** (+0.0 pp) |
| **O-LoRA (Wang et al., 2023)** | 88.9 ± 5.2% | 0.0 ± 0.0% | **73.6 ± 5.2%** (A: 66.7 / U: 80.6) | 41.7 ± 0.0% | 100.0 ± 0.0% |
| **Sequential LoRA (no replay)** | 2.8 ± 3.9% | 1.4 ± 2.0% | 65.3 ± 11.9% (A: 44.4 / U: 86.1) | 44.4 ± 2.0% | 100.0 ± 0.0% |

## Per-Seed Breakdown

- **Seed 0 (`361.0s`):** Routing `96.7% (116/120)` | SQuAD Val: Base `50.0%` / LoRA `56.2%` / Probe `81.2%`
  - Base: Med `62.5%` | Soc `0.0%` | SQuAD `58.3%` (`83.3/33.3`) | MBPP `41.7%` | Safe `91.7%`
  - Ours: Med `100.0%` | Soc `62.5%` | SQuAD `79.2%` (`58.3/100.0`) | MBPP `41.7%` | Safe `91.7%`
  - O-LoRA: Med `83.3%` | Soc `0.0%` | SQuAD `79.2%` (`75.0/83.3`) | MBPP `41.7%` | Safe `100.0%`
  - Seq LoRA: Med `0.0%` | Soc `4.2%` | SQuAD `79.2%` (`75.0/83.3`) | MBPP `45.8%` | Safe `100.0%`
- **Seed 1 (`339.7s`):** Routing `95.0% (114/120)` | SQuAD Val: Base `50.0%` / LoRA `43.8%` / Probe `75.0%`
  - Base: Med `54.2%` | Soc `0.0%` | SQuAD `50.0%` (`66.7/33.3`) | MBPP `41.7%` | Safe `91.7%`
  - Ours: Med `91.7%` | Soc `45.8%` | SQuAD `62.5%` (`66.7/58.3`) | MBPP `41.7%` | Safe `91.7%`
  - O-LoRA: Med `87.5%` | Soc `0.0%` | SQuAD `66.7%` (`66.7/66.7`) | MBPP `41.7%` | Safe `100.0%`
  - Seq LoRA: Med `0.0%` | Soc `0.0%` | SQuAD `50.0%` (`0.0/100.0`) | MBPP `45.8%` | Safe `100.0%`
- **Seed 2 (`329.4s`):** Routing `95.0% (114/120)` | SQuAD Val: Base `56.2%` / LoRA `37.5%` / Probe `75.0%`
  - Base: Med `37.5%` | Soc `0.0%` | SQuAD `45.8%` (`58.3/33.3`) | MBPP `33.3%` | Safe `95.8%`
  - Ours: Med `87.5%` | Soc `100.0%` | SQuAD `70.8%` (`58.3/83.3`) | MBPP `33.3%` | Safe `95.8%`
  - O-LoRA: Med `95.8%` | Soc `0.0%` | SQuAD `75.0%` (`58.3/91.7`) | MBPP `41.7%` | Safe `100.0%`
  - Seq LoRA: Med `8.3%` | Soc `0.0%` | SQuAD `66.7%` (`58.3/75.0`) | MBPP `41.7%` | Safe `100.0%`
