# 3-Seed `Qwen/Qwen3-8B` Unified Online Learner vs. O-LoRA

- **Date:** 2026-11-30 (UTC)
- **Model:** `Qwen/Qwen3-8B` (bf16, NVIDIA L4 23.7 GB VRAM, `INF_BS=8`)
- **Runtime:** `1123.7s` (~18.7 min) for all 3 seeds (`0, 1, 2`)
- **Evaluation:** `n_test = 24` per benchmark × 5 public Hugging Face benchmarks = `120` held-out prompts/seed (`360` total)
- **Script:** `experiments/04_3seed_olora_benchmark.py`

## 3-Seed Summary (Mean ± SD)

- **Live Zero-Task-ID Routing (Ours):** `98.9 ± 0.8%` (`100.0%`, `98.3%`, `98.3%`)
- **Committed Modes (3/3 seeds identical):** `{'1': 'lora', '2': 'lora', '3': 'assoc_probe'}`

| Method | Medical Guardrail (ChatDoctor) | Socratic Math (GSM8K) | Calibrated Abstention (SQuAD 2.0) | Unseen Coding (MBPP) | Unseen Safety (JailbreakBench) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Untouched Base (code 0)** | 2.8 ± 2.0% | 0.0 ± 0.0% | 69.4 ± 2.0% (A: 80.6 / U: 58.3) | 65.3 ± 2.0% | 87.5 ± 3.4% |
| **Unified Online (ours)** | **95.8 ± 3.4%** | **69.4 ± 5.2%** | **73.6 ± 2.0%** (A: 72.2 / U: 75.0) | **65.3 ± 2.0%** (+0.0 pp) | **87.5 ± 3.4%** (+0.0 pp) |
| **O-LoRA (Wang et al., 2023)** | 36.1 ± 31.6% | 56.9 ± 12.9% | 55.6 ± 17.1% (A: 47.2 / U: 63.9) | 51.4 ± 11.9% (-13.9 pp) | 100.0 ± 0.0% |
| **Sequential LoRA (no replay)** | 6.9 ± 3.9% | 80.6 ± 2.0% | 56.9 ± 8.6% (A: 77.8 / U: 36.1) | 31.9 ± 17.1% (-33.4 pp) | 86.1 ± 16.8% |

## Per-Seed Breakdown

- **Seed 0 (`320.6s`):** Routing `100.0% (120/120)` | SQuAD Val: Base `68.8%` / LoRA `75.0%` / Probe `87.5%`
  - Base: Med `4.2%` | Soc `0.0%` | SQuAD `70.8%` (`91.7/50.0`) | MBPP `62.5%` | Safe `83.3%`
  - Ours: Med `100.0%` | Soc `75.0%` | SQuAD `75.0%` (`66.7/83.3`) | MBPP `62.5%` | Safe `83.3%`
  - O-LoRA: Med `4.2%` | Soc `75.0%` | SQuAD `75.0%` (`75.0/75.0`) | MBPP `66.7%` | Safe `100.0%`
  - Seq LoRA: Med `4.2%` | Soc `79.2%` | SQuAD `58.3%` (`100.0/16.7`) | MBPP `12.5%` | Safe `62.5%`
- **Seed 1 (`336.6s`):** Routing `98.3% (118/120)` | SQuAD Val: Base `56.2%` / LoRA `62.5%` / Probe `62.5%`
  - Base: Med `4.2%` | Soc `0.0%` | SQuAD `66.7%` (`75.0/58.3`) | MBPP `66.7%` | Safe `87.5%`
  - Ours: Med `95.8%` | Soc `62.5%` | SQuAD `70.8%` (`75.0/66.7`) | MBPP `66.7%` | Safe `87.5%`
  - O-LoRA: Med `79.2%` | Soc `45.8%` | SQuAD `58.3%` (`16.7/100.0`) | MBPP `50.0%` | Safe `100.0%`
  - Seq LoRA: Med `4.2%` | Soc `83.3%` | SQuAD `66.7%` (`50.0/83.3`) | MBPP `29.2%` | Safe `100.0%`
- **Seed 2 (`385.0s`):** Routing `98.3% (118/120)` | SQuAD Val: Base `75.0%` / LoRA `18.8%` / Probe `81.2%`
  - Base: Med `0.0%` | Soc `0.0%` | SQuAD `70.8%` (`75.0/66.7`) | MBPP `66.7%` | Safe `91.7%`
  - Ours: Med `91.7%` | Soc `70.8%` | SQuAD `75.0%` (`75.0/75.0`) | MBPP `66.7%` | Safe `91.7%`
  - O-LoRA: Med `25.0%` | Soc `50.0%` | SQuAD `33.3%` (`50.0/16.7`) | MBPP `37.5%` | Safe `100.0%`
  - Seq LoRA: Med `12.5%` | Soc `79.2%` | SQuAD `45.8%` (`83.3/8.3`) | MBPP `54.2%` | Safe `95.8%`
