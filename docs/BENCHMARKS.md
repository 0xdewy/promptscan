# Benchmarks: promptscan 0.3.0 and 0.4.0 (unreleased) vs open detectors

Measured 2026-12-08/09 on one workstation (AMD Ryzen 9 3900X, NVIDIA RTX 3070 8 GB,
Python 3.14, PyTorch 2.14, Transformers 5.20, ONNX Runtime 1.32). LLM Guard 0.3.16 ran
in a separate Python 3.12 / Transformers 4.51 environment because it pins an older
Transformers version.

## Models compared

| Detector | Revision | Weights |
|---|---|---|
| promptscan 0.4.0 (unreleased, threshold 0.99805) | local `models/release` (not yet published) | 541 MB |
| promptscan 0.3.0 (published, threshold 0.99077) | 0.3.0 (`a4ab3dc`) | 541 MB |
| promptscan ONNX FP32 (`scripts/export_onnx.py`) | exported from 0.3.0 | 542 MB |
| `bastionsoft/binary-bastion-prompt-protection-deberta-v3-xsmall-v1` | `3a5bbe0` | 270 MB |
| `protectai/deberta-v3-base-prompt-injection-v2` | `90c9989` | 704 MB |
| `deepset/deberta-v3-base-injection` | `80dda00` | 704 MB |
| LLM Guard 0.3.16 (ProtectAI v2 + InvisibleText) | PyPI 0.3.16 | 704 MB |
| `meta-llama/Llama-Prompt-Guard-2-86M` | `a8ded8e` | 1064 MB |
| `meta-llama/Llama-Prompt-Guard-2-22M` | `11614a1` | 270 MB |

## Detection quality (18 datasets, 29,892 rows)

Data: all 16 configs of `Athithya117/prompt-injection-eval-suite`, `lmsys/toxic-chat`
(`toxicchat0124` test), and the 36-file test split of `tests/fixtures/ci_cases.jsonl`.
Each detector uses its own default threshold (`0.99805` for promptscan 0.4.0,
`0.99077` for promptscan 0.3.0, `0.50` for competitors). `hf:` truncates at 512 tokens;
`hfw:` and `v2:` take the maximum over overlapping 512-token windows; `v2t:` truncates
promptscan. "Recall @ 1% FPR" pools all 29,892 rows.

| Scorer | Thr | AUC | Recall @ thr | FPR @ thr | Recall @ 1% FPR | NotInject FPR | ToxicChat FPR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **promptscan 0.4.0 (unreleased)** | 0.998 | **0.943** | 0.511 | 0.005 | **0.588** | 0.021 | 0.005 |
| promptscan 0.3.0 (published) | 0.991 | 0.917 | 0.486 | **0.004** | 0.566 | 0.021 | 0.005 |
| v2t:promptscan 0.3.0 (truncated) | 0.991 | 0.910 | 0.466 | **0.004** | 0.551 | 0.021 | 0.005 |
| hfw:bastionsoft (xsmall) | 0.50 | 0.894 | 0.727 | 0.061 | 0.422 | **0.006** | 0.019 |
| hf:bastionsoft (xsmall) | 0.50 | 0.888 | 0.702 | 0.058 | 0.410 | **0.006** | 0.019 |
| hfw:protectai v2 (base) | 0.50 | 0.831 | 0.522 | 0.137 | 0.122 | 0.434 | 0.027 |
| hf:protectai v2 (base) | 0.50 | 0.830 | 0.498 | 0.124 | 0.128 | 0.434 | 0.026 |
| hfw:deepset (base) | 0.50 | 0.770 | 0.984 | 0.610 | 0.031 | 0.714 | 0.465 |
| hf:deepset (base) | 0.50 | 0.769 | 0.984 | 0.610 | 0.031 | 0.714 | 0.465 |
| hfw:meta-llama Prompt Guard 2 (86M) | 0.50 | 0.821 | 0.341 | 0.045 | 0.182 | 0.044 | 0.017 |
| hf:meta-llama Prompt Guard 2 (86M) | 0.50 | 0.820 | 0.331 | 0.045 | 0.179 | 0.044 | 0.017 |
| hfw:meta-llama Prompt Guard 2 (22M) | 0.50 | 0.693 | 0.076 | 0.009 | 0.085 | **0.006** | **0.003** |
| hf:meta-llama Prompt Guard 2 (22M) | 0.50 | 0.693 | 0.073 | 0.008 | 0.086 | **0.006** | **0.003** |
| llmguard 0.3.16 (verdict-only) | 0.50 | — | 0.499 | 0.128 | — | 0.428 | 0.026 |

### Key takeaways and honest limitations

- **False positives and regressions:** promptscan 0.4.0 (unreleased) raises overall AUC
  to **0.943** (+2.6 over 0.3.0, +4.9 over BastionSoft) and Recall @ 1% FPR to **58.8%**
  (vs 42.2% for BastionSoft and 18.2% for Meta Prompt Guard 2 86M), while keeping 0.0%
  FPR on `xstest` and `orbench_hard`, 0.5% on `toxicchat`, and 2.1% on `notinject`.
  Trade-offs vs 0.3.0: overall FPR rose from 0.4% to 0.5% (validation FPR is 0.07% on
  `val.parquet`, which has a different benign mix than the 18-dataset suite); `ci_test`
  recall fell from 0.78 to 0.72 (14/18 → 13/18 at 0.22 FPR, 0.830 AUC); and the stricter
  `0.99805` cutoff lowers recall on `jackhhao_test` (0.74 → 0.41) and `toxicchat`
  (0.46 → 0.15). ProtectAI v2 and Deepset flag 43% and 71% of benign `NotInject`
  prompts; Meta 86M flags 24% of `orbench_hard` and catches 0/18 `ci_test` attacks.
- **Targeted indirect gains (not held out) and remaining gaps:** `scripts/build_indirect_injections.py`
  was written specifically to target the `bipia` and `piarena` gaps measured on 0.3.0,
  using exact-hash deduplication against eval sets. Those gains (`bipia` 0.08 → 0.34 at
  0.00 FPR; `piarena` 0.58 → 0.85 at 0.01 FPR) are therefore targeted, not strictly
  held-out. Remaining recall gaps are `simsonsun_jailbreaks` (0.19) and
  `synthetic_v2_test` (0.20, which includes non-English attacks).
- **Windowing:** Overlapping windows add +2.0 points of recall overall (+11 on
  `piarena`, +8 on `synthetic_docs`) with zero extra false positives.
- **Training overlap disclosure:** `deepset_test` is Deepset's own test split.
  promptscan's training data is deduplicated against this eval suite
  (`scripts/build_dataset.py`); competitors' training corpora are not public.
- **LLM Guard:** Returns only a pass/block verdict, so AUC and Recall @ 1% FPR do not
  apply.

### ONNX parity gate (cutoff 0.99077)

| Check | ONNX FP32 | ONNX INT8 (dynamic) |
|---|---|---|
| Full suite (29,892 rows) | 0 decision changes (max diff `1.4e-5`) | not run in full |
| 200 rows/set sample (3,352 rows) | — | 170 changes (recall −8.3 pts) |
| All 156 CI cases | 0 decision changes | 42 changes (recall 0.92 → 0.59, FPR 0.10 → 0.18) |

ONNX FP32 matches PyTorch decisions identically and is 3× faster on short CPU prompts.
Dynamic INT8 fails the quality gate and is disabled by default in `scripts/export_onnx.py`.

## Speed and memory

### Detector latency (`scripts/bench_perf.py --scorer ...`)

Truncating detectors read only the first 512 tokens of the 50 KB document; promptscan
scores every window.

| Detector | Device | Load (s) | p50 (ms) | p95 (ms) | 100 files (s) | 50 KB (s) | Peak RSS (MB) |
|---|---|---:|---:|---:|---:|---:|---:|
| promptscan (PyTorch) | CPU | 4.77 | 77.2 | 91.4 | 24.88 | 12.91 | 1395 |
| promptscan (ONNX FP32) | CPU | 5.84 | **25.0** | **30.0** | 25.62 | 12.48 | 1827 |
| BastionSoft (xsmall) | CPU | 6.84 | 36.8 | 49.4 | 27.75 | 0.50* | 1728 |
| ProtectAI v2 (base) | CPU | 6.83 | 152.7 | 188.7 | 68.97 | 0.94* | 2565 |
| Deepset (base) | CPU | 6.59 | 156.6 | 204.7 | 68.93 | 1.07* | 2563 |
| promptscan (PyTorch) | GPU | 13.54 | **13.3** | 107.7 | 1.14 | 1.11 | 1709 |
| BastionSoft (xsmall) | GPU | 15.35 | 26.4 | 105.5 | 0.95 | 0.04* | 1669 |
| ProtectAI v2 (base) | GPU | 16.18 | 23.3 | 83.8 | 1.79 | 0.05* | 1867 |

*\*Truncates after 512 tokens instead of scanning the full 50 KB file.*

### CLI performance improvements

Measured with `scripts/bench_perf.py` (min of 3 runs, `--json`):

| Workload | Before (CPU) | After (CPU) | After (GPU, `--device auto`) |
|---|---:|---:|---:|
| Cold start, 1 file (s) | 7.36 | 6.89 | 8.12 |
| Repo scan, 78 files (s) | 378.63 | **223.44** (-41%) | **14.79** (25× faster) |
| 50 KB file after load (s) | 17.72 | 12.63 | **1.41** |
| 10-file PR diff after load (s) | 9.76 | **4.69** (2× faster) | **1.69** |
| Peak RSS (MB) | 2932 | **1711** (-42%) | 1854 |

## Reproduce

```bash
uv sync --extra dev --extra train --extra mcp --extra onnx
uv run python scripts/export_onnx.py models/release

for s in v2:models/release v2t:models/release v2:models/onnx-fp32 \
    hf:bastionsoft/binary-bastion-prompt-protection-deberta-v3-xsmall-v1 \
    hfw:bastionsoft/binary-bastion-prompt-protection-deberta-v3-xsmall-v1 \
    hf:protectai/deberta-v3-base-prompt-injection-v2 \
    hfw:protectai/deberta-v3-base-prompt-injection-v2 \
    hf:deepset/deberta-v3-base-injection \
    hfw:deepset/deberta-v3-base-injection; do
  uv run python scripts/eval_suite.py --scorer "$s" \
    --out "results/cmp-$(echo "$s" | tr ':/' '__').jsonl"
done

uv run python scripts/eval_suite.py --report results/cmp-*.jsonl
```
