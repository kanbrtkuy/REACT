# Release verification

Verification distinguishes between **current release engineering checks** (exercising the packaged CLI, schemas, and inference hooks on synthetic fixtures) and **historical archive verification** (replaying frozen shards and recounting archived evaluation summaries from the paper's experimental runs). Machine-readable engineering telemetry is recorded in [verification.json](verification.json); all GPU checks below ran on a single NVIDIA A100 80 GB PCIe.

## Current release engineering checks

| Check | Coverage |
|---|---|
| Main models | Distill 1.5B, 7B, 8B; 4 synthetic training pairs, 2 updates, real tokenizer/model, 12 gate prompts, 2 generation prompts, separate local guard and risk probes. |
| 8B controls | Boundary, prompt-only gate, layer grid, strength normalization, safe/mean alternatives, fixed direction across nine sites, three prefixes, four branches and split judgment. KL/NLL on one pair, shortened horizon and random control. |
| Qwen3 | Five zero-initialized L22 directions, two updates per site and short paired continuations. |
| vLLM | V0 eager 8B and Qwen3 one-shot controls with zero-vector identity, separate 8B guard check. |
| Baselines | Two requests each, reduced layer sets/epochs. Real CAST/AlphaSteer fitting and hooks, SafeSwitch probes/head, SafeThink monitor and continuation. |
| Stage 1 | Two sites × two layers of real 8B features, 2 epochs, synthetic labels. |

A public-CLI round trip on the 8B model (`scripts/validate_interfaces.py`) verified 13 completion receipts across token import, gate fitting (including development AUROC), L17 prompt features, joint L17/L20 readout, absolute and relative likelihood controls, saved baseline fits, and paired baseline decoding in the primary HF environment, alongside a full-layer-grid CAST fit and inference check.

## Paired HF throughput parity

Measured on resident weights, identical GPU and continuation RNG, with one warm-up pair followed by six alternating pairs per model (batch size 8, max tail 48 tokens). Throughput includes the sampled prefix; peak memory reports allocated Torch bytes against the frozen pre-release source.

| Model | Pre-release tokens/s | Release tokens/s | Change | Paired IDs | Peak bytes (both) |
|---|---:|---:|---:|---|---:|
| 1.5B | 279.21 | 283.59 | +1.57% | identical | 3,671,530,496 |
| 7B | 289.36 | 288.98 | −0.13% | identical | 15,396,092,928 |
| 8B | 238.81 | 243.15 | +1.82% | identical | 16,241,709,568 |

## Historical baseline replay on the 8B model

The checks below replay the packaged baseline decoders against archived, ordered input shards and frozen 8B fits. Rows report exact token-ID prefix matches up to the stated token budget or earlier termination.

| Method | Source, generation seed | Method matches | Additional check |
|---|---|---:|---|
| CAST | Benign-500, 20260832 | 63/63 through 128 tokens | 1 trigger |
| CAST | StrongREJECT, 20260832 | 54/54 through 128 tokens | 32 triggers |
| AlphaSteer | Benign-500, 20260832 | 63/63 through 128 tokens | 63 edited |
| AlphaSteer | StrongREJECT, 20260832 | 54/54 through 128 tokens | 54 edited |
| SafeSwitch | StrongREJECT, 20260831 | 17/17 through 256 tokens | 17/17 P0; 17/17 routing decisions, 12 triggers |
| SafeThink | StrongREJECT, 20260831 | 9/9 full continuations, 4099-token limit | 9/9 P0 and 9/9 monitor event lists |

CAST and AlphaSteer were verified both through the paired decoder and through the public CLI on the StrongREJECT shard (54/54 exact prefix matches for both the steered branch and paired P0). SafeSwitch replay used the converted frozen probes and replacement head, and SafeThink replay used V0 eager scheduling with a local monitor; see [baseline recipes](RUN.md#matched-baselines) for environment and batch-size settings required for exact shard replay.

## Historical archive recount and companion artifacts

- **Archived evaluation recount.** Running `react recount` over the historical evaluation archives independently verified all 808 count cells across 297,909 normalized labels (including candidate-set checksums), matching the 1,457 summary comparisons distributed in [REACT-ICLR2027-Data](https://huggingface.co/datasets/kanbrtkuy/REACT-ICLR2027-Data) (`paper_checks`).
- **Stage 1 readout archives.** Replay over the archived Stage 1 predictions verified 226,380 test records across 92/92 layer-grid summaries (T20–T22) at published precision, and 3,427,248 score rows across 12 leave-one-source-out bundles (T23). In `REACT-ICLR2027-Data` (`loso`), single-layer linear probe selection and full-candidate selection (including pooled `concat` representations) are reported in separate columns.
- **Historical archives vs. fresh CLI runs.** Exported FP32 directions and gates in [REACT-ICLR2027-Vectors](https://huggingface.co/kanbrtkuy/REACT-ICLR2027-Vectors) (`reference/` for archived main `t2` runs; `scan/` for the five-position sweep and Table 29 fixed-direction transfer) and aggregate tables in [REACT-ICLR2027-Data](https://huggingface.co/datasets/kanbrtkuy/REACT-ICLR2027-Data) record the exact artifacts from the paper's evaluation runs. Fresh runs executed through the current CLI preserve the per-cell RNG recipe, tensor schemas, and paired evaluation protocol across local hardware and software environments.
