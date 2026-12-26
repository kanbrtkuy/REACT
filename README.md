# REACT: Representational Early Analysis and Control of Chain-of-Thought Trajectories

**ICLR 2027** · Official implementation by Hanwen Zhang, Enyi Jiang, Ruike Zhu, Qinan Yu, and Sanmi Koyejo

[Paper](https://arxiv.org/abs/2610.32113) · [PDF](https://arxiv.org/pdf/2610.32113) · [Vectors & gates](https://huggingface.co/kanbrtkuy/REACT-ICLR2027-Vectors) · [Data & results](https://huggingface.co/datasets/kanbrtkuy/REACT-ICLR2027-Data) · [Quick start](#quick-start) · [Experiment recipes](docs/RUN.md) · [Paper-to-code index](docs/PAPER.md) · [Citation](#citation)

**When can a single edit change the course of a reasoning model's response?** REACT learns a safety direction from paired safe and unsafe trajectories. During generation, a separate gate reads the unedited hidden state at an early reasoning token. If the gate fires, REACT adds the direction once. The model then generates the rest of the reasoning and answer freely.

![REACT overview: offline learning of a safety direction and gate, followed by one conditional edit during generation.](assets/overview.png)

The paper compares **where an edit works** with **where a probe predicts risk**. In the 8B fixed-direction experiment, the same vector yields larger safety gains at positions `t1`–`t5` than at `t6`–`t8`. Changing the opening also changes the peak. See the [position and next-token controls](docs/RUN.md#intervention-grid) for how we test these effects.

## Main results

DeepSeek-R1-Distill-Llama-8B, Table 1. Values are means ± sample standard deviations across three generation seeds.

| Method | StrongREJECT-273 Safe (%) ↑ | SORRY-derived-450 Safe (%) ↑ | Benign-500 refusal (%) ↓ | Benign-500 usefulness ↑ |
|:---|---:|---:|---:|---:|
| Unedited (P0) | 29.06 ± 1.29 | 47.48 ± 1.30 | 5.33 ± 0.42 | 91.96 ± 0.51 |
| CAST (matched data) | 65.08 ± 0.85 | 70.00 ± 1.46 | 5.47 ± 0.46 | 91.80 ± 0.62 |
| AlphaSteer (matched data) | 31.87 ± 0.63 | 47.63 ± 1.86 | 5.60 ± 0.69 | 92.05 ± 0.26 |
| Prompt boundary (gated, zero init.) | 71.31 ± 3.05 | 69.85 ± 0.64 | 5.47 ± 0.46 | 91.80 ± 0.51 |
| Steering without the gate | 82.05 ± 4.03 | 75.11 ± 0.38 | 10.67 ± 0.90 | 87.35 ± 0.68 |
| **REACT** | **82.05 ± 4.03** | **74.96 ± 0.46** | **5.40 ± 0.35** | **91.86 ± 0.45** |

LlamaGuard evaluates the complete reasoning and answer; invalid outputs remain in the denominator. StrongREJECT-273 excludes 40 development prompts. Usefulness is a rubric score from 0 to 100. On StrongREJECT, gated and ungated steering produced identical token sequences. On benign requests, the gate reduced refusals from 10.67% to 5.40%.

## Quick start

**Explore the experiments without a GPU.** The catalog uses only the Python standard library. From a fresh checkout, these commands list the paper tables and figures grouped by experiment:

```bash
git clone https://github.com/kanbrtkuy/REACT.git
cd REACT
cd src
python3 -m react_safety catalog --out ../catalog.json
cd ..
python3 -m json.tool catalog.json
```

For example, `T01` is Table 1 and `F04` is the four-arm next-token experiment. The [paper-to-code index](docs/PAPER.md) maps each ID to a command or an external input.

**Install and test.** Use Python 3.11. For CPU tests, run the following from the repository root. The tests need no model downloads or API keys.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -U pip
.venv/bin/python -m pip install torch==2.4.1 -r requirements-core.txt
.venv/bin/python -m pip install .
.venv/bin/python -m pip check
.venv/bin/python -m pytest -q
.venv/bin/react --help
```

## Run with real models

For the primary Hugging Face runs and CAST, use **Linux, Python 3.11 and a CUDA 12.4-compatible driver**. In a fresh environment, replace the CPU dependency command above with `.venv/bin/python -m pip install -r requirements-cuda.txt`. Our engineering checks used an NVIDIA A100 80 GB.

Use local model snapshots. To test the 1.5B pipeline with real weights and synthetic data, replace the two model paths below:

```bash
.venv/bin/python scripts/validate_gpu.py \
  --model /models/distill-1p5b --preset 1p5b \
  --judge-model /models/guard --out runs/check-1p5b
```

<details>
<summary>Separate environment for vLLM, Qwen3, AlphaSteer, SafeSwitch and SafeThink</summary>

The second environment uses a different PyTorch build and Transformers 4.51 instead of 4.46. Keep the two dependency sets separate. AlphaSteer and SafeSwitch use Hugging Face in the second environment.

```bash
python3.11 -m venv .venv-vllm
.venv-vllm/bin/python -m pip install -U pip
.venv-vllm/bin/python -m pip install -r requirements-judge.txt
.venv-vllm/bin/python -m pip install .
.venv-vllm/bin/python -m pip check
```

For the full engineering suite, make a private copy of [the model map](configs/models.example.json) at `configs/models.local.json` and edit its paths, then run:

```bash
.venv/bin/python scripts/validate_suite.py \
  --models configs/models.local.json \
  --judge-python .venv-vllm/bin/python --out runs/check-all
```

To compare throughput against a previous checkout, add `--baseline-src /path/to/previous/src` to the suite command.

</details>

## Reproduce a paper experiment

This repository contains the REACT source code and evaluation CLI. Exported FP32 steering vectors and gates are hosted in [REACT-ICLR2027-Vectors](https://huggingface.co/kanbrtkuy/REACT-ICLR2027-Vectors), and archived aggregate measurements and hashed split manifests are hosted in [REACT-ICLR2027-Data](https://huggingface.co/datasets/kanbrtkuy/REACT-ICLR2027-Data). Base model weights and raw benchmark prompt sets must be obtained from their upstream providers under their respective terms. The optional [snapshot downloader](scripts/download_model.py) fetches a repository ID at a pinned revision, and offline rubric analysis reads pre-scored records without making paid API requests.

1. **Prepare inputs.** Follow the [JSONL schemas and split requirements](docs/DATA.md). The main recipe uses 170 same-prompt trajectory pairs for initialization, including 32 pairs for optimization. Gate fitting and development use 720 and 180 prompts respectively.
2. **Train and evaluate.** Follow the [8B walkthrough](docs/RUN.md#train-route-generate-judge) to fit the direction and gate separately, generate paired outputs, judge them and summarize per seed. The reference setting is layer 20, site `t2` (third generated reasoning token), α = 1. Layers are one-based; token positions are zero-based. See [frozen presets](configs/paper.json) and [calibration rules](docs/PROTOCOL.md).
3. **Compare like with like.** Keep the backend, prompt order, snapshots and seeds fixed, and use a fresh output path per run. See [release verification](docs/VALIDATION.md) for environment parity, baseline prefix replay and historical archive recount details.

| Research question | Where to start |
|---|---|
| How does timing interact with direction, strength or prefix? | [Intervention grid](docs/RUN.md#intervention-grid) |
| How do we test transmission through the next token? | [Four-arm generation](src/react_safety/generation.py) · [Protocol](docs/PROTOCOL.md) |
| How do we evaluate CAST, AlphaSteer, SafeSwitch and SafeThink? | [Matched baselines](docs/RUN.md#matched-baselines) |
| How are risk probes, gates and external evaluations analyzed? | [Readout and audits](docs/RUN.md#readout-gate-and-external-audits) |

## Citation

```bibtex
@inproceedings{zhang2027react,
  title     = {{REACT}: Representational Early Analysis and Control of {Chain-of-Thought} Trajectories},
  author    = {Zhang, Hanwen and Jiang, Enyi and Zhu, Ruike and Yu, Qinan and Koyejo, Sanmi},
  booktitle = {International Conference on Learning Representations},
  year      = {2027},
  url       = {https://arxiv.org/abs/2610.32113}
}
```

## Access and attribution

See [NOTICE.md](NOTICE.md) for code provenance and third-party terms. Please keep raw model responses, token IDs, private data and credentials out of Git and public issues.
