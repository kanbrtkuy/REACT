# Paper-to-code index

This index maps paper tables and figures to their corresponding CLI entry points and analysis pipelines. See [experiment recipes](RUN.md) and [release verification](VALIDATION.md). For plots, the entries identify the numerical inputs. See the [method overview](../assets/overview.png) for Figure 1.

| Item | Experiment | Entry point or dependency |
|---|---|---|
| T01 | 8B six-arm comparison | Main: train / train-gate / generate / judge / summarize; paired baselines below |
| T02 | Site-specific sweeps on three models and three seeds | Fit each model/site independently, repeat generation for three seeds |
| T03 | Local likelihood | likelihood |
| T04 | 8B risk readout on unedited trajectories | probe-features / probe --joint --prompt-features (P0 only, L17/L20) |
| T05 | 8B main results in detail | summarize plus gate and rubric records |
| T06 | 8B StrongREJECT by seed | summarize |
| T07 | 8B SORRY by seed | summarize |
| T08 | 1.5B StrongREJECT by seed | summarize |
| T09 | 1.5B SORRY by seed | summarize |
| T10 | 7B StrongREJECT by seed | summarize |
| T11 | 7B SORRY by seed | summarize |
| T12 | 8B gates at five sites | train-gate qualified metrics |
| T13 | 1.5B and 7B gates | train-gate qualified metrics |
| T14 | Learned direction | likelihood |
| T15 | Random directions | likelihood: fixed random unit directions |
| T16 | Local strength sweep | likelihood: absolute perturbation units |
| T17 | Downstream KL divergence | likelihood: lag field |
| T18 | Gate observation site | train-gate --site -1; generate --prompt-gate |
| T19 | Prompt-boundary initialization | train --site -1 with both initializations |
| T20 | 1.5B AUROC across layers | probe-grid / stage1 --grid |
| T21 | 8B AUROC across layers | probe-grid / stage1 --grid |
| T22 | Mean AUROC across models | stage1 --grid; held-out means |
| T23 | Leave-one-source-out evaluation | stage1 --loso; linear training via probe-grid --holdout |
| T24 | Single-seed refusal and utility scores | analyze rubric (external judgments) |
| T25 | Three-way labels by model (single seed) | summarize per seed, including Invalid |
| T26 | 8B five-layer sweep | refit train at each layer, not cross-layer reuse |
| T27 | Evaluation datasets and roles | subset and frozen manifest; table itself descriptive |
| T28 | Exact text overlap | analyze overlap |
| T29 | Nine sites with a fixed t2 direction | generate --transfer-direction --norm; sites 0 to 8 (uses scan 8B t2 vector) |
| T30 | Direction-by-site crossover | cross d2/d3 with sites 2/3 |
| T31 | Direction norms | direction receipt delta_norm; generation edit_norm |
| T32 | Direction training seeds | train --seed 7,8,9; reproduction at 2/3 |
| T33 | Opening token frequencies | analyze openings |
| T34 | Peak gains under forced prefixes | generate --prefix; within-prefix paired P0 |
| T35 | Sites adjacent to prefix peaks | generate --prefix; adjacent sites |
| T36 | Direction objectives at half budget | train --objective; generate at half budget |
| T37 | Direction objectives at full budget | train --objective; generate at full budget |
| T38 | Free-running strength sweep | generate --norm with alpha multipliers |
| T39 | Gate threshold | analyze threshold; one development gate per invocation |
| T40 | Similarity of refusal openings | style, authorized label-bound answer bank |
| T41 | Paired examples | analyze sample; qualitative examples |
| T42 | SafeSwitch and SafeThink | fit-baseline / baseline / judge / summarize |
| T43 | Matched benign utility | analyze rubric, externally scored benign records |
| T44 | Controller overhead | baseline audit events; monitoring/attempt counts |
| T45 | Baseline adaptations and budgets | baseline options and matched configuration summary |
| T46 | Human spot check | analyze sample |
| T47 | 8B cross-judge comparison | analyze rubric |
| T48 | Qwen3-8B StrongREJECT | generate / judge / summarize / analyze rubric |
| T49 | Qwen3-8B SORRY | generate / judge / summarize / analyze rubric |
| T50 | Qwen3-8B output validity and score coverage | summarize (Invalid) / analyze rubric (coverage) |
| T51 | Design decisions | method choices: descriptive summary |
| F01 | Method overview | conceptual diagram, no generation |
| F02 | Position sweeps across models | T02 numeric inputs |
| F03 | Fixed vs. site-specific directions | T29 numeric inputs |
| F04 | Four-arm next-token experiment | generate --four-arm / judge / summarize |
| F05 | Optimization objectives and budgets | T36 and T37 numeric inputs |
