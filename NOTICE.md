# Code provenance and access

- REACT source and adaptations are provided for review and reproducibility. This source distribution does not grant a new license for the authors' code. For reuse beyond applicable law contact the authors. Model, benchmark and third-party terms remain separate.
- `src/react_safety/baselines/alpha_solver.py` is from [AlphaSteer](https://github.com/AlphaLab-USTC/AlphaSteer), commit 3cd0d2e1efad2c701c1e5e3dd46ca42debfd4030, file src/utils/steering_utils.py, with a final newline. The upstream Apache 2.0 terms are reproduced in [ALPHA_LICENSE.txt](src/react_safety/baselines/ALPHA_LICENSE.txt).
- CAST, AlphaSteer, SafeSwitch and SafeThink refer to matched-data adaptations, not official scores, author checkpoints or tuning guarantees. See [experiments](docs/RUN.md). The official benchmark judge templates and evaluation data are not bundled.
- [Historical function manifest](docs/HISTORICAL_CODE.json) identifies numerical kernels retained from the original code. Their source locations are provenance labels, not paths needed at runtime.
