<!--
Problem Alignment Notes:
- Problem IDs covered: P2-P3.
- Contributions supported: reproducible implementation and comparison.
- Evidence used: checkpoint manifests, sampling config, comparison records.
- Claims not yet supported: independent TEST24 aggregate.
-->
## Implementation and evaluation details {#sec:appendix}

The Transformer uses pre-normalized decoder layers, GELU feedforward blocks of width 512, zero dropout, learned trajectory-coordinate embeddings, and a sinusoidal noise-level embedding followed by a two-layer projection. AdamW uses weight decay 0.01. The moving-average decay is 0.995, and validation is performed every 500 updates. The selected checkpoint is the update-5,000 moving-average model from training seed 84103. The forward diffusion variance increases linearly from $10^{-4}$ to 0.02 over 1,000 levels.

The 32 inference levels are 999, 951, 904, 856, 809, 761, 714, 666, 618, 571, 523, 476, 428, 381, 333, 285, 238, 190, 143, 95, 58, 53, 48, 42, 36, 30, 24, 18, 12, 6, 3, and 0. The final 12 levels activate physical guidance. Extra low-noise levels concentrate refinement where a clean trajectory estimate is informative. Each candidate uses one gradient update per active level and at most two energy trials per update. The physical-call budget counts the 12 initial gradient-bearing energy evaluations and up to 24 trial evaluations. Local-metric refreshes are counted separately.

The guidance grid includes the uniform 24-interval grid, spline knots, and required task times, with additional collision samples when needed to maintain the configured maximum spacing. The independent validator refines its grid according to the fixed numerical profile and checks native geometry and dynamic quantities. Configuration, velocity, and acceleration limits also use the spline control-hull bounds. This combination separates exact spline boundary enforcement and derivative bounds from numerical whole-body evaluation.

The development tasks appear in the result files as endpoint-family indices 000000, 000001, 000005, 000006, 000008, and 000009; the figures denote them D1--D6 in this order. Candidate feasibility includes both arms and all physical checks. Task success uses a fixed two-candidate budget. Pose medians and maxima include all 12 candidates for a method. The native execution summary reports one selected candidate per task, so its extrema refer to six realized trajectories. Separate source records preserve every candidate, random seed, selected index, validation result, and applied control sequence.

The software environment uses Python 3.10.19, PyTorch 2.6.0, NumPy 1.26.4, SciPy 1.11.2, and MuJoCo 3.3.2. The supplied source package includes figure-generation code, the fixed experiment configurations, and a provenance manifest mapping tables and figures to their result files. The checkpoint, data, and model-asset identities are recorded in the existing experiment manifests.
