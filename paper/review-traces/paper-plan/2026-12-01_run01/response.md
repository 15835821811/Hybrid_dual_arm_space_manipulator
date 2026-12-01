# Paper architect/reviewer report

Date: 2026-12-01

Verdict: **APPROVE AFTER BOUNDED REVISIONS.** The outline has a coherent scientific object, a complete first-draft structure, and an evidence-supported central result. The revisions below sharpen the technical distinction and prevent three distinct experiments from being collapsed into one causal claim. They can be applied while drafting; they do not require a new experiment before producing the first PDF.

## Materials reviewed

- `paper/PAPER_PLAN.md`
- `paper/EXPERIMENT_RESULTS_JOINT_PAIR_DEV.md`
- `artifacts/ffgd/paper_dev_joint_pairs/20261201_base_v2/comparison.json`
- `artifacts/ffgd/paper_dev_joint_pairs/20261201_base_v2/data_terminal_spread.json`
- `artifacts/ffgd/joint_pair_scope/engineering_summary.json`
- `artifacts/ffgd/joint_pair_scope/dataset_audit.json`
- `artifacts/ffgd/joint_pair_scope/learned_path_diversity.json`
- The supplied PccDiffuser and actuator-aware manuscript text extracts under `E:/diffusion_纠正/tmp/paper-draft-20261201/`.

The review is read-only with respect to manuscript sources and running experiments. No experiments were launched.

## Findings

### MAJOR 1 — State the technical increment at the momentum-coupled trajectory map

**Location:** Central message; Introduction contribution 1; Related Work; Sections 3–4.

**Finding:** Random endpoint families, multiple curves per condition, spline control-point diffusion, and task/geometry guidance all have direct precedents in the supplied papers and MPD. The actuator-aware manuscript also uses repeated initial control points and free equal terminal control points. A contribution list centered on these individual ingredients would hide the distinctive part of FFGD behind shared machinery.

**Fix:** Make the principal methodological contribution the shared trajectory-level map from all 17 joint coordinates through floating-base momentum propagation to both world-frame end effectors, whole-body clearance, and 67 torque demands. Explain how the terminal residual differentiates through earlier base motion and therefore depends on the entire joint trajectory. Present the nominal-goal offset and full nullspace as the representation that enables this coupled correction. Identify family construction and spline diffusion as adapted components, with direct citations. Place preservation of the network noise estimate and subsequent network consumption in the sampling description as an explicit algorithmic choice.

**Recommended affirmative framing:** “FFGD couples a full-dimensional joint-motion prior to differentiable momentum propagation, so that world-pose, whole-body clearance, and actuator residuals refine the same trajectory during denoising.”

### MAJOR 2 — Separate actual endpoints, nominal conditions, and world targets

**Location:** P1, C2/C3, Figure 2, system formulation and data subsection.

**Finding:** The plan combines two different results. In the dataset path-dependence analysis, alternate motions share the exact actual joint endpoints and are compared with the direct motion in their family. In the learned planning comparison, the model receives a nominal joint goal and generates a free terminal correction; its world-pose error can therefore contain both endpoint-generation error and base-path effects. The observed bare-sample error is not a direct measurement of the base-path effect alone. Also, path dependence motivates terminal correction freedom, but it does not mathematically require changing the terminal joints: changing an interior path can also change the final base pose.

**Fix:** Define three symbols early: actual training endpoint `q_g`, nominal conditioning endpoint `q_nom`, and desired world pose `X*`. State that a family shares `q_g` and `q_nom`, while its world endpoint varies with its path. State that inference leaves both the path and terminal correction available to guidance. Keep Figure 2 panels visibly separated: (a) dataset world displacement relative to each family's direct path, with identical actual endpoints; (b) learned candidate error relative to the task goal, before and after guidance. Use “permits joint correction of path and terminal configuration” instead of asserting that terminal freedom is necessary in every free-floating task.

### MAJOR 3 — Distinguish multimodal construction, generated diversity, and attributed performance

**Location:** C1/C6, contribution 1, experimental interpretation and future-test decision.

**Finding:** Three evidence levels are available or planned. The five-path family construction is verified. Learned candidates also differ for both seeds in all six tasks, with recorded maximum interior separations of 0.228–0.538 rad. These facts support multiple generated motions. A performance gain caused by multimodal training requires a controlled single-mode/five-mode training comparison. Even if TEST24 favors the learned prior over analytic initialization, that comparison alone identifies the prior's benefit, not the isolated effect of training multimodality.

**Fix:** Split C1 into two sentences: “The dataset supplies five distinct motions per endpoint family. The trained model generates distinct interior paths for both sampled seeds in every development task.” Define the separation statistic when reporting it. Reword C6 as “A learned prior improves difficult-task planning relative to analytic initialization” for the four-method test; reserve “multimodal training improves …” for the proposed equal-budget single-mode ablation. Keep the title's multimodal prior terminology as a description of the training design, without asserting calibrated mode probabilities or mode recovery.

### MINOR 1 — Use common initial noise, not an identical initial trajectory, for C4

**Location:** C4 and the paired guidance-placement case.

**Finding:** “Identical learned start” is ambiguous. Post-refinement starts from the completed bare diffusion output. FFGD changes intermediate diffusion states and therefore follows a different denoising path. The shared objects are the checkpoint, condition, initial Gaussian noise, and network schedule.

**Fix:** Use “For the same checkpoint, condition, and initial noise, in-denoising refinement produced +6.729 mm clearance, while post-refinement produced −12.835 mm.” Then report 12/12 versus 11/12 candidate success and the common 6/6 task success. This is a clear paired result with the correct unit of comparison.

### MINOR 2 — Keep the development task construction in the setup paragraph

**Location:** Section 5 setup, Table 2 caption, abstract evidence phrase.

**Finding:** The numerical table is correct. Its six tasks were previously observed during development, and the world goals were generated using direct quintic motions. This directly explains why the analytic initializer is strong and makes the table interpretable.

**Fix:** Include one factual setup sentence stating the direct-motion target construction, six development tasks, and two fixed seeds. Use “Across six development tasks with two paired seeds …” in the abstract. Candidate success and task coverage should have separate columns. Error statistics should remain the maximum over the two arms per candidate and include rejected candidates. No additional disclaimer paragraph is needed.

### MINOR 3 — State screening and execution at their measured level

**Location:** C1/C5, P3, experimental tables, Conclusion.

**Finding:** The data screening, native execution, and replay establish different properties. Dataset screening uses its declared numerical checks; final validation and native execution provide further evidence. The native peak torque ratio is 0.02005, so these runs establish force-driven executability with substantial actuator margin rather than performance near actuator saturation. Their selected-plan minimum clearance also differs from the minimum across all planning candidates.

**Fix:** Describe the training paths as screened under the specified configuration/derivative bounds and native propagation grid. Report the six executed plans with their own denominators and actual metrics. Use “native torque-driven simulation” when summarizing the experiment. Put exact input replay under reproducibility, and use the native error/clearance/torque results as the execution result. Reserve near-limit actuator-performance claims for a corresponding stress test.

## Numerical verification

The plan correctly reproduces the evidence examined:

| Item | Verified value |
|---|---|
| Dataset | 6,400 paths, 1,280 families, five paths/family |
| Split | 1,024 TRAIN families / 5,120 paths; 256 VAL families / 1,280 paths |
| Minimum within-family pairwise path separation | 0.0584548 rad |
| VAL same-endpoint alternate paths | 1,024 |
| VAL position displacement, median / max | 2.375499 / 16.643908 mm |
| VAL paths over 5 mm | 161, distributed across 108 families |
| Candidate success, FFGD / analytic / post / bare | 12/12, 12/12, 11/12, 0/12 |
| Task coverage, same order | 6/6, 6/6, 6/6, 0/6 |
| Bare → FFGD median maximum dual-tip position error | 11.789417 → 3.227616 mm |
| Paired post / FFGD clearance | −12.834675 / +6.728834 mm |
| Native executions and steps | 6; 160,000 total steps |
| Worst native position / rotation error | 3.325700 mm / 0.649235 degrees |
| Native minimum clearance | 8.461709 mm |
| Native peak torque fraction | 0.02004964 |
| Input-replay maximum state difference | 0 |

## Recommended first-draft claim sequence

1. **Representation and conditioning:** A boundary-exact 17D trajectory representation combines a family-conditioned motion prior with free path and terminal corrections.
2. **Coupled generation:** Momentum propagation connects the full joint motion to both world poses, geometry and actuation, and these residuals refine the generative state inside DDIM.
3. **Measured outcome:** On six development tasks with two paired seeds, guidance raises strict candidate success from 0/12 to 12/12 and reduces median maximum dual-tip position error from 11.789 to 3.228 mm. Six selected plans execute through native torque simulation and reproduce from their recorded inputs.

This sequence makes the generative and physical roles explicit, highlights the free-floating contribution, and supports strong affirmative prose throughout the first draft. The proposed paper-first delivery order is appropriate. The independent test can later provide the larger comparative table while the completed development experiments remain useful as mechanism evidence.
