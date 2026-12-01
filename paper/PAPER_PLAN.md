# FFGD paper framework and delivery plan

Version: 2026-12-01. Target format: the supplied AA-D-26-00323 Elsevier source, `elsarticle[preprint,12pt]`, numeric references, 15 mm side margins and 20 mm top/bottom margins. This is a complete first-draft project; authors and affiliations will be supplied separately.

## Title and central message

**FFGD: Multimodal Motion Priors with Physics-Guided Diffusion for Free-Floating Hybrid Dual-Arm Robots**

One-sentence contribution: FFGD generates complete hybrid dual-arm trajectories from a multimodal joint-motion prior and refines them during denoising through a shared momentum-coupled model of the floating base, both end effectors, whole-body geometry, and actuator demand.

Novelty emphasis after outline review: random endpoint pairs, multiple polynomial paths, B-splines and generic diffusion guidance have established precedents in the supplied papers and MPD. The technical extension is the shared full-path momentum coupling, terminal correction freedom, and guidance transport for a floating hybrid dual-arm system. Denote the true offline joint endpoint by q_g, the noisy public nominal endpoint by q_nom, and the desired world poses by T*. The path-spread experiment isolates equal-actual-endpoint path dependence; the bare-versus-guided experiment measures their combined online correction with prior approximation and nominal-endpoint error. TEST24's learned-versus-analytic result addresses prior initialization; attribution to multimodal training itself requires its dedicated single-mode ablation.

The scientific object is the transition from approximate joint-motion families to precise world-frame motion in a free-floating system. The core result is measured world-pose correction with collision-aware trajectory generation and native torque execution. The manuscript uses affirmative, quantitative statements. Evidence determines the comparison stated in each paragraph.

## Reference inputs and their roles

1. Ke Qiu et al., *PccDiffuser: Multi-solution Motion Planning for Continuum Robots*, arXiv:2609.09745, 2026. User file: `E:/桌面/PccDiffuser Multi-solution Motion Planning for Continuum Robots.pdf`. Use its whole-path generative framing, continuum-robot context, and relationship between multiple solutions and kinematic guidance. Its obstacle encoder, three-section robot, and hardware results belong to that work.
2. Changlong Zhang et al., *Actuator-aware diffusion motion planning for hyper-redundant tendon-driven continuum robots*, Robotics and Autonomous Systems 207, 105754, issue year 2027, DOI 10.1016/j.robot.2026.105754. User file: `E:/桌面/Manuscript R1-clean.pdf`. Use the problem-to-model-to-multispace-guidance narrative and the associated public joint-pair data-generation logic. Our physical actuation is the current 67-channel ideal torque model, with an inertially coupled floating base.
3. AA-D-26-00323 supplies layout only. Source: `E:/桌面/AA-D-26-00323_Elsevier_Clean_LaTeX_Source/Manuscript_File_Clean.tex`. Its research content, authors, funding, figures, and results do not enter this manuscript.

## Problem Definition Lock

| ID | Specific problem | Engineering consequence | Method component | Required evidence |
|---|---|---|---|---|
| P1 | Equal joint endpoints can yield different world poses because the floating base follows the entire joint path. | Endpoint-conditioned motion generation must leave freedom for world-pose correction. | Full 17D joint spline; momentum propagation; soft nominal terminal condition with a free terminal correction. | Same-endpoint path families and propagated world-pose spread. |
| P2 | Precise goals and whole-body/actuator constraints must shape a generative trajectory throughout refinement. | A trajectory can reach both goals while colliding elsewhere. | Shared physical energy, bounded preconditioned updates inside DDIM, preserved network noise and subsequent network consumption. | Four-method matched comparison and the paired collision counterexample. |
| P3 | Planned shape motion must remain executable by the native floating multibody system. | Feasible reduced curves must translate into physically integrated motion. | Fixed 17-to-67 map, floating-base inverse dynamics, joint tracking, independent validation and input replay. | Six complete native executions and replay records. |

## Problem-Story Alignment Matrix

| Problem | Demand | Prior-work context | Introduction role | Results role |
|---|---|---|---|---|
| P1 | Coordinate a rigid arm and a continuum arm on an unactuated spacecraft. | Free-floating dynamics; endpoint-conditioned generative priors. | Explain path-dependent base motion before introducing diffusion. | Quantify 1,024 VAL alternate paths, including 161 above 5 mm. |
| P2 | Satisfy world poses, clearance, and physical limits jointly. | MPD, PccDiffuser, actuator-aware diffusion. | Explain why the physics map must enter whole-trajectory denoising. | Report strict candidate success, all-candidate pose errors, clearance, and fixed-budget timing. |
| P3 | Execute the generated reference using actual forces. | Model-based space-robot tracking and multibody simulation. | Connect trajectory generation to operational use. | Report actual terminal errors, clearance, torque utilization, and replay. |

## Claims-Evidence Matrix

| Claim | Evidence and exact scope | Status | Manuscript location |
|---|---|---|---|
| C1. A family-based prior represents several joint motions under the same boundary condition. | 1,280 families, five physically screened paths each; 1,024 TRAIN and 256 VAL families; minimum within-family maximum joint difference 0.05845 rad. | Supported as dataset construction; generated candidates also differ across seeds. | Sections 3–5, data table. |
| C2. Floating-base path dependence produces practically relevant terminal displacement. | VAL: 1,024 alternate paths, median 2.3755 mm, maximum 16.6439 mm; 161 exceed 5 mm, across 108/256 families. | Supported descriptive result. | Sections 3 and 5, path-dependence figure. |
| C3. In-denoising physical guidance aligns approximate learned motions with strict goals. | Six development tasks, two paired seeds: bare 0/12, FFGD 12/12; median maximum dual-tip position error 11.7894 to 3.2276 mm. | Supported paired mechanism result. | Abstract, Introduction, Section 5. |
| C4. Guidance placement changes whole-body feasibility for the same checkpoint, condition, and initial Gaussian noise. | Same seed/task: post-refinement minimum gap −12.8347 mm; FFGD +6.7288 mm; both endpoints below the positional/rotational thresholds. Aggregate post 11/12 vs FFGD 12/12. | Supported case and exact aggregate. | Section 5, comparison/case figure. |
| C5. The resulting plans execute through native torque control. | Six selected plans; 160,000 total integration steps; worst actual position 3.3257 mm, angle 0.6492 degrees; no torque saturation; input replay max state difference 0. | Supported simulation execution. | Abstract, Sections 4–5, native table. |
| C6. A learned prior improves difficult-task success over analytic initialization. | Completed development comparison: quintic optimization also 12/12. Independent TEST24 (24 tasks × 3 seeds × 4 methods) is running. | Evaluate using the frozen test; not an abstract claim in draft v1. | Later main-table update; a separate single-mode ablation addresses training multimodality. |

Raw evidence: `artifacts/ffgd/paper_dev_joint_pairs/20261201_base_v2/comparison.json`, `completion_audit.json`, `data_terminal_spread.json`; `artifacts/ffgd/joint_pair_scope/{dataset_audit,engineering_summary,learned_path_diversity,paired_audit}.json`. Preserve the six-task development label. Independent TEST24 results enter the manuscript only after all predetermined stages finish and the analysis script produces its aggregate.

## Introduction Blueprint

1. Engineering demand: cooperative servicing/inspection with a rigid arm and a continuum arm on a freely moving spacecraft.
2. Problem emergence: actuator reactions move the base; whole-path choices therefore affect both world-frame terminal poses even for identical joint endpoints.
3. Existing categories: free-floating dynamic planning/control, continuum whole-body planning, learned trajectory priors with diffusion guidance.
4. Limitation P1 paragraph: a nominal joint goal does not uniquely fix a world-frame terminal pose; explain path dependence and the need for terminal freedom.
5. Limitation P2 paragraph: precise task geometry and physical feasibility must be reconciled over the full trajectory; explain a collision that survives endpoint alignment.
6. Limitation P3 paragraph: consistency of representation, physical propagation, and execution; distinguish shape variables from native actuator coordinates.
7. Proposed method: one sentence introducing FFGD and its unified generation/refinement chain.
8. Three contributions: (i) family-conditioned full-dimensional trajectory representation and data construction; (ii) shared momentum-coupled in-denoising refinement with explicit state transport; (iii) measured four-method comparison and force-driven execution, including 0/12 to 12/12 and 6/6 execution results.
9. Section roadmap.

## Section outline

| Section | Content | Target words |
|---|---|---:|
| Abstract | Demand, path dependence, method, 12/12 vs 0/12, six native runs. | 190–230 |
| 1. Introduction | Blueprint above; clear technical contribution. | 750–900 |
| 2. Related work | Floating-space dynamics; continuum motion/actuation; generative trajectory planning; positive distinction by shared physical chain. | 600–750 |
| 3. System model and planning problem | 17D coordinates, 67D embedding, world momentum, base integration, path dependence, spline affine nullspace and exact task constraints. | 650–850 |
| 4. Multimodal prior and physics-guided generation | Five modes per family, spline fit/screening/split, v-prediction Transformer, physical residuals and local metric, guided DDIM, validation/execution algorithm. | 1,300–1,600 |
| 5. Experimental evaluation | Data/path spread, shared-budget setup, four-method results, guidance-placement case, native execution, checkpoint and runtime. | 900–1,200 |
| 6. Discussion | Distinct roles of the learned distribution and task physics; scope of matching endpoints; sampling budget and operational interpretation. | 300–450 |
| 7. Conclusion | Synthesize whole-path generation, accurate world alignment, executable motion; next application directions. | 150–220 |
| Appendix | Exact training/sampling settings and evaluation definitions. | 300–500 |

## Figure and table plan

| Asset | Content | Evidence / role |
|---|---|---|
| Figure 1 | Method diagram: offline same-endpoint families; online Gaussian noise/Transformer ↔ coupled physical chain; validation/torque execution. | Explains the paper in one view. |
| Figure 2 | VAL same-endpoint path dependence and 5 mm threshold; learned paired terminal errors. | Connects P1 to the need for refinement. |
| Figure 3 | Four-method candidate errors and clearance, all 12 candidates per method; paired collision case annotated. | Supports C3/C4 and shows measured comparison. |
| Figure 4 | Native execution accuracy and torque utilization for six tasks. | Supports C5 without re-running simulation. |
| Table 1 | Robot, dataset, network, sampling and constraint parameters. | Reproducibility. |
| Table 2 | Four-method strict candidate/task counts, median/worst errors, timing. | Complete development result. |
| Table 3 | Native execution counts, maxima and replay. | Physical execution evidence. |

## Citation scaffold

Use verified primary sources: supplied Qiu and Zhang papers, Carvalho et al. MPD (IEEE T-RO 2025), Wilde et al. free-floating dynamics tutorial (Frontiers 2018), Webster and Jones PCC review (IJRR 2010), DDPM (NeurIPS 2020), DDIM (ICLR 2021), diffusion v-parameterization (Salimans and Ho, ICLR 2022), Transformer (NeurIPS 2017), and MuJoCo (IROS 2012). Verify metadata and cited scope before adding each BibTeX record. The supplied Zhang manuscript is now indexed as a published article with issue year 2027; record the DOI and use the publisher metadata.

## Paper-first execution order

1. Complete the English narrative, method equations and reproducible figures from completed evidence. Produce the first full template PDF now.
2. Finish the frozen TEST24 four-way comparison in its existing single-worker process. Replace the main comparative scope with its complete table and stratified analysis; keep development evidence as mechanism analysis.
3. Execute and replay a predetermined subset of accepted TEST24 plans, preserving task/seed denominators.
4. Add one mechanism-specific ablation selected from the primary results: equal-budget single-mode vs five-mode training for a multimodality claim, or coupled vs fixed-base guidance for a coupling claim. Change the corresponding claim if the evidence points elsewhere.
5. Add rigid-arm capture and continuum seven-waypoint operation as application evidence using the same planner, after the main scientific comparison.
6. Freeze references, figures, result-to-text mapping, authorship information and the final source package; compile and visually review the final PDF.

Data expansion is a conditional intervention. Compare 1,024, 4,096 and 16,384 families only when bare-sample coverage is the measured bottleneck. Each added run must supply a specific main-table cell, mechanism figure or application result.

## Review record

The paper-plan reviewer will assess problem alignment, contribution specificity, the distinction between dataset multimodality and measured learning benefit, and consistency of the six-task evidence with the planned independent test. The paper-write reviewer will assess the complete draft and numerical/source fidelity. Exact review prompts and responses are saved in `paper/review-traces/`.
