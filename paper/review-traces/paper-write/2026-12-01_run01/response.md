# Full-draft paper architect/reviewer report

Review date: 2026-12-01. Scope: complete English Markdown draft (abstract, Sections 1–7, appendix), framework, generated table sources and figure specifications, bibliography, and relevant implementation/result files. The parent handles PDF visual QA separately. No experiments or manuscript/source edits were performed by this reviewer.

## Verdict

**PASS AFTER LOCAL CORRECTIONS.** The first draft tells a coherent technical story and its central result is supported by the completed evidence. No critical research-integrity or mathematical-architecture defect was found. Three major local corrections concern the abstract's training denominator, the saturation operator in the displayed controller equation, and the actual midpoint sampling interval. The first two were reported immediately and the parent confirmed their correction while this review continued.

The paper correctly foregrounds the full-path momentum-coupled physical chain and guidance transport. It attributes random endpoint families, polynomial variation, spline representation, and generic diffusion guidance to established methods. It distinguishes actual offline joint endpoints, nominal network conditions, and world-frame goals. The six-task benchmark is explicitly identified as previously observed development data with direct-motion target construction, and all four methods and failed candidates remain in the results. Capture positioning and waypoint inspection appear as future applications.

## Major findings

### MAJOR 1 — Correct the abstract's training denominator

**Location:** `drafts/00_abstract.md`, original sentence “Training uses 6,400 physically screened trajectories organized into 1,280 same-endpoint families.”

**Evidence:** `dataset_manifest.json`, `dataset_audit.json`, and `engineering_summary.json` agree on 6,400 total paths, with 5,120 TRAIN paths in 1,024 families and 1,280 VAL paths in 256 families. Section 5 already gives this correct split.

**Fix:** State that the dataset contains 6,400 trajectories and specify that 5,120 train the model; keep 256 families for validation. This preserves the strong dataset statement and the partition identity.

**Status during review:** Parent confirmed fixed and recompiled.

### MAJOR 2 — Repair the controller saturation operator

**Location:** `drafts/04_method.md`, Eq. `eq:control`.

**Evidence:** The original source contains `=operatorname{sat}` instead of `=\operatorname{sat}`. LaTeX accepts the former as ordinary math letters, so successful compilation alone does not catch the incorrect equation. `execution.py::command` applies `np.clip` to the complete feedforward-plus-feedback torque.

**Fix:** Restore the backslash before `operatorname`, and retain the elementwise torque-limit saturation on the full bracketed command. The surrounding controller formulation matches the implementation.

**Status during review:** Parent confirmed fixed and recompiled.

### MAJOR 3 — Use this project's actual midpoint distribution

**Location:** Section 4.1, the distribution immediately preceding Eq. `eq:sextic`.

**Evidence:** `ffgd/data.py::_joint_pair_family` draws `u = stream.uniform(.23, .77)`. The draft currently reports `U(0.2,0.8)`, the reference project's interval. The sixth-degree curve formula, 101-point fitting, first/last three fixed controls, 24 control points and five-mode family structure otherwise match this implementation.

**Fix:** Replace the interval with `U(0.23,0.77)`. Retain the reference attribution while making the implementation settings specific to the current project.

## Minor findings and concrete improvements

### MINOR 1 — Restrict physical decoding to active guidance steps

**Location:** Section 4.3 opening, “Every clean estimate is decoded through Eq. …”.

**Evidence:** `diffusion.py::sample` calls the energy on the final 12 sampled levels. The other 20 denoising evaluations do not evaluate physical energy in the normal path. Algorithm 1 and the sampling paragraph already describe the 12-step activation correctly.

**Fix:** Use “At each guided denoising step, the clean estimate is decoded through …”. This makes the prose consistent with the budget and pseudocode.

### MINOR 2 — Include nominal-endpoint clipping

**Location:** Section 4.1 definition of the nominal endpoint.

**Evidence:** `data.py` constructs `q_hint = np.clip(q_goal + normal_noise, robot.lower, robot.upper)`.

**Fix:** Write the clipping operation explicitly or add “clipped to the joint limits.” The common family perturbation and standard deviation 0.0035 rad are correct.

### MINOR 3 — Make the metric and optimizer-coordinate convention immediately reproducible

**Location:** Section 4.3 following Eq. `eq:metric`; Section 5.1 comparison protocol; appendix.

**Evidence:** At the guided low-noise levels, `diffusion.py` uses `D = diag(scale^2 / mean(scale^2))`; the control-space trust radius is 0.60. The two standalone baseline refinement loops both use the common scalar coordinate scale 0.1640754502. The post-refinement method still generates its initial trajectory using the checkpoint's TRAIN normalization. `baselines/compare.py` verifies the scalar against the root-mean-square checkpoint scale.

**Fix:** Define the diagonal `D` and the 0.60 control-space norm cap in one compact appendix sentence. State that both standalone refinement baselines use the scalar physical coordinate scale, while learned sampling uses its checkpoint normalization. The current statement about analytic scaling is true but leaves post-refinement's optimizer convention implicit.

### MINOR 4 — Preserve the author suffix in the bibliography

**Location:** `references.bib`, `webster2010design`.

**Evidence:** The saved Crossref metadata includes `suffix: III` for Robert J. Webster. The generated entry drops that field.

**Fix:** Render the BibTeX name as `Webster, III, Robert J.` (or equivalent correctly braced suffix syntax). The title, journal, year, volume, issue, page range and DOI match the saved metadata.

### MINOR 5 — Align two remaining framework rows with the revised prose

**Location:** `PAPER_PLAN.md`, C4 and C6 in Claims–Evidence Matrix.

**Evidence:** The top-level novelty clarification and manuscript already distinguish a common initial Gaussian noise sample from an identical complete trajectory, and learned-prior comparisons from an ablation of training-mode multiplicity. The older table row labels still say “identical learned start” and “Learned multimodality improves …”.

**Fix:** For C4 use “same checkpoint, condition, and initial noise.” For C6 use “A learned prior improves …”; reserve “multimodal training improves …” for the dedicated equal-budget single-mode ablation. This is a planning-document consistency edit, not an added manuscript caveat.

## Verification completed

### Numerical and experimental scope

| Quantity | Verified value / interpretation |
|---|---|
| Dataset | 6,400 paths, 1,280 complete families, five modes per family |
| TRAIN / VAL | 5,120 / 1,280 paths; 1,024 / 256 families |
| Generation proposals | 1,511 attempted families, 7,025 path proposals |
| VAL path-spread sample | 1,024 alternate paths; same actual endpoints and common initial base state within each family |
| VAL position spread | Median 2.375499 mm, maximum 16.643908 mm |
| VAL tolerance exceedances | 161/1,024 paths (15.7%), in 108/256 families |
| VAL orientation spread | Median 0.096998 degrees, maximum 0.487920 degrees |
| Guided / analytic / post / bare candidate success | 12/12, 12/12, 11/12, 0/12 |
| Same-order task success | 6/6, 6/6, 6/6, 0/6 |
| Position-error median, bare to FFGD | 11.789417 to 3.227616 mm; 72.6% reduction |
| Task-time medians | Bare 11.27791 s; analytic 40.20855 s; post 42.28346 s; FFGD 41.28276 s |
| Physical budgets | 12 full gradients and 12 local-metric refreshes; cap 36 energy calls per refined candidate |
| Nonfinal updates consumed by subsequent network calls | 8–11 per candidate |
| Native execution | Six selected plans; 160,000 integration steps |
| Native worst position / rotation | 3.325700 mm / 0.649235 degrees |
| Native minimum clearance | 8.461709 mm |
| Native peak torque fraction | 0.02004964 (2.005%) |
| Saturation / replay | Zero saturation steps; recorded-state replay maximum absolute difference 0 |

Table 2 includes all candidates in its pose-error medians and maxima and keeps candidate feasibility separate from task coverage. The D1 post-refinement collision example has correct errors and signed clearance. The comparison's native-execution extrema refer to six selected plans, distinct from the 12 planning candidates. The body appropriately states native simulation, and no external hardware result or independent-test aggregate is inserted.

### Method equations and causal interpretation

- The 17-to-67 fixed embedding and full 323-dimensional nullspace count match the boundary codec. Initial position/velocity/acceleration plus terminal velocity/acceleration supply five independent scalar constraints per joint. Terminal joint position remains adjustable.
- The mixed world-translation/body-angular convention in the momentum equation agrees with `propagation.py`. The world angular momentum shift is about a fixed origin and includes `L_O - p_b × P`.
- Floating-base acceleration elimination and the 67-channel inverse-dynamics torque equation agree with both the differentiable model and native controller, including the modeled passive/bias terms.
- The velocity-prediction clean/noise reconstruction and retained-noise DDIM transport agree with the implementation. The stated alternative transport gain follows algebraically from reconstructing noise after replacing the clean estimate.
- The full trajectory energy gradient is distinct from the local instantaneous curvature metric. The draft correctly preserves this distinction and does not present the local Jacobian as the whole-path gradient.
- Gradient balancing creates weights that remain fixed within the energy trial. The draft's “locally balanced energy” wording is therefore appropriate.
- Exact boundary/derivative-hull properties are distinguished from numerical geometry and propagation checks. No continuous-time collision certificate or exact posterior-sampling theorem is claimed.
- The physical controller reads joint references and actual state; the world goals are checked separately. Recorded-input replay supports reproducibility, while the actual terminal/clearance/torque measurements support execution.

### Narrative and contribution

The Introduction follows engineering demand, path-dependent problem emergence, prior method categories, three concrete limitations, proposed framework, contributions, and roadmap. Related work synthesizes space dynamics, continuum geometry/actuation, and diffusion trajectory priors. Results connect the same-endpoint spread to terminal correction, the four-method comparison to refinement, and native execution to the representation/actuation chain. The wording is affirmative and quantitative. The six-task analytic result is reported directly, rather than converted into an unsupported learning-advantage claim.

The title's “multimodal motion priors” accurately describes the training design. The draft distinguishes generated trajectory diversity from attributing performance to training-mode multiplicity. Stronger independent-distribution and mode-count conclusions can be added when their existing planned experiments are completed; they are not prerequisites for delivering this complete first draft.

## Additional reviewed inputs

In addition to the parent's `inputs.json`, this review read `ffgd/{data,model,conditioning,execution,physics,propagation,costs,guidance_metric,diffusion}.py`, `ffgd/baselines/compare.py`, `artifacts/ffgd/joint_pair_scope/paired_audit.json`, the dataset/training manifests, and `paper/sources/webster2010design.json`. The parent may include these in the trace input index. No changes were made to any input or ongoing benchmark process.
