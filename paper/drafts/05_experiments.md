<!--
Problem Alignment Notes:
- Problem IDs covered: P1-P3; results tied to representation, refinement, and execution contributions.
- Evidence used: completed six-task comparison, dataset family metadata, engineering_summary.json.
- Claims not yet supported: independent TEST24 aggregate, single-mode attribution and application demonstrations.
-->
## Experimental evaluation {#sec:experiments}

### Setup and comparison protocol

The evaluation uses the fixed free-floating hybrid dual-arm model with 17 planning variables and 67 torque actuators. Table~\ref{tab:settings} summarizes the main settings. The dataset contains 6,400 trajectories from 1,280 complete five-mode families. We allocate 1,024 families to training and 256 to validation, yielding 5,120 and 1,280 trajectories, respectively. Generation considered 1,511 endpoint families and 7,025 proposals before retaining the complete dataset. The maximum observed within-family terminal position deviation is 19.83 mm, inside the prescribed 20 mm approximate envelope.

The conditional Transformer is trained for 6,500 AdamW updates with batch size 64 and learning rate $4\times10^{-4}$. Validation selects the exponential-moving-average checkpoint at update 5,000. All learned methods use that checkpoint, the same trajectory normalization, the same 32 DDIM levels, and the paired seeds 84611 and 84623. The two seeds generate different intermediate trajectories for all six evaluated tasks.

The completed development benchmark contains six previously observed tasks with durations of 8, 12, or 16 s. Their initial states and joint endpoints are distinct from the training families. World targets are constructed from a direct joint-motion witness; the planner receives the public initial state, nominal joint goal, and desired world poses. We evaluate two candidates per method and task. A task succeeds if at least one of its two candidates satisfies every acceptance condition.

Four methods isolate the roles of generation and refinement. **Bare diffusion** samples the learned prior with physical guidance disabled. **Analytic + optimization** uses a direct quintic initializer for the first candidate and a public randomized-intermediate initializer for the second, followed by the common physical update routine. **Diffusion + post-refinement** applies that routine to the completed bare-diffusion output. **FFGD** distributes the same update budget across the final 12 denoising evaluations. The three methods with refinement each receive 12 full-path gradients, 12 local-metric refreshes, and at most 36 physical energy evaluations per candidate. Both standalone refinement baselines use a common scalar coordinate scale of 0.1641 rad; the diffusion sampling state uses the checkpoint normalization. All runs use four CPU threads and a 450 s task-level time cap.

Candidate accuracy is measured by the larger of the two terminal position errors and the larger of the two orientation errors. Reported error statistics include every candidate, including rejected ones. Clearance is the minimum whole-body signed gap reported by independent validation. Task-level wall time includes both candidate generations and their planning-time validation. A separate verification rerun records additional checks outside this timing interval.

<!-- asset:tab_settings -->

### Strict feasibility and terminal alignment

Table~\ref{tab:comparison} reports the complete four-method result. FFGD satisfies all task and physical conditions in 12/12 candidates and solves all six tasks. Bare diffusion achieves 0/12 strict candidates. Guidance reduces median maximum-dual-tip position error from 11.79 to 3.23 mm, a 72.6\% reduction, and reduces the worst error from 26.06 to 3.55 mm. The median orientation error changes from 0.84 to 0.60 degrees. These paired results quantify the role of coupled physical refinement in converting approximate learned motions into precise world-frame trajectories.

Analytic initialization with optimization also produces 12/12 valid candidates, with a median position error of 3.28 mm. Post-refinement produces 11/12 valid candidates and solves all six tasks. Median task-level times are 40.21 s for analytic optimization, 42.28 s for post-refinement, and 41.28 s for FFGD. The 11.28 s bare-diffusion result measures generation and validation without physical updates. The direct-witness construction gives the analytic baseline a well-aligned joint-motion reference. Within this development setting, the three refined methods reach a similar terminal-accuracy scale, while the placement of refinement changes one candidate's whole-body feasibility.

<!-- asset:tab_comparison -->

<!-- asset:fig_comparison -->

### Same-endpoint path dependence

Figure~\ref{fig:pathdependence} examines the mechanism behind approximate world-frame targets. For each validation family, we compare its four alternate paths with the direct mode while keeping the actual joint endpoints, initial base state, and duration fixed. Across 1,024 alternate paths, median terminal position difference is 2.38 mm and the maximum is 16.64 mm. A total of 161 paths, or 15.7\%, exceed the 5 mm planning tolerance. These paths occur in 108 of the 256 validation families. The corresponding median and maximum orientation differences are 0.097 and 0.488 degrees.

The path-spread experiment isolates free-floating path dependence because the actual joint endpoints coincide. The generation experiment includes additional contributions from nominal-endpoint perturbation and approximation by the learned prior. Their distinction explains why the bare-sampling errors in Table~\ref{tab:comparison} exceed the median same-endpoint spread. Together, the results support the representation choice: joint-motion families provide nearby alternatives, and terminal-adjustable physical guidance resolves their world-frame consequences.

<!-- asset:fig_pathdependence -->

### Guidance placement and whole-body clearance

The first seed of task D1 supplies a direct comparison of in-denoising and post-generation refinement. The post-refined trajectory reaches terminal position and orientation errors of 4.10 mm and 0.535 degrees, respectively, but its minimum gap is $-12.83$ mm. FFGD with the same initial noise reaches 3.45 mm and 0.533 degrees with a positive gap of 6.73 mm. Thus both candidates satisfy the terminal pose thresholds, and whole-body geometry determines their different feasibility outcomes.

The refinement budgets are matched, and the post-refinement initializer is exactly the bare-diffusion output. Across the paired runs, physical updates at 8--11 nonfinal denoising steps are consumed by later network evaluations. These observations connect the state-transport mechanism in Eq.~\eqref{eq:transport} to an actual whole-trajectory difference. Interleaving the learned update and physical correction provides another trajectory evolution under the same physical-call budget, producing the collision-free outcome in this case.

### Native execution and independent replay

One valid FFGD candidate per task is selected using the recorded planning criterion and executed in the native simulator. All six executions pass the terminal and physical checks. Across 160,000 integration steps, the maximum actual terminal position error is 3.326 mm and the maximum orientation error is 0.649 degrees. Minimum whole-body clearance is 8.462 mm. The peak actuator utilization is 2.005\% of its torque limit, with zero saturation steps and no safety termination. Figure~\ref{fig:native} shows the per-task accuracy and torque values, and Table~\ref{tab:native} summarizes the execution evidence.

<!-- asset:fig_native -->

<!-- asset:tab_native -->

Independent replay reproduces every stored execution state with maximum absolute difference zero at the saved numerical precision. A separate source-and-asset checkout reproduces a selected 8 s case, including identical spline control points and 16,000 native integration steps. These results complete the representation-to-execution contribution: the generated 17-dimensional reference produces accurate world-frame motion through the full 67-actuator floating model and its recorded physical inputs.
