<!--
Problem Alignment Notes:
- Problem IDs covered: P1-P3.
- Contributions supported: complementary learned/physical roles and measured execution.
- Evidence used: completed benchmark and path-family measurements.
- Claims not yet supported: data-scaling or independently measured multimodal-training gains.
-->
## Discussion {#sec:discussion}

The learned prior and the physical model address different parts of the planning problem. Endpoint-conditioned families describe how the two arms can move together, while the coupled rollout evaluates what each motion does to the spacecraft and the world-frame task. The observed 2.38 mm median same-endpoint displacement is small relative to the robot's workspace, yet its upper tail crosses the 5 mm task threshold in 15.7\% of validation alternatives. This scale makes approximate motion learning useful: the dataset preserves several path shapes within a bounded task envelope, and online guidance supplies the final alignment.

The terminal correction block is central to this division of roles. A nominal joint goal provides a stable conditioning signal, while the 17 free terminal coordinates allow world-pose correction to be shared between endpoint adjustment and path reshaping. The complete 323-dimensional representation also permits an interior motion to change when collision or actuation costs demand it. Both arms and the spacecraft remain coupled through the same rollout, so these changes are evaluated against the full task.

The development comparison identifies where refinement changes performance. All three refined methods reach approximately 3.2--3.3 mm median position error, consistent with the interior tolerance target of the guidance objective. The distinct outcome of the paired post-refinement collision case concerns path feasibility rather than endpoint accuracy. This makes whole-body clearance and strict candidate feasibility necessary complements to pose-error summaries. The recorded generation diversity demonstrates alternative motion samples; attributing performance gains specifically to the number of training modes requires comparison under controlled training and refinement budgets.

The execution results give an operational interpretation to the generated motion. Native torque control tracks the selected references while the spacecraft evolves under physical reactions. The measured torque utilization and replay consistency connect a valid reduced trajectory to its realized multibody motion. The next application studies are rigid-arm capture positioning and continuum-arm multi-waypoint inspection, expressed through the same task interface. Their evaluation will extend the time-dependent task requirements while preserving the shared generation, validation, and execution chain.
