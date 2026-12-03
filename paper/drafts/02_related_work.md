<!--
Problem Alignment Notes:
- Problem IDs covered: P1-P3.
- Contributions supported: shared momentum-coupled physical mapping and guidance transport.
- Evidence used: supplied reference PDFs and verified primary literature.
- Claims not yet supported: comparisons of speed or success against external published planners.
-->
## Related work {#sec:related}

### Free-floating manipulation

The dynamics of a spacecraft-mounted manipulator links arm motion to the translational and rotational motion of its base. The momentum formulation makes this coupling explicit and supports generalized velocity mappings, trajectory prediction, and model-based control. Wilde et al. present a systematic derivation of these relationships for free-floating spacecraft-manipulator systems \citep{wilde2018equations}. For planning, the configuration-dependent coupling means that integrating different joint paths can produce different base attitudes. The present work uses this relationship as a differentiable component of trajectory generation. A single propagated base pose determines the world-frame kinematics of both arms, so a modification to either arm can alter the task and collision residuals of the other. This whole-path dependency is the physical link addressed by FFGD.

### Continuum geometry and actuator-aware planning

Piecewise constant-curvature models express a continuum backbone through a compact set of shape variables. Webster and Jones organize this representation into a robot-specific mapping from actuation to shape and a general mapping from shape to spatial geometry \citep{webster2010design}. Such representations are useful when motion planning must evaluate the complete robot over many candidate configurations. In a hybrid system, the continuum coordinates can be combined with rigid-joint coordinates while retaining their distinct geometric effects. Our implementation uses ten continuum bending coordinates and seven rigid joints, then maps this 17-dimensional reference into the fixed 67-coordinate multibody model. The reduced shape variables define a planning manifold; native execution evolves all actuated coordinates under force input.

Zhang et al. develop actuator-aware diffusion planning for hyper-redundant tendon-driven continuum robots \citep{zhang2027actuator}. Their method generates B-spline control points and incorporates joint, task, and tendon constraints through denoising guidance. A constant tendon Jacobian under the robot's small-angle operating model makes actuator residuals efficient to propagate. We adopt the associated principle of learning multiple motion curves for a common endpoint condition and applying physical constraints to trajectory parameters. The space-robot setting adds an unactuated moving base and simultaneous world-frame targets for two different arms. Accordingly, the physical map here combines momentum propagation with floating-base inverse dynamics and the specified torque actuators. This supplies the actuation and kinematic dependencies required by the current robot model.

### Diffusion priors for complete motion trajectories

Denoising diffusion models learn a distribution by recovering structured samples from progressively corrupted data \citep{ho2020denoising}. DDIM supports a shorter deterministic sampling schedule for a trained denoiser \citep{song2021denoising}. Motion Planning Diffusion applies this generative framework to robot trajectories and combines learned priors with cost gradients during sampling. Its spline representation provides smooth paths with fewer parameters than dense waypoint sequences \citep{carvalho2025motion}. These ideas directly motivate our use of a conditional model over complete spline parameters. The representation retains every coordinate allowed by the boundary constraints, including terminal correction, while the physics gradient reaches those coordinates through the floating-base rollout.

PccDiffuser generates multiple configuration-space paths for continuum robots, conditions the model on initial configuration, target tip position, and obstacle information, and incorporates differential kinematics during denoising \citep{qiu2026pccdiffuser}. Its geometric paths are subsequently assigned execution times under actuator constraints. FFGD uses a specified physical duration during both training and inference. Time-scaled spline derivatives therefore enter actuator evaluation throughout generation.
\ifffgdvtwo
In FFGD-V2, the denoiser conditions on both desired terminal poses and the scene, together with an auxiliary endpoint estimate derived from public inputs. Physical guidance evaluates the resulting joint trajectories through the same whole-path model that predicts spacecraft reactions.
\else
The nominal joint endpoint conditions the learned motion prior, whereas the exact world-frame goals and current geometry enter the physical energy. This conditioning structure supports a reusable prior whose samples are adapted through the same coupled model that predicts spacecraft reactions.
\fi

The common theme across these methods is that a learned motion distribution and a physical task model provide complementary information. FFGD develops this combination for free-floating hybrid dual-arm motion through three explicit links: whole-path momentum coupling, a terminal-adjustable spline representation, and transport of physical corrections into subsequent denoising states. The experiments isolate guidance, its placement, and initialization through controlled variants of this shared planning pipeline.
