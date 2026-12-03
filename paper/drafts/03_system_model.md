<!--
Problem Alignment Notes:
- Problem IDs covered: P1 and P3.
- Contributions supported: shared physical map, terminal freedom, native coordinate consistency.
- Evidence used: trajectory.py, propagation.py, physics.py, existing physical model.
- Claims not yet supported: general-contact dynamics or elastic-backbone identification.
-->
## System model and planning problem {#sec:model}

### Hybrid coordinates and floating-base dynamics

Let $\boldsymbol q=[\boldsymbol q_c^\top,\boldsymbol q_r^\top]^\top\in\mathbb R^{17}$ collect ten continuum shape coordinates and seven rigid-arm joints. The spacecraft pose is $X_b=(\boldsymbol p_b,R_b)\in\mathrm{SE}(3)$. A fixed linear embedding $B\in\mathbb R^{67\times17}$ maps the planning variables to actuated coordinates,

\begin{equation}
\boldsymbol q_a=B\boldsymbol q,\qquad
\dot{\boldsymbol q}_a=B\dot{\boldsymbol q},\qquad
\ddot{\boldsymbol q}_a=B\ddot{\boldsymbol q}.
\label{eq:embedding}
\end{equation}

The embedding, link geometry, masses, inertias, and actuator limits are fixed throughout data generation, planning, and evaluation. The planning model describes contact-free free-floating motion with no external wrench on the robot. Let $\boldsymbol P$ and $\boldsymbol L_O$ denote its conserved linear and angular momentum about a fixed world origin. With base velocity $\boldsymbol v_b=[\dot{\boldsymbol p}_b^\top,\boldsymbol\omega_b^\top]^\top$, where angular velocity is expressed in the base frame, momentum conservation gives

\begin{equation}
M_{bb}(X_b,\boldsymbol q)\boldsymbol v_b
+M_{ba}(X_b,\boldsymbol q)B\dot{\boldsymbol q}
=\begin{bmatrix}\boldsymbol P\\R_b^\top(\boldsymbol L_O-\boldsymbol p_b\times\boldsymbol P)\end{bmatrix}.
\label{eq:momentum}
\end{equation}

We solve this six-dimensional system at each propagation node and integrate the base pose with a Lie-group midpoint update. The arm reference determines the joint coordinates at both full and midpoint nodes. End-effector poses follow from the resulting common state, $X_i(t)=F_i(X_b(t),\boldsymbol q(t))$, for $i\in\{c,r\}$. Because $M_{bb}$ and $M_{ba}$ change along the motion, the terminal base pose is a functional of the path. Equal joint endpoints therefore permit different terminal world poses.

Actuator demand is computed from the same state and reference acceleration. Partitioning the multibody equations into base and actuated coordinates yields

\begin{align}
\boldsymbol a_b&=-M_{bb}^{-1}(M_{ba}B\ddot{\boldsymbol q}+\boldsymbol h_b),\\
\boldsymbol\tau_a&=M_{ab}\boldsymbol a_b+M_{aa}B\ddot{\boldsymbol q}+\boldsymbol h_a,
\label{eq:torque}
\end{align}

where $\boldsymbol h$ contains the velocity-dependent and other modeled bias forces. All 67 actuator channels participate in this calculation. Whole-body signed distances are evaluated on the same propagated configurations. Positive distance denotes clearance and negative distance denotes penetration.

### Full-dimensional spline representation

For a specified duration $T$, the complete joint trajectory is a clamped cubic B-spline with $K=24$ control points,

\begin{equation}
\boldsymbol q(t)=\sum_{j=0}^{K-1}N_{j,3}(t/T)\boldsymbol C_j,\qquad 0\leq t\leq T.
\label{eq:spline}
\end{equation}

Analytical derivatives include the factors $T^{-1}$ and $T^{-2}$. The boundary constraints prescribe initial position, initial velocity and acceleration, and terminal velocity and acceleration. Writing them as $A\operatorname{vec}(C)=\boldsymbol b$ gives the affine parameterization

\begin{equation}
\operatorname{vec}(C)=\boldsymbol c_{\mathrm{ref}}+N\boldsymbol z,
\qquad AN=0,\quad N^\top N=I,
\qquad\boldsymbol z\in\mathbb R^{323}.
\label{eq:codec}
\end{equation}

The five constraints per joint remove $5\times17$ coordinates from the $24\times17$ control matrix. The remaining 323 coordinates span the entire admissible linear space. An orthogonal cosine transform reorganizes the interior coordinates, while a separate 17-dimensional block controls terminal correction.
\ifffgdvtwo
When an auxiliary joint endpoint estimate is available, the codec constructs $\boldsymbol c_{\mathrm{ref}}$ from a rest-to-rest quintic fitted to the spline basis. The codec uses a constant initial-configuration reference when the estimate is unavailable or masked. Both references respect the same boundary constraints and leave the terminal configuration free to change.
\else
The reference $\boldsymbol c_{\mathrm{ref}}$ incorporates a public nominal joint goal $\boldsymbol q_{\mathrm{nom}}$ as its terminal coordinate origin. Terminal position is free to change under generation and guidance.
\fi
For the rest-to-rest tasks considered here, the first three control points coincide at the initial configuration, and the last three share an adjustable terminal configuration.

### Task definition and feasibility

\ifffgdvtwo
The public task specifies the initial state, duration, desired terminal world poses $X_c^*,X_r^*$, and scene geometry. The denoiser receives the desired poses and obstacle geometry expressed in the initial base frame. A public endpoint estimator supplies an auxiliary joint estimate to build the reference and condition the denoiser. The physical energy and independent verifier evaluate task feasibility in world coordinates.
\else
A task supplies the initial state, duration, nominal joint goal, desired world poses $X_c^*,X_r^*$, and scene geometry. These variables have distinct roles. The true endpoint $\boldsymbol q_g$ belongs to an offline motion family; $\boldsymbol q_{\mathrm{nom}}$ is the approximate condition available to the learned planner; and $X_i^*$ is the world-frame objective checked after generation.
\fi
At inference, the same spline parameters determine all physical quantities,

\begin{equation}
\boldsymbol z\longmapsto(\boldsymbol q,\dot{\boldsymbol q},\ddot{\boldsymbol q})
\longmapsto(X_b,X_c,X_r,\boldsymbol\tau_a,\boldsymbol d).
\label{eq:chain}
\end{equation}

For each arm, terminal position error is $e_{p,i}=\|\boldsymbol p_i(T)-\boldsymbol p_i^*\|_2$ and orientation error is $e_{R,i}=\|\operatorname{Log}((R_i^*)^\top R_i(T))\|_2$. A valid plan satisfies $e_{p,i}\leq5$ mm and $e_{R,i}\leq1$ degree for both arms, nonnegative whole-body clearance, and the prescribed configuration, velocity, acceleration, and torque limits. The optimization acts on approximate differentiable residuals; an independent numerical validator evaluates the resulting candidate under these fixed acceptance conditions.
