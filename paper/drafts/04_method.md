<!--
Problem Alignment Notes:
- Problem IDs covered: P1-P3.
- Contributions supported: coupled mapping, terminal-adjustable representation, in-denoising transport, execution chain.
- Evidence used: data.py, model.py, training.py, diffusion.py, costs.py, guidance_metric.py, execution.py.
- Claims not yet supported: exact posterior sampling, global optimality, or continuous-time collision certification.
-->
## Multimodal prior and physics-guided generation {#sec:method}

### Constructing approximate motion families

The prior learns several motions for each sampled joint endpoint pair. Following the joint-pair construction used by the actuator-aware reference project \citep{zhang2027actuator}, we sample $\boldsymbol q_s$ and $\boldsymbol q_g$ inside the planning limits and assign a duration from $\{8,12,16\}$ s. Initial configurations vary within a 0.4 rad neighborhood of the nominal configuration, and goal excursions extend up to 0.6 rad per coordinate. Each family shares its initial physical state, actual joint endpoints, duration, and model condition.

The direct mode follows a straight joint-space path with a quintic timing law,

\begin{equation}
\boldsymbol q_0(u)=\boldsymbol q_s+h(u)(\boldsymbol q_g-\boldsymbol q_s),
\qquad h(u)=10u^3-15u^4+6u^5,
\label{eq:quintic}
\end{equation}

where $u=t/T$. Four alternative modes pass through randomized intermediate configurations. For each, we draw $u_m\sim\mathcal U(0.23,0.77)$ and $\boldsymbol q_m=(\boldsymbol q_s+\boldsymbol q_g)/2+\boldsymbol\epsilon_m$, with independently uniform components of $\boldsymbol\epsilon_m$ in $[-0.1,0.1]$ rad. A sixth-degree polynomial satisfying the desired intermediate value and zero endpoint velocities and accelerations is

\begin{equation}
\boldsymbol q_m^{\mathrm{path}}(u)=\boldsymbol q_0(u)
+\left[\frac{u(1-u)}{u_m(1-u_m)}\right]^3
\bigl(\boldsymbol q_m-\boldsymbol q_0(u_m)\bigr).
\label{eq:sextic}
\end{equation}

We sample each curve at 101 normalized times and fit the interior spline controls by least squares, fixing the first three and last three controls at the true joint endpoints. The resulting cubic representation preserves the rest-to-rest boundary conditions. A candidate is checked against configuration and derivative bounds using spline control hulls, followed by native free-floating propagation, sampled whole-body geometry, and actuator evaluation. Alternative paths must remain within a 20 mm and 3.5 degree world-pose envelope around the direct mode's terminal poses. A separation requirement preserves distinct curves within each family. Failed proposals are resampled within a fixed per-mode budget, and only complete five-mode families enter training.

We form the public nominal endpoint by adding a shared family perturbation of standard deviation 0.0035 rad to $\boldsymbol q_g$ and clipping the result to the joint limits. This perturbation trains terminal correction within the full spline representation. The approximate world-pose envelope serves a different purpose: it retains physically screened paths whose common joint endpoint produces nearby, path-dependent world poses. Both sources of approximation are then handled by online physical guidance. Splitting entire families into TRAIN and VAL keeps all five alternatives for a boundary condition in the same partition. The affine normalization $\boldsymbol x=(\boldsymbol z-\boldsymbol\mu)\oslash\boldsymbol\sigma$ is fitted on TRAIN only.

### Conditional trajectory diffusion

The learned condition contains four 32-dimensional tokens describing initial joint position and duration, initial joint velocity, base pose and momentum/velocity, and the nominal joint displacement. The world-frame target poses and obstacle geometry are supplied to the physical model. The 323 normalized trajectory coordinates are grouped into 19 tokens with 17 coordinates each. A Transformer decoder \citep{vaswani2017attention} uses self-attention across these trajectory tokens and cross-attention to the condition tokens. The network has three layers, four attention heads, and hidden width 128.

We use the velocity parameterization of diffusion \citep{salimans2022progressive}. For diffusion index $k$, define $a_k=\sqrt{\bar\alpha_k}$ and $s_k=\sqrt{1-\bar\alpha_k}$. The forward perturbation and regression target are

\begin{align}
\boldsymbol x_k&=a_k\boldsymbol x_0+s_k\boldsymbol\epsilon,
\qquad\boldsymbol\epsilon\sim\mathcal N(0,I),\\
\boldsymbol v_k&=a_k\boldsymbol\epsilon-s_k\boldsymbol x_0,\\
\mathcal L(\theta)&=\mathbb E\!\left[\|v_\theta(\boldsymbol x_k,k,\boldsymbol c)-\boldsymbol v_k\|_2^2\right].
\label{eq:training}
\end{align}

Training samples noise levels from a 1,000-step schedule. At inference, each candidate starts from fresh Gaussian noise and uses a 32-evaluation DDIM schedule. Different initial noise samples produce complete alternative trajectories under the same condition. No learned coordinate is removed during sampling.

### Coupled physical energy

At each guided denoising step, the clean estimate is decoded through Eq.~\eqref{eq:chain}. The physical objective is

\begin{equation}
E=E_{\mathrm{task}}+E_{\mathrm{collision}}+E_{\mathrm{joint}}
+E_{\mathrm{actuator}}+10^{-3}E_{\mathrm{smooth}}.
\label{eq:energy}
\end{equation}

The task residuals divide position and orientation errors by their respective acceptance tolerances. Guidance uses a target fraction of 0.65, creating an interior accuracy margin. For a positive violation $r_+=\max(r,0)$, the task penalty is $\rho(r)=r_+^2+0.25\ell(r_+)$, where $\ell(a)=a^2/(2b)$ for $a<b$, $\ell(a)=a-b/2$ otherwise, and $b=0.05$. The task energy combines mean endpoint obligations with their fourth norm. This construction keeps a poorly aligned arm influential while reducing pressure on an already aligned one.

The collision term evaluates differentiable convex-support gaps for eligible self and environment pairs, with a 2 mm guide buffer. Pairwise violations are aggregated locally and across time using mean and fourth-norm contributions. The joint term combines configuration limits with control-hull velocity and acceleration bounds and peak penalties. The actuator term normalizes torque by 80\% of each channel's limit and aggregates both average and peak violations. Finally, $E_{\mathrm{smooth}}$ is the time-averaged mean squared joint acceleration. These terms share the same propagated state, so a change to a joint coordinate contributes simultaneously to base motion, target error, clearance, and torque demand.

Gradients of the full energy are differentiated through the complete path. A positive-definite metric coordinates the descent direction across trajectory scales. It combines a diagonal coordinate metric, an acceleration operator, and local task/collision curvature,

\begin{equation}
G=D+48A_2^\top A_2+H_{\mathrm{local}},\qquad G\succ0.
\label{eq:metric}
\end{equation}

Here $A_2$ includes normalized acceleration limits and time quadrature. The diagonal is $D=\operatorname{diag}(\boldsymbol\sigma^2/\overline{\sigma^2})$ when $s_k\leq0.20$, and $D=I$ at larger noise levels. The local curvature uses instantaneous momentum-consistent spatial Jacobians at the current propagated states. It supplies an efficient direction metric, while the gradient and trial energy retain the full propagation history. Active term gradients are balanced in this metric to control dominance; a late-stage correction adjusts weights when opposing residuals obstruct progress. The candidate update is accepted according to the locally balanced energy with its weights fixed during that update.

### Physical correction inside DDIM

At an active denoising step, the network gives a clean estimate and a noise estimate,

\begin{equation}
\widehat{\boldsymbol x}_{0,k}=a_k\boldsymbol x_k-s_kv_\theta(\boldsymbol x_k,k,\boldsymbol c),
\qquad
\widehat{\boldsymbol\epsilon}_k=s_k\boldsymbol x_k+a_kv_\theta(\boldsymbol x_k,k,\boldsymbol c).
\label{eq:estimate}
\end{equation}

Let $\widetilde E_k$ denote the balanced physical energy evaluated at $\boldsymbol z=\boldsymbol\mu+\boldsymbol\sigma\odot\widehat{\boldsymbol x}_{0,k}$. Its gradient $\boldsymbol g_k$ is taken with respect to the normalized clean coordinates. We propose

\begin{equation}
\widetilde{\boldsymbol x}_{0,k}
=\widehat{\boldsymbol x}_{0,k}-\eta_kG_k^{-1}\boldsymbol g_k.
\label{eq:guide}
\end{equation}

The initial coefficient is $1.4\widetilde E_k/(\boldsymbol g_k^\top G_k^{-1}\boldsymbol g_k+\varepsilon)$. At the active low-noise levels, a 0.60 rad control-space norm cap and a 0.05 rad maximum control-point change restrict the update. At most two energy trials choose a non-increasing step; a rejected proposal leaves the current clean estimate in place. Guidance performs one update at each of the final 12 network evaluations.

The next DDIM state combines the guided clean estimate with the retained network noise estimate,

\begin{equation}
\boldsymbol x_{k'}=a_{k'}\widetilde{\boldsymbol x}_{0,k}
+s_{k'}\widehat{\boldsymbol\epsilon}_k,
\qquad k'<k.
\label{eq:transport}
\end{equation}

Thus a clean correction $\Delta\boldsymbol x_0$ enters the next state with gain $a_{k'}$. The next Transformer evaluation consumes this modified state. This explicit transport matters at low noise: recomputing noise from the guided clean estimate would instead give correction gain $a_{k'}-s_{k'}a_k/s_k$, which can be small for nearby levels. Retaining the network estimate preserves a direct channel from physical refinement to subsequent generation. At the final transition, $a_{k'}=1$ and $s_{k'}=0$, giving the completed trajectory parameters. Algorithm~\ref{alg:ffgd} summarizes the process.

<!-- asset:alg_ffgd -->

### Independent validation and torque execution

The final candidate is evaluated using native model quantities and an adaptively refined time grid. Validation checks the two terminal poses, whole-body geometry, configuration and derivative bounds, actuator demands, and propagation consistency. It reads the candidate without changing its controls, duration, or targets. A selected valid candidate supplies the reference to a joint-space controller,

\begin{equation}
\boldsymbol\tau_{\mathrm{cmd}}=\operatorname{sat}_{\boldsymbol\tau_{\max}}
\left[\boldsymbol\tau_{\mathrm{ff}}+K_p(B\boldsymbol q-\boldsymbol q_a^{\mathrm{actual}})
+K_d(B\dot{\boldsymbol q}-\dot{\boldsymbol q}_a^{\mathrm{actual}})\right].
\label{eq:control}
\end{equation}

The feedforward term uses Eq.~\eqref{eq:torque} at the current physical state. MuJoCo \citep{todorov2012mujoco} integrates the full floating system from its restored initial state under the applied torques. The controller tracks joint references; exact world goals are evaluated separately. An independent replay restores the initial state once and re-applies the recorded control inputs and external-force protocol. Comparing the replayed state sequence with the execution sequence verifies that the reported motion follows the recorded physical inputs.
