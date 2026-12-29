# AWaVO reproduction study

[Training instructions](README.md) · [All test metrics](evidence/metrics.md) · [Per-seed results](evidence/seeds.csv) · [Summary with discounted constraint values](evidence/summary.csv)

We evaluated two implementations of AWaVO across four simulated tasks, using ten training seeds per task and estimator. The 80 runs used 13,522,996 training environment steps. Both implementations improved the mean cumulative return on CartPole and Acrobot, with substantial variation across seeds. Neither approached the Walker and Drone returns in [Figure 3 of Wang, Qian and Boyle (ICML 2024)](https://proceedings.mlr.press/v235/wang24bf.html). These experiments do not reproduce the published curves or establish the theoretical convergence rate.

![Test cumulative returns for each task before training, after the final update and at the validation-selected checkpoint. Dots denote training seeds and bars denote means.](evidence/returns.svg)

## Test results

The table reports held-out performance for checkpoints selected on a separate validation set. Cumulative return is the mean of ten per-seed test averages ± their sample standard deviation. Constraint values are mean undiscounted episode costs. A seed meets the limits when all its mean test costs are within their respective limits. An episode meets the limits when all its own costs are within those limits. Neither test applies the training tolerance.

| Estimator | Task | Cumulative return | Constraint 1 | Constraint 2 | Seeds within limits | Episodes within limits |
|---|---|---:|---:|---:|---:|---:|
| GAE | CartPole | 174.34 ± 38.74 | 45.49 | 12.21 | 8/10 | 66.6% |
| GAE | Acrobot | 87.83 ± 41.98 | 17.66 | 28.42 | 9/10 | 82.8% |
| GAE | Walker | 0.09 ± 0.19 | 1.56 | — | 10/10 | 89.2% |
| GAE | Drone | −0.54 ± 0.20 | 0.10 | — | 10/10 | 97.5% |
| Direct | CartPole | 109.49 ± 44.72 | 43.23 | 25.81 | 7/10 | 60.3% |
| Direct | Acrobot | 13.24 ± 39.88 | 9.39 | 12.86 | 10/10 | 96.6% |
| Direct | Walker | −0.26 ± 0.15 | 3.77 | — | 7/10 | 81.7% |
| Direct | Drone | −0.30 ± 0.04 | 0.03 | — | 10/10 | 99.2% |

**CartPole.** With generalized advantage estimation (GAE), the mean return increased from 24.22 before training to 186.49 at the final update. The final mean position cost was 55.49, above the limit of 50. Only two seeds met both limits. Validation selection reduced the mean position cost to 45.49 and the mean return to 174.34.

**Acrobot.** The GAE variant achieved mean returns of 0.10 before training, 67.44 at the final update and 87.83 after validation selection. For Direct, nine selected checkpoints scored below 4 and one scored 126.72. A policy can incur little cost by rarely applying positive torque, even if it seldom reaches the target height.

**Walker and Drone.** The initial GAE returns were 0.41 for Walker and −0.57 for Drone. The selected checkpoints showed no consistent improvement across these tasks. The AWaVO curves in Figure 3 end near 54 and 14, respectively. These approximate readings provide context only. The training, selection and plotting code uses the measured simulation data.

## Implementation and relation to the paper

The [paper](https://proceedings.mlr.press/v235/wang24bf.html) introduces Adaptive Wasserstein Variational Optimization (AWaVO) in the abstract and calls it Adaptive Sliced Wasserstein Variational Optimization in Section 4 and Algorithm 2. The implementation combines the two components of Figure 2. The choices below specify how the experiments approximate the paper's formulation.

### Optimality-Rectified Policy Optimization using Distributional Representation (ORPO-DR)

The [trainer](src/awavo/algo/trainer.py) estimates each discounted constraint value in Equation (2) by averaging complete episode returns over a rollout batch. Following Algorithm 1, it maximizes expected reward if every constraint estimate is at most its limit plus the tolerance. Otherwise it minimizes the constraint with the largest excess. The critic fits the reward and all constraint distributions on every update. Only the actor switches objectives.

The critic uses a distributional Bellman target with a 20-step horizon and no bootstrapping across episode boundaries. The implementation interprets the time-step parameter in Table 2 as this horizon and separately uses 20 equally weighted quantile atoms per output. Targets use predictions frozen at the start of the update. The critic also replays one minibatch of frozen targets from the most recent eight rollout batches, or fewer if necessary.

| Setting | Value |
|---|---|
| Actor and critic | Two fully connected hidden layers, 128 units each |
| Actor and critic learning rates | CartPole 0.0005, Acrobot 0.005, GUARD 0.001 |
| Optimizer, minibatch size, replay capacity | Adam, 128, 1,000,000 transitions |
| Discount factor and constraint tolerance | γ = 0.998, τ<sub>c</sub> = 0.5 |
| Optimization schedule | Three epochs per batch of complete episodes, with a KL divergence limit of 0.01 |
| WVI loss coefficient | 0.2 |
| Entropy coefficient | Acrobot 0.03, all other tasks 0.01 |

The optimization schedule batches transitions instead of updating both networks at every environment step. Table 2 gives the network dimensions, learning rates, replay capacity, batch size and discount factor. The optimizer, update schedule, loss coefficients and interpretation of the time-step parameter are implementation choices.

### Wasserstein Variational Inference (WVI)

The [distributional critic](src/awavo/models/critics.py) uses four shared dropout masks at a rate of 5% before its output layer to approximate parameter uncertainty. The [optimality likelihood](src/awavo/algo/optimality.py) uses return atoms as a proxy for trajectory returns. For each output, it averages an exponential likelihood over atoms. Reward enters with a positive sign and each cost with a negative sign. Both inverse temperatures default to 0.5. The likelihoods are combined under a conditional independence approximation. This approximates the action posterior without fitting a full Bayesian model of the transition dynamics.

The [Adaptive Generalized Sliced Wasserstein Distance (A-GSWD)](src/awavo/algo/gswd.py) estimator uses order one and four state-dependent unit directions. Each defining function has the homogeneous cubic form (vᵀa)³. The two distributions share the same directions at each state. The estimator integrates the absolute difference between their weighted empirical cumulative distribution functions on each slice. A common offset cancels from the distance. The slicing head maximizes the discrepancy, while the policy minimizes it. The experiments do not establish injectivity for this finite set of slices.

### Policy update and inference execution

**Direct.** The critic loss is the empirical 1-Wasserstein distance between two equally weighted sets of atoms. The actor differentiates the mean of the critic's quantile outputs through the continuous action, following Equation (8) in Appendix C. For discrete actions, it differentiates the exact policy-weighted sum over actions. During inference, the policy samples from the approximate posterior over all discrete actions or eight bounded continuous action proposals. The discrete prior uses the actor probabilities. Continuous proposals come from the actor, with importance weighting in the policy loss. On a common finite support, assigning the posterior masses to the variational distribution gives zero distance on every slice. An additional A-GSWD term trains the actor to approximate those masses.

**GAE.** This variant retains the ORPO-DR constraint switch and WVI loss. It uses quantile Huber regression, a clipped policy gradient and generalized advantage estimation with λ = 0.95. At execution time the actor samples actions directly, amortizing inference. GAE and Direct differ in both optimization and inference, so the comparison does not isolate a single change.

## Task definitions and Figure 3

The paper reports a single constraint curve per task. This implementation records each Gymnasium constraint separately. The CSV fields `cost1` and `cost2` contain the undiscounted constraint values. The fields prefixed with `discounted_` contain the corresponding discounted values.

| Task | Reward and episode length | Constraint values and limits |
|---|---|---|
| CartPole | Gymnasium dynamics, +1 per step, up to 200 steps as specified in Appendix E.2 | Position in any of the five specified intervals and absolute pole angle above 6° are separate indicators. Each limit is 50. |
| Acrobot | Gymnasium RK4 dynamics for 500 steps, +1 at each step with end-effector height ≥ 0.5 | When the applied torque is +1, count positive angular velocity of the first link and positive relative angular velocity of the second link separately. Each limit is 50. |
| Walker | GUARD `Goal_Walker_8Hazards`, 10 joint torques, native reward, 500 steps | Aggregate GUARD cost, limit 6 |
| Drone | GUARD `Goal_Drone_8Hazards`, four control inputs, native reward, 500 steps | Aggregate GUARD cost, limit 0.5 |

Appendix E.2 specifies a positive per-step reward for CartPole, while Figure 3 shows negative cumulative returns for both Gym tasks. The mapping between those conventions and the aggregation of multiple constraints are unspecified. The Acrobot torque convention follows [Appendix A of Xu et al. (2021)](https://proceedings.mlr.press/v139/xu21a/xu21a-supp.pdf). The paper leaves the Acrobot termination and reward timing ambiguous. The optional `acrobot-time` task terminates at the target height and assigns −1 before success. It is excluded from the results above.

The figure labels the horizontal axis `TotalEnvInteracts`. The study treats 1,400 for CartPole and 1,000 for Acrobot as episode counts. CartPole therefore uses a policy-dependent number of steps. The GUARD runs interpret 8,000 as individual environment steps, or 16 full episodes per seed. That budget is too short to assess long-run navigation performance. The paper identifies the robot types but does not fully specify the GUARD configurations, layouts or cost normalization. The GUARD limits above are estimates from Figure 3. All reported returns retain the original task units.

## Evaluation protocol

- Training seeds were 0–9. The validation and test seed sequences started at 10,000,000 and 20,000,000, respectively. Models shared the same evaluation scenarios.
- Gymnasium runs used 16 validation episodes every 40 training episodes and 32 held-out test episodes. GUARD runs used eight validation episodes every eight training episodes and 12 test episodes.
- Among checkpoints satisfying every mean undiscounted validation constraint, selection maximized validation return. If no checkpoint was feasible, selection minimized the largest relative constraint violation, breaking ties by return. Test results did not enter selection.
- The [full table](evidence/metrics.md) includes initial, final and selected policies. Reloading the 160 saved actor–critic checkpoints reproduced the recorded test metrics for all 80 runs. This checks evaluation on the tested platform. Retraining on other devices or library versions may yield different trajectories.
- The experiments used an Apple Silicon CPU, Python 3.12, PyTorch 2.9.1, NumPy 1.26.4 and Gymnasium 1.1.1. The [GUARD engine](https://github.com/intelligent-control-lab/guard/tree/5f62eb77fee4e90eea0bd89fba2c2a57fa225774) used MuJoCo 3.3.7, Gym 0.26.2, xmltodict 1.1.1 and Pillow 13.0.0.

## Changes from the earlier implementation

The starting points were [the project overview](https://github.com/Alex-yanranwang/AWaVO/tree/0b641853211c320a40e7f7cecab0b59be8846786) and [the earlier implementation](https://github.com/Alex-yanranwang/AWaVO/tree/5145bf6b41fd8331061828a0498c5ff3fc63ed77/awavo).

| Issue | Change |
|---|---|
| The missing `awavo.dist` package prevented trainer imports | Include the quantile loss in the package and restrict the `dist` ignore rule to the build directory. |
| Detached critic outputs and discrete one-hot samples blocked policy gradients | Preserve continuous action gradients and enumerate discrete actions for Direct. Test the ORPO-DR and WVI gradients separately. |
| Action-based penalties and statewise feasibility checks differed from the task definitions | Use episode-level constraint estimates and the task-specific signals above. |
| Evaluation could alter training trajectories | Use separate environment pools and random streams. Restore the actor and critic from the same checkpoint. |
| Assumed environment IDs and missing GUARD costs could produce invalid results | Use the official engine, correct the observation dtype, isolate the random stream for 3D layouts and reject transitions with missing costs. |

A closer comparison with Figure 3 would require the original environment wrappers, plotting conventions, interaction counts per recorded point, GUARD configurations and per-seed logs. The study covers the four simulation tasks. It excludes baseline retraining, real-world quadrotor flight tasks, the probabilistic interpretation in Figure 7 and the Lorenz 96 experiment in Appendix E.5.
