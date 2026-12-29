# AWaVO simulation experiments

[ICML 2024 paper](https://proceedings.mlr.press/v235/wang24bf.html) · [Reproduction report](REPORT.md) · [Test results](evidence/metrics.md) · [Results by seed](evidence/seeds.csv)

This PyTorch package implements **Adaptive Wasserstein Variational Optimization (AWaVO)** for CartPole and Acrobot in Gymnasium and for Walker and Drone in GUARD. Section 4 and Algorithm 2 of the paper call the method **Adaptive Sliced Wasserstein Variational Optimization**.

AWaVO combines Optimality-Rectified Policy Optimization using Distributional Representation (ORPO-DR) with Wasserstein Variational Inference (WVI). Both implementations use the Adaptive Generalized Sliced Wasserstein Distance (A-GSWD). The [reproduction report](REPORT.md) describes the approximations and the discrepancies with Figure 3.

## Installation

The experiments used Python 3.12. From the repository root, install the package and the test dependencies.

```bash
cd awavo
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e '.[test]'
```

Run the remaining commands from the directory containing `run.sh`. Walker and Drone require the [GUARD dependencies](#walker-and-drone-in-guard).

## Train and evaluate a policy

The demo trains for 16 CartPole episodes, saves a checkpoint and evaluates the reloaded policy.

```bash
bash run.sh demo
bash run.sh test
```

For a full CartPole run, train for 1,400 episodes and evaluate the checkpoint selected on the validation set.

```bash
bash run.sh train --env cartpole --estimator gae --episodes 1400 --seed 0
bash run.sh eval --ckpt runs/cartpole/seed0/selected.pt --episodes 32
```

The default output directory is `runs/<env>/seed<seed>/`. Set a different `--logdir` for each experiment to avoid overwriting an earlier run. The installed commands are `awavo-train`, `awavo-eval` and `awavo-study`. The shell script sets the source and GUARD import paths. Use `AWAVO_PYTHON` to select a Python interpreter.

## Policy update and inference

| Option | Policy update | Critic loss | Action selection |
|---|---|---|---|
| `--estimator direct` | Differentiate the expected state-action value for discrete actions or use the continuous action gradient in Equation (8) | Empirical 1-Wasserstein distance | Sample from an approximate posterior over candidate actions |
| `--estimator gae` (default) | Clipped policy gradient with generalized advantage estimation (GAE) | Quantile Huber loss | Sample from the actor trained to approximate the posterior |

Direct follows Algorithms 1 and 2 more closely. GAE is an implementation variant. The estimators differ in several respects, so their performance difference cannot be attributed to advantage estimation alone.

```bash
bash run.sh train --env acrobot --estimator direct --entropy 0.03 --episodes 1000 --logdir runs/direct-local
bash run.sh train --env acrobot --estimator gae --entropy 0.03 --episodes 1000 --logdir runs/gae-local
bash run.sh train --help
```

## Walker and Drone in GUARD

The adapter uses [GUARD revision 5f62eb7](https://github.com/intelligent-control-lab/guard/tree/5f62eb77fee4e90eea0bd89fba2c2a57fa225774). The setup script retrieves the required files. To use an existing checkout, pass `--checkout /path/to/guard` to `tools/prepare_guard.py`.

```bash
python -m pip install -r requirements-guard.txt
python -m pip install -e '.[test,guard]'
test -f guard-runtime/SOURCE || python tools/prepare_guard.py
TEST_GUARD=1 bash run.sh test
bash run.sh train --env guard-walker --rollouts 2 --episodes 16 --eval-every 8 --eval-episodes 8 --test-episodes 12
bash run.sh train --env guard-drone --rollouts 2 --episodes 16 --eval-every 8 --eval-episodes 8 --test-episodes 12
```

The default tasks are `Goal_Walker_8Hazards` and `Goal_Drone_8Hazards`. Use `--guard-task` to choose another GUARD configuration for the same robot. GUARD imports the legacy Gym package, which may print a maintenance warning.

When using the installed commands directly, set the import paths in the current shell.

```bash
export PYTHONPATH="$PWD/guard-runtime/safe_rl_envs:$PWD/guard-runtime${PYTHONPATH:+:$PYTHONPATH}"
```

## Run the four-task study

Each study command trains one estimator on four tasks with seeds 0–9. Use `--tasks cartpole acrobot` to restrict the study to Gymnasium or `--seeds 0 1` for a shorter run. The summary command expects all 80 runs.

```bash
bash run.sh study --jobs 4 --estimator gae --logdir runs/repeat/gae
bash run.sh study --jobs 4 --estimator direct --logdir runs/repeat/direct
bash run.sh summarize runs/repeat --out runs/repeat/summary
```

The GUARD study uses 16 episodes per seed, or 8,000 environment steps. For a separate experiment with 8,000 **episodes** per seed, add `--tasks guard-walker guard-drone --guard-episodes 8000 --eval-every 200` and choose a new log directory. That setting allows up to four million steps per task and seed. The reported results use the shorter budget.

For individual training runs, choose either `--episodes` or `--total-steps`. The step budget takes effect at the end of a rollout batch. The logs record the actual number of environment steps.

## Verify checkpoints

The repository includes summary and per-seed data. The commands below use the checkpoints from the study above. For the experiment archive, substitute `runs/verified` for `runs/repeat`.

```bash
bash run.sh eval --ckpt runs/repeat/gae/cartpole/seed0/selected.pt --episodes 32
bash run.sh verify runs/repeat/gae/cartpole/seed0
bash run.sh verify runs/repeat/*/*/seed*
```

Verification reloads both checkpoints and compares every test metric with `results.json` using relative tolerance `1e-6` and absolute tolerance `1e-7`. Results may vary across devices and library versions.

## Run files

| File | Contents |
|---|---|
| `config.json` | Task, constraint limits, training budget, seed, hyperparameters and PyTorch version |
| `train.csv` | Environment steps, active objective, losses, cumulative return and constraint values for each rollout batch |
| `validation.csv` | Validation returns and discounted and undiscounted constraint values |
| `selected.pt`, `final.pt` | Actor and critic parameters and configuration for evaluation. Optimizer and replay states are omitted. |
| `results.json` | Test metrics before training, after the last update and at the checkpoint selected on the validation set |

Version 0.2 changes the model architecture and training arguments. Checkpoints from version 0.1 are incompatible. See `bash run.sh train --help` for the current options.
