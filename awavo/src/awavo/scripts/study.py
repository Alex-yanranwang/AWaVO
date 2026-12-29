"""Repeat the four experiments with separate logs and independent training seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys


def main():
    from awavo.scripts.train import TASKS
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=["cartpole", "acrobot", "guard-walker", "guard-drone"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(10)))
    p.add_argument("--jobs", default=1, type=int)
    p.add_argument("--estimator", choices=["direct", "gae"], default="gae")
    p.add_argument("--logdir", type=Path, required=True)
    p.add_argument("--guard-episodes", type=int, default=16)
    p.add_argument("--eval-every", type=int, default=8, help="GUARD validation interval in episodes")
    opts = p.parse_args()
    opts.logdir.mkdir(parents=True, exist_ok=True)

    def launch(pair):
        task, seed = pair
        extra = ["--entropy", ".03"] if task == "acrobot" else []
        if task.startswith("guard-"):
            extra = ["--rollouts", "2", "--eval-episodes", "8", "--eval-every", str(opts.eval_every),
                     "--test-episodes", "12", "--episodes", str(opts.guard_episodes)]
        command = [sys.executable, "-m", "awavo.scripts.train", "--env", task,
                   "--estimator", opts.estimator, "--seed", str(seed), "--logdir", str(opts.logdir)]
        log = opts.logdir / f"{task}_{seed}.log"
        with log.open("w") as stream:
            result = subprocess.run(command + extra, stdout=stream, stderr=stream)
        if result.returncode:
            raise RuntimeError(f"Run failed, see {log}")
        print(f"Completed {task} seed {seed}", flush=True)

    with ThreadPoolExecutor(opts.jobs) as pool:
        list(pool.map(launch, [(env, seed) for seed in opts.seeds for env in opts.tasks]))


if __name__ == "__main__":
    main()
