"""AWaVO simulation training, periodic validation and held-out evaluation."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import torch

from awavo.algo.trainer import AWaVOConfig
from awavo.rollout import Pool, metrics
from awavo.scripts.eval import evaluate
from awavo.utils.seed import set_seed

TASKS = ("cartpole", "acrobot", "acrobot-time", "guard-walker", "guard-drone")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env", required=True, choices=TASKS)
    p.add_argument("--guard-task")
    p.add_argument("--estimator", choices=["direct", "gae"], default="gae")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--logdir", type=Path, default=Path("runs"))
    budget = p.add_mutually_exclusive_group()
    budget.add_argument("--episodes", type=int)
    budget.add_argument("--total-steps", type=int, help="Stop after the first complete batch reaching this many steps.")
    p.add_argument("--rollouts", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=40, help="Validation period in episodes")
    p.add_argument("--eval-episodes", type=int, default=16)
    p.add_argument("--test-episodes", type=int, default=32)
    for name in ("actor_lr", "critic_lr", "gamma", "tau_c", "wvi_coef", "beta_r",
                 "beta_g", "entropy", "max_kl", "gae_lambda"):
        p.add_argument("--"+name.replace("_", "-"), type=float)
    for name in ("n_quantiles", "batch_size", "horizon", "epochs", "slices", "candidates", "capacity"):
        p.add_argument("--"+name.replace("_", "-"), type=int)
    args = p.parse_args(argv)
    if args.episodes is None and args.total_steps is None:
        args.episodes = 1400 if args.env == "cartpole" else 1000
        if args.env.startswith("guard"):
            args.episodes = 16
    for key, value in vars(args).items():
        if isinstance(value, int) and key != "seed" and value <= 0:
            p.error(f"{key} must be positive")
    if not 0 <= args.seed < 2**32:
        p.error("--seed must be a nonnegative 32-bit integer")
    return args


def config(args):
    lr = .005 if args.env.startswith("acrobot") else (.0005 if args.env == "cartpole" else .001)
    cfg = AWaVOConfig(actor_lr=lr, critic_lr=lr)
    for name in vars(cfg):
        if getattr(args, name, None) is not None:
            setattr(cfg, name, getattr(args, name))
    if not (0 < cfg.gamma <= 1 and 0 < cfg.gae_lambda <= 1 and cfg.max_kl > 0):
        raise ValueError("Expected 0 < gamma, gae_lambda <= 1 and max_kl > 0")
    if min(cfg.beta_r, cfg.beta_g, cfg.wvi_coef, cfg.tau_c, cfg.entropy) < 0:
        raise ValueError("Temperatures, tolerance and loss coefficients must be nonnegative")
    if min(cfg.actor_lr, cfg.critic_lr) <= 0:
        raise ValueError("Learning rates must be positive")
    return cfg


def rank(result, limits):
    # Rank by feasibility of mean raw episode costs, then by return.
    excess = max(result[f"cost{i+1}"] / float(b) - 1 for i, b in enumerate(limits))
    return (-max(0., excess), result["return"], -excess)


def run(args):
    set_seed(args.seed)
    torch.set_num_threads(1)
    cfg = config(args)
    folder = args.logdir / args.env / f"seed{args.seed}"
    folder.mkdir(parents=True, exist_ok=True)
    train = Pool(args.env, args.rollouts, args.guard_task)
    valid = Pool(args.env, 8, args.guard_task)
    agent = train.trainer(cfg, args.device)
    meta = dict(env=args.env, seed=args.seed, guard_task=args.guard_task, cfg=asdict(cfg),
                limits=train.limits.tolist(), rollouts=args.rollouts)
    settings = dict(meta, args=vars(args), torch=torch.__version__)
    (folder / "config.json").write_text(json.dumps(settings, indent=2, default=str))
    episode = steps = 0
    next_eval = args.eval_every
    best_rank = None

    def save(filename):
        torch.save(dict(meta, episode=episode, steps=steps, actor=agent.actor.state_dict(),
                        critic=agent.critic.state_dict()), folder / filename)

    def test():
        return evaluate(agent, valid, args.test_episodes, 20_000_000)

    try:
        initial = test()
        with (folder / "train.csv").open("w", newline="") as f, (folder / "validation.csv").open("w", newline="") as g:
            writer = val_writer = None
            finished = False
            while not finished:
                count = min(args.rollouts, args.episodes-episode) if args.episodes else args.rollouts
                paths = train.collect(agent, count, args.seed * 100_000 + episode)
                episode += count
                steps += sum(len(ep[0]) for ep in paths)
                update = agent.update(paths)
                row = dict(episode=episode, steps=steps, **update, **metrics(paths, cfg.gamma, train.limits))
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                finished = (episode >= args.episodes if args.episodes else steps >= args.total_steps)
                if episode >= next_eval or finished:
                    next_eval = (episode // args.eval_every + 1) * args.eval_every
                    result = evaluate(agent, valid, args.eval_episodes, 10_000_000)
                    val = dict(episode=episode, steps=steps, **result)
                    if val_writer is None:
                        val_writer = csv.DictWriter(g, fieldnames=val)
                        val_writer.writeheader()
                    val_writer.writerow(val)
                    g.flush()
                    if best_rank is None or rank(result, train.limits) > best_rank:
                        best_rank = rank(result, train.limits)
                        save("selected.pt")
                    print(json.dumps(val), flush=True)
        save("final.pt")
        final = test()
        selected = torch.load(folder / "selected.pt", weights_only=True, map_location=args.device)
        agent.actor.load_state_dict(selected["actor"])
        agent.critic.load_state_dict(selected["critic"])
        summary = dict(env=args.env, seed=args.seed, steps=steps, episodes=episode,
                       selected_episode=selected["episode"], test_episodes=args.test_episodes,
                       initial=initial, final=final, selected=test())
        (folder / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False))
        print(json.dumps(summary))
        return summary
    finally:
        train.close()
        valid.close()


def main():
    run(parse_args())


if __name__ == "__main__":
    main()
