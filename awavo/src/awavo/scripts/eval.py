"""Evaluate a saved policy on independent environment and sampling seeds."""
import argparse
import json
import torch

from awavo.algo.trainer import AWaVOConfig
from awavo.rollout import Pool, metrics
from awavo.utils.seed import set_seed


def evaluate(agent, pool, episodes, seed, deterministic=False):
    if episodes < 1:
        raise ValueError("episodes must be positive")
    devices = [agent.device] if agent.device.type == "cuda" else []
    paths = []
    # Keep the policy sampling stream of training independent of validation.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(seed)
        while len(paths) < episodes:
            paths.extend(pool.collect(agent, min(episodes-len(paths), len(pool.envs)),
                                      seed+len(paths), deterministic))
    return metrics(paths, agent.cfg.gamma, pool.limits)


def load_policy(path, device, env=None, workers=8):
    data = torch.load(path, map_location=device, weights_only=True)
    if env is not None and env != data["env"]:
        raise ValueError("Checkpoint environment mismatch")
    pool = Pool(data["env"], workers, data["guard_task"])
    cfg = AWaVOConfig(**data["cfg"])
    agent = pool.trainer(cfg, device)
    agent.actor.load_state_dict(data["actor"])
    agent.critic.load_state_dict(data["critic"])
    return agent, pool, data["episode"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--env")
    p.add_argument("--seed", type=int, default=20_000_000)
    p.add_argument("--episodes", type=int, default=32)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--deterministic", action="store_true")
    args = p.parse_args()
    if args.episodes < 1:
        p.error("--episodes must be positive")
    set_seed(args.seed)
    torch.set_num_threads(1)
    agent, pool, episode = load_policy(args.ckpt, args.device, args.env, min(8, args.episodes))
    try:
        print(json.dumps({"episode": episode, **evaluate(agent, pool, args.episodes,
                                                        args.seed, args.deterministic)}, indent=2))
    finally:
        pool.close()


if __name__ == "__main__":
    main()
