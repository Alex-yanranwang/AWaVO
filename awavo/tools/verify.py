"""Re-run saved checkpoints on the original held-out seeds without training."""
import argparse
import json
from pathlib import Path

import torch
import numpy as np
from awavo.scripts.eval import load_policy, evaluate


def verify(folder):
    result = json.loads((folder / "results.json").read_text())
    for phase in ("selected", "final"):
        agent, pool, episode = load_policy(folder / (phase + ".pt"), "cpu")
        try:
            expected = result[phase]
            actual = evaluate(agent, pool, result["test_episodes"], 20_000_000)
            assert episode == result["selected_episode" if phase == "selected" else "episodes"]
            for key in expected:
                np.testing.assert_allclose(actual[key], expected[key], rtol=1e-6, atol=1e-7,
                                           err_msg=f"{folder} {phase} {key}")
        finally:
            pool.close()
    print(f"Verified {folder}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for run in args.folder:
        verify(run)
