"""Prepare just the pinned MIT-licensed GUARD Python and MuJoCo runtime."""
import argparse
from pathlib import Path
import subprocess
import tempfile

COMMIT = "5f62eb77fee4e90eea0bd89fba2c2a57fa225774"
URL = "https://github.com/intelligent-control-lab/guard.git"
DEST = Path(__file__).resolve().parents[1] / "guard-runtime"
ENV = "safe_rl_envs/"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", type=Path, help="Existing clone containing the pinned commit")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        repo = args.checkout or Path(tmp)
        git = ["git", "-C", str(repo)]
        if args.checkout is None:
            subprocess.run(git + ["init", "-q"], check=True)
            subprocess.run(git + ["fetch", "--depth=1", URL, COMMIT], check=True)
        files = ["LICENSE", "safe_rl_lib/utils/safe_rl_env_config.py",
                 *[ENV + "safe_rl_envs/" + name for name in
                   ("__init__.py", "envs/__init__.py", "envs/engine.py", "envs/engine_utils.py",
                    "envs/world.py", "xmls/image.png", "xmls/walker.xml", "xmls/drone.xml")]]
        for name in files:
            path = DEST / name
            path.parent.mkdir(exist_ok=True, parents=True)
            path.write_bytes(subprocess.check_output(git + ["show", f"{COMMIT}:{name}"]))
        (DEST / "SOURCE").write_text(f"{URL}\n{COMMIT}\n")
    print(f"Prepared {DEST}")


if __name__ == "__main__":
    main()
