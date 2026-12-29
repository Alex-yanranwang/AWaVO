#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n "${AWAVO_PYTHON:-}" ]]; then
    py="$AWAVO_PYTHON"
elif [[ -x .venv/bin/python ]]; then
    py=.venv/bin/python
elif [[ -x ../../.venv-awavo/bin/python ]]; then
    py=../../.venv-awavo/bin/python
else
    py=python3
fi
export PYTHONPATH="$PWD/src:$PWD/guard-runtime/safe_rl_envs:$PWD/guard-runtime${PYTHONPATH:+:$PYTHONPATH}"
command_name="${1:-demo}"
if [[ $# -gt 0 ]]; then shift; fi
case "$command_name" in
    demo)
        "$py" -m awavo.scripts.train --env cartpole --episodes 16 --eval-every 8 --test-episodes 4 --eval-episodes 4 --logdir runs/demo
        "$py" -m awavo.scripts.eval --ckpt runs/demo/cartpole/seed0/selected.pt --episodes 4
        ;;
    train|eval|study) "$py" -m "awavo.scripts.$command_name" "$@" ;;
    test) "$py" -m pytest -q "$@" ;;
    verify) "$py" tools/verify.py "$@" ;;
    summarize) "$py" tools/summarize.py "$@" ;;
    *) echo "Usage: bash run.sh {demo|train|eval|study|test|verify|summarize} [arguments]" >&2; exit 2 ;;
esac
