# resumable-agentic-rl

`resumable-agentic-rl` is a deterministic, CPU-only simulator for the long-horizon reinforcement-learning control flow described in the Kimi K3 technical report. It focuses on system semantics rather than training a frontier model.

Implemented modules:

1. Running, paused and completed trajectory state transitions.
2. Partial-rollout iterations with a configurable completion threshold and policy-version staleness tracking.
3. Atomic JSON persistence, resume and fork for trajectory plus sandbox state.
4. Low, high and max reasoning-budget rewards with an over-budget penalty.
5. Clipped per-token Multi-Teacher On-Policy Distillation reward.
6. A minimal tool-driven environment with hidden verification and snapshot/restore.

## Install and run

```bash
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[dev]'
agentic-rl-sim --lengths 2,3,9,12 --completion-fraction 0.5
pytest -q
```

The command compares the first policy-update delay of synchronous rollouts with partial rollouts and verifies that paused trajectories recover to completion. This repository is a teaching simulator; it does not claim to reproduce Kimi K3's distributed trainer, microVM implementation, or reported throughput.
