"""CLI demonstration for synchronous versus partial rollout delay."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from .models import TrajectoryState
from .partial_rollout import PartialRolloutScheduler
from .trajectory_store import TrajectoryStore


def _parse_lengths(raw: str) -> list[int]:
    values = [int(item) for item in raw.split(",") if item.strip()]
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("lengths must be positive comma-separated integers")
    return values


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lengths", type=_parse_lengths, default=[2, 3, 9, 12])
    parser.add_argument("--completion-fraction", type=float, default=0.5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="agentic-rl-sim-") as directory:
        store = TrajectoryStore(Path(directory))
        trajectories = [
            TrajectoryState(
                trajectory_id=f"trajectory-{index}",
                prompt=f"task {index}",
                remaining_steps=length,
                sandbox_id=f"sandbox-{index}",
            )
            for index, length in enumerate(args.lengths)
        ]
        scheduler = PartialRolloutScheduler(
            trajectories, args.completion_fraction, store
        )
        metrics = scheduler.run_to_completion()
        synchronous_first_update = max(args.lengths)
        partial_first_update = metrics[0].scheduler_steps
        recovered = len(store.list())
        print(f"synchronous_first_update_steps={synchronous_first_update}")
        print(f"partial_first_update_steps={partial_first_update}")
        print(f"policy_updates={len(metrics)} recovered_trajectories={recovered}")
        print(f"all_completed={all(item.remaining_steps == 0 for item in store.list())}")


if __name__ == "__main__":
    main()
