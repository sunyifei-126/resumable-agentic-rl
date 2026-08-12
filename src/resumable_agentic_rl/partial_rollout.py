"""Partial rollout scheduler with pause, resume, and policy staleness."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .models import TrajectoryState, TrajectoryStatus
from .trajectory_store import TrajectoryStore


@dataclass(frozen=True)
class IterationMetrics:
    policy_version: int
    scheduler_steps: int
    completed: int
    paused: int
    max_staleness: int


class PartialRolloutScheduler:
    def __init__(
        self,
        trajectories: list[TrajectoryState],
        completion_fraction: float,
        store: TrajectoryStore,
        *,
        tokens_per_step: int = 32,
    ) -> None:
        if not trajectories:
            raise ValueError("at least one trajectory is required")
        if not 0.0 < completion_fraction <= 1.0:
            raise ValueError("completion_fraction must be in (0, 1]")
        self.trajectories = trajectories
        self.completion_fraction = completion_fraction
        self.store = store
        self.tokens_per_step = tokens_per_step
        self.policy_version = 0
        for trajectory in trajectories:
            store.save(trajectory)

    def run_iteration(self) -> IterationMetrics:
        active = [
            trajectory
            for trajectory in self.trajectories
            if trajectory.status != TrajectoryStatus.COMPLETED
        ]
        if not active:
            return IterationMetrics(self.policy_version, 0, 0, 0, 0)
        for trajectory in active:
            trajectory.status = TrajectoryStatus.RUNNING
            trajectory.last_policy_version = self.policy_version
        completion_target = max(1, math.ceil(len(active) * self.completion_fraction))
        completed_this_iteration = 0
        scheduler_steps = 0
        while completed_this_iteration < completion_target:
            scheduler_steps += 1
            for trajectory in active:
                if trajectory.status != TrajectoryStatus.RUNNING:
                    continue
                trajectory.remaining_steps -= 1
                trajectory.output_tokens += self.tokens_per_step
                trajectory.context.append(
                    f"policy={self.policy_version};step={scheduler_steps}"
                )
                if trajectory.remaining_steps <= 0:
                    trajectory.remaining_steps = 0
                    trajectory.status = TrajectoryStatus.COMPLETED
                    trajectory.reward = 1.0
                    completed_this_iteration += 1
                self.store.save(trajectory)
        paused = 0
        for trajectory in active:
            if trajectory.status == TrajectoryStatus.RUNNING:
                trajectory.status = TrajectoryStatus.PAUSED
                paused += 1
                self.store.save(trajectory)
        self.policy_version += 1
        max_staleness = max(trajectory.staleness for trajectory in active)
        return IterationMetrics(
            self.policy_version - 1,
            scheduler_steps,
            completed_this_iteration,
            paused,
            max_staleness,
        )

    def run_to_completion(self) -> list[IterationMetrics]:
        metrics: list[IterationMetrics] = []
        while any(
            trajectory.status != TrajectoryStatus.COMPLETED
            for trajectory in self.trajectories
        ):
            metrics.append(self.run_iteration())
        return metrics
