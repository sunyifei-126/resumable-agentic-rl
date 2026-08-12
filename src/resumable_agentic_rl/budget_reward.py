"""Reasoning-effort budget tiers and over-budget reward replacement."""

from __future__ import annotations

from enum import Enum


class EffortLevel(str, Enum):
    LOW = "low"
    HIGH = "high"
    MAX = "max"


DEFAULT_MULTIPLIERS = {
    EffortLevel.LOW: 0.75,
    EffortLevel.HIGH: 1.25,
    EffortLevel.MAX: 2.0,
}


def budgeted_reward(
    task_reward: float,
    used_tokens: int,
    initial_budget: int,
    effort: EffortLevel,
    *,
    multipliers: dict[EffortLevel, float] | None = None,
) -> float:
    """Return -1 when T(y) exceeds tau*b0(x), otherwise the task reward."""

    if used_tokens < 0 or initial_budget <= 0:
        raise ValueError("used_tokens must be non-negative and initial_budget positive")
    schedule = DEFAULT_MULTIPLIERS if multipliers is None else multipliers
    threshold = schedule[effort] * initial_budget
    return -1.0 if used_tokens > threshold else float(task_reward)
