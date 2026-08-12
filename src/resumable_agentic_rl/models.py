"""Serializable trajectory state shared by the simulator components."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TrajectoryStatus(str, Enum):
    RUNNING = "running"
    PAUSED = "paused"
    COMPLETED = "completed"


@dataclass
class ToolEvent:
    tool: str
    arguments: dict[str, Any]
    result: Any


@dataclass
class TrajectoryState:
    trajectory_id: str
    prompt: str
    remaining_steps: int
    sandbox_id: str
    status: TrajectoryStatus = TrajectoryStatus.RUNNING
    created_policy_version: int = 0
    last_policy_version: int = 0
    output_tokens: int = 0
    reward: float | None = None
    context: list[str] = field(default_factory=list)
    tool_events: list[ToolEvent] = field(default_factory=list)
    sandbox_state: dict[str, Any] = field(default_factory=dict)

    @property
    def staleness(self) -> int:
        return max(0, self.last_policy_version - self.created_policy_version)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TrajectoryState":
        data = dict(payload)
        data["status"] = TrajectoryStatus(data["status"])
        data["tool_events"] = [ToolEvent(**event) for event in data.get("tool_events", [])]
        return cls(**data)
