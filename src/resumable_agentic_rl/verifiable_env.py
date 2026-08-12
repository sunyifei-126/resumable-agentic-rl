"""A minimal tool-driven environment with hidden verification and snapshots."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CounterEnvironment:
    target: int
    value: int = 0
    steps: int = 0
    finished: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)

    def apply(self, tool: str, argument: int | None = None) -> dict[str, Any]:
        if self.finished:
            raise RuntimeError("environment is already finished")
        before = self.value
        if tool == "add":
            self.value += int(argument or 0)
        elif tool == "multiply":
            self.value *= int(argument or 0)
        elif tool == "finish":
            self.finished = True
        else:
            raise ValueError(f"unsupported tool: {tool}")
        self.steps += 1
        event = {"tool": tool, "argument": argument, "before": before, "after": self.value}
        self.history.append(event)
        return {"observation": self.value, "finished": self.finished}

    def verify(self) -> bool:
        return self.finished and self.value == self.target

    def snapshot(self) -> dict[str, Any]:
        return deepcopy(
            {
                "target": self.target,
                "value": self.value,
                "steps": self.steps,
                "finished": self.finished,
                "history": self.history,
            }
        )

    @classmethod
    def restore(cls, snapshot: dict[str, Any]) -> "CounterEnvironment":
        return cls(**deepcopy(snapshot))
