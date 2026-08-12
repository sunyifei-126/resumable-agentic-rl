"""Atomic local persistence for trajectories and resumable sandbox state."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from .models import TrajectoryState, TrajectoryStatus


class TrajectoryStore:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, trajectory_id: str) -> Path:
        return self.root / f"{trajectory_id}.json"

    def save(self, trajectory: TrajectoryState) -> Path:
        target = self._path(trajectory.trajectory_id)
        temporary = target.with_suffix(f".{uuid.uuid4().hex}.tmp")
        temporary.write_text(
            json.dumps(trajectory.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        os.replace(temporary, target)
        return target

    def load(self, trajectory_id: str) -> TrajectoryState:
        payload = json.loads(self._path(trajectory_id).read_text(encoding="utf-8"))
        return TrajectoryState.from_dict(payload)

    def list(self, status: TrajectoryStatus | None = None) -> list[TrajectoryState]:
        trajectories = [
            TrajectoryState.from_dict(json.loads(path.read_text(encoding="utf-8")))
            for path in sorted(self.root.glob("*.json"))
        ]
        return [item for item in trajectories if status is None or item.status == status]

    def fork(self, trajectory_id: str, new_id: str) -> TrajectoryState:
        original = self.load(trajectory_id)
        if self._path(new_id).exists():
            raise FileExistsError(new_id)
        clone = TrajectoryState.from_dict(original.to_dict())
        clone.trajectory_id = new_id
        clone.sandbox_id = f"{original.sandbox_id}-fork-{new_id}"
        self.save(clone)
        return clone
