from resumable_agentic_rl.models import ToolEvent, TrajectoryState, TrajectoryStatus
from resumable_agentic_rl.trajectory_store import TrajectoryStore


def test_store_round_trip_and_fork(tmp_path) -> None:
    store = TrajectoryStore(tmp_path)
    state = TrajectoryState("a", "prompt", 3, "sandbox-a")
    state.status = TrajectoryStatus.PAUSED
    state.tool_events.append(ToolEvent("search", {"query": "kda"}, ["result"]))
    state.sandbox_state = {"file": "checkpoint.bin", "offset": 7}
    store.save(state)
    loaded = store.load("a")
    assert loaded.status == TrajectoryStatus.PAUSED
    assert loaded.tool_events[0].tool == "search"
    clone = store.fork("a", "b")
    clone.sandbox_state["offset"] = 99
    store.save(clone)
    assert store.load("a").sandbox_state["offset"] == 7
