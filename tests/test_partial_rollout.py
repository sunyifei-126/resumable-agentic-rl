from resumable_agentic_rl.models import TrajectoryState, TrajectoryStatus
from resumable_agentic_rl.partial_rollout import PartialRolloutScheduler
from resumable_agentic_rl.trajectory_store import TrajectoryStore


def test_partial_rollout_pauses_resumes_and_completes(tmp_path) -> None:
    lengths = [1, 2, 7, 9]
    trajectories = [
        TrajectoryState(str(index), "task", length, f"sandbox-{index}")
        for index, length in enumerate(lengths)
    ]
    store = TrajectoryStore(tmp_path)
    scheduler = PartialRolloutScheduler(trajectories, 0.5, store)
    first = scheduler.run_iteration()
    assert first.scheduler_steps == 2
    assert first.completed == 2
    assert first.paused == 2
    assert len(store.list(TrajectoryStatus.PAUSED)) == 2
    all_metrics = [first, *scheduler.run_to_completion()]
    assert len(all_metrics) > 1
    assert all(item.status == TrajectoryStatus.COMPLETED for item in store.list())
    assert max(item.staleness for item in trajectories) >= 1
