import math

from resumable_agentic_rl.budget_reward import EffortLevel, budgeted_reward
from resumable_agentic_rl.mopd_reward import mopd_sequence_reward, mopd_token_reward


def test_budget_penalty_depends_on_effort_tier() -> None:
    assert budgeted_reward(1.0, 100, 100, EffortLevel.LOW) == -1.0
    assert budgeted_reward(1.0, 100, 100, EffortLevel.HIGH) == 1.0


def test_mopd_reward_is_log_ratio_and_clipped() -> None:
    assert math.isclose(mopd_token_reward(0.8, 0.4, 2.0), math.log(2.0))
    assert mopd_token_reward(0.99, 0.01, 0.5) == 0.5
    assert len(mopd_sequence_reward([0.8, 0.2], [0.4, 0.4], 1.0)) == 2
