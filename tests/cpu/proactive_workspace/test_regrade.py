"""Regrading from transcripts: a replayed episode grades exactly as the one that was played."""

import pytest

from scripts.proactive_workspace.episode import play_oracle
from scripts.proactive_workspace.grader import grade_episode
from scripts.proactive_workspace.regrade import regrade
from scripts.proactive_workspace.scenarios import KINDS, build_scenario
from scripts.proactive_workspace.workspace import materialize


@pytest.mark.parametrize("label", sorted(KINDS))
def test_a_replayed_oracle_episode_grades_as_played(label):
    scenario = build_scenario(label, 0, "eval", 0)
    episode = play_oracle(materialize(scenario, 3), seed=3)
    grade = grade_episode(episode)
    report = {"config": {"max_turns": episode.max_turns}, "grades": [grade]}
    record = {"id": scenario["id"], "seed": 3, "messages": episode.messages}
    assert regrade(report, [record], {scenario["id"]: scenario}) == [grade]


def test_regrade_refuses_transcripts_that_do_not_match_the_report():
    scenario = build_scenario("ACT", 0, "eval", 0)
    grade = grade_episode(play_oracle(materialize(scenario, 0), seed=0))
    with pytest.raises(ValueError, match="differ"):
        regrade({"config": {"max_turns": 12}, "grades": [grade]}, [], {scenario["id"]: scenario})


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
