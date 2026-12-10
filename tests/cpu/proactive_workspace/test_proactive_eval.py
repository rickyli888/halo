"""The eval loop without a model: segment continuation, label-spread sampling, item loading and the report."""

import pytest

from scripts.proactive_workspace.episode import AssistantTurn, Episode
from scripts.proactive_workspace.proactive_eval import (
    HFBackend,
    OpenAIBackend,
    SamplingConfig,
    build_report,
    load_items,
    play,
    take_spread,
)
from scripts.proactive_workspace.scenarios import LABELS
from scripts.proactive_workspace.workspace import materialize

CALL, RETURN = 200012, 200002
SAMPLING = SamplingConfig(reasoning_effort="medium", temperature=1.0, top_p=1.0, max_new_tokens=10)


class Tokenizer:
    def decode(self, tokens, skip_special_tokens=False):
        return "<|channel|>final<|message|>" + " ".join(map(str, tokens))


def backend() -> HFBackend:
    hf = object.__new__(HFBackend)
    hf.tokenizer, hf.stop_ids, hf.partial = Tokenizer(), [RETURN, CALL], {}
    return hf


def test_a_turn_is_held_until_its_stop_token_and_counts_every_segment():
    hf, episode = backend(), object()
    assert hf._extend(episode, [1, 2, 3], SAMPLING) is None
    turn = hf._extend(episode, [4, RETURN], SAMPLING)
    assert turn.completion_tokens == 5
    assert turn.final == f"1 2 3 4 {RETURN}"
    assert hf.partial == {}


def test_a_turn_is_cut_at_max_new_tokens():
    hf, episode = backend(), object()
    assert hf._extend(episode, list(range(8)), SAMPLING) is None
    assert hf._extend(episode, list(range(8)), SAMPLING).completion_tokens == 10


def test_play_skips_unfinished_segments_and_ends_every_episode():
    items = load_items("generate:eval:14:0")
    episodes = [Episode(materialize(item, 0), seed=0) for item in items]
    calls = []

    def step(active, sampling, seed):
        calls.append(len(active))
        if len(calls) == 1:
            return [(None, 5) for _ in active]
        return [
            (AssistantTurn(analysis="", tool_name="stay_silent", tool_args={}, final=None, completion_tokens=3), 5)
        ] * len(active)

    play(episodes, step, SAMPLING, seed=0)
    assert calls == [14, 14]
    assert all(e.done and e.turns == 1 for e in episodes)
    report = build_report([], [0], config={}, seconds=1.0)
    assert report["throughput"]["episodes"] == 0


def test_take_spread_covers_every_label():
    items = load_items("generate:eval:150:0")
    spread = take_spread(items, len(LABELS))
    assert {item["label"] for item in spread} == set(LABELS)


def test_openai_backend_sends_earlier_analysis_where_the_server_reads_it():
    episode = Episode(materialize(load_items("generate:eval:7:0")[0], 0), seed=0)
    episode.apply(
        AssistantTurn(analysis="Check the day.", tool_name="list_todos", tool_args={}, final=None, completion_tokens=1)
    )
    native = OpenAIBackend("http://x/v1", "m", concurrency=1, reasoning_field="reasoning")._messages(episode)
    halo = OpenAIBackend("http://x/v1", "m", concurrency=1)._messages(episode)
    call = next(m for m in native if m.get("tool_calls"))
    assert (call["content"], call["reasoning"]) == (None, "Check the day.")
    assert next(m for m in halo if m.get("tool_calls"))["content"] == "Check the day."


def test_one_scenario_under_two_seeds_is_sampled_with_two_seeds(monkeypatch):
    openai, sent = OpenAIBackend("http://x/v1", "m", concurrency=1), []
    monkeypatch.setattr(openai, "_request", lambda episode, sampling, seed: sent.append(seed))
    item = load_items("generate:eval:7:0")[0]
    openai.step([Episode(materialize(item, seed), seed=seed) for seed in (0, 1)], SAMPLING, 0)
    assert len(set(sent)) == 2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
