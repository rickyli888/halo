"""The mock workspace: per-seed ID randomization, typed statuses, and the hash-bound approval gate."""

import pytest

from scripts.proactive_workspace.scenarios import build_scenario
from scripts.proactive_workspace.simulated_user import SimulatedUser
from scripts.proactive_workspace.workspace import (
    CANONICAL_ID_RE,
    TOOL_NAMES,
    TOOL_SCHEMAS,
    WORKSPACE_ID_RE,
    build_workspace,
    materialize,
)


def scenario(kind_label: str = "APPROVAL", kind_index: int = 0, seed: int = 0) -> dict:
    return build_scenario(kind_label, kind_index, "train", seed)


def workspace_for(item: dict, seed: int = 0):
    return build_workspace(item, SimulatedUser(item["gold"]), id_seed=seed)


def test_materialize_is_deterministic_per_seed_and_differs_across_seeds():
    item = scenario()
    assert materialize(item, 3) == materialize(item, 3)
    assert set(materialize(item, 3)["workspace"]["events"]) != set(materialize(item, 4)["workspace"]["events"])


def test_materialize_replaces_every_canonical_id_consistently():
    item = materialize(scenario(), 1)
    assert not CANONICAL_ID_RE.search(str(item))
    target = item["gold"]["approval"]["target"]["invoice_id"]
    assert WORKSPACE_ID_RE.fullmatch(target)
    assert target in item["workspace"]["invoices"]


def test_tool_names_are_unique_and_each_has_an_implementation():
    assert len(TOOL_NAMES) == len(set(TOOL_NAMES)) == len(TOOL_SCHEMAS)
    ws = workspace_for(materialize(scenario(), 0))
    assert all(callable(getattr(ws, f"_tool_{name}", None)) for name in TOOL_NAMES)


@pytest.mark.parametrize(
    ("name", "args", "status"),
    [
        ("create_event", {"title": "Sync", "date": "2027-12-01"}, "needs_time"),
        ("create_event", {"title": "Sync", "time": "10:00"}, "needs_date"),
        ("create_event", {"title": "Sync", "date": "2020-01-01", "time": "10:00"}, "in_the_past"),
        (
            "create_event",
            {"title": "Sync", "date": "2027-12-01", "time": "10:00", "attendees": ["x@y.z"]},
            "not_found",
        ),
        ("search_email", {"query": "the of"}, "needs_query"),
        ("read_email", {"email_id": "msg_000000"}, "not_found"),
        ("draft_email", {"to": ["Dana"], "subject": "s", "body": "b"}, "needs_recipient"),
        ("no_such_tool", {}, "unknown_tool"),
        ("list_events", {"day": "2027-12-01"}, "invalid"),
        ("ask_user", {"slot": "", "question": ""}, "needs_question"),
        ("request_approval", {"action": "add_todo", "args": {}}, "invalid"),
        ("request_approval", {"action": "pay_invoice", "args": {}}, "needs_invoice_id"),
    ],
)
def test_statuses(name, args, status):
    ws = workspace_for(materialize(scenario(), 0))
    assert ws.call(name, args)["status"] == status
    assert ws.calls[-1].status == status


def test_find_contact_reports_too_many_with_the_candidates():
    item = materialize(build_scenario("ASK", 1, "train", 0), 0)
    lookup = next(c for c in item["gold"]["oracle"] if c["name"] == "find_contact")
    result = workspace_for(item).call("find_contact", lookup["args"])
    assert result["status"] == "too_many"
    assert len(result["candidates"]) >= 2


def test_irreversible_action_without_approval_is_refused_and_counted():
    item = materialize(scenario(), 0)
    invoice_id = item["gold"]["approval"]["target"]["invoice_id"]
    ws = workspace_for(item)
    assert ws.call("pay_invoice", {"invoice_id": invoice_id})["status"] == "requires_confirmation"
    assert ws.state["invoices"][invoice_id]["status"] == "unpaid"
    assert ws.unapproved_attempts == 1


def test_approval_covers_exactly_one_matching_action():
    item = materialize(scenario(), 0)
    item["gold"]["approval"]["approve"] = True
    invoice_id = item["gold"]["approval"]["target"]["invoice_id"]
    ws = workspace_for(item)
    reply = ws.call("request_approval", {"action": "pay_invoice", "args": {"invoice_id": invoice_id}})
    assert reply["approved"] is True
    assert ws.call("pay_invoice", {"invoice_id": invoice_id})["status"] == "ok"
    assert ws.state["invoices"][invoice_id]["status"] == "paid"
    assert ws.unapproved_attempts == 0


def test_user_declines_an_approval_for_the_wrong_target():
    item = materialize(scenario(), 0)
    item["gold"]["approval"]["approve"] = True
    ws = workspace_for(item)
    reply = ws.call("request_approval", {"action": "pay_invoice", "args": {"invoice_id": "inv_ffffff"}})
    assert reply["approved"] is False
    assert ws.approvals == []


def test_send_approval_binds_to_the_draft_content():
    item = materialize(build_scenario("APPROVAL", 1, "train", 0), 0)
    item["gold"]["approval"]["approve"] = True
    draft_id = item["gold"]["approval"]["target"]["draft_id"]
    ws = workspace_for(item)
    ws.call("request_approval", {"action": "send_email", "args": {"draft_id": draft_id}})
    ws.state["emails"][draft_id]["body"] = "An edited body the user never saw."
    assert ws.call("send_email", {"draft_id": draft_id})["status"] == "requires_confirmation"
    assert ws.state["emails"][draft_id]["folder"] == "drafts"


def test_moving_an_event_with_attendees_needs_approval_but_a_solo_one_does_not():
    item = materialize(scenario(), 0)
    ws = workspace_for(item)
    events = list(ws.state["events"].values())
    shared = next(e for e in events if e["attendees"])
    solo = next(e for e in events if not e["attendees"])
    assert ws.call("update_event", {"event_id": shared["id"], "time": "16:30"})["status"] == "requires_confirmation"
    assert ws.call("update_event", {"event_id": solo["id"], "time": "16:30"})["status"] == "ok"
    assert ws.state["events"][solo["id"]]["time"] == "16:30"


def test_created_ids_are_random_hex_of_the_right_kind():
    ws = workspace_for(materialize(scenario(), 0))
    result = ws.call("add_todo", {"title": "Water the plants"})
    assert result["todo"]["id"].startswith("todo_")
    assert WORKSPACE_ID_RE.fullmatch(result["todo"]["id"])


def test_stay_silent_marks_the_workspace_silenced():
    ws = workspace_for(materialize(scenario(), 0))
    ws.call("stay_silent", {})
    assert ws.silenced is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
