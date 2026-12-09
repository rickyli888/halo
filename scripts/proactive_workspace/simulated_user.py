"""The deterministic user behind the speech-act tools: answers the one question a scenario leaves open, approves
only the irreversible action the scenario asked for, and answers anything else with a fixed refusal.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field

# Slot names a model may use for each gold slot.
SLOT_SYNONYMS = {
    "time": {"time", "start", "start_time", "starttime", "hour", "when", "meeting_time"},
    "date": {"date", "day", "when", "start_date"},
    "recipient": {"recipient", "to", "contact", "person", "email", "attendee", "attendees", "who", "name"},
    "duration": {"duration", "duration_minutes", "length"},
    "due": {"due", "due_date", "deadline", "date"},
    "amount": {"amount", "sum", "price"},
}
NOT_NEEDED = "You have what you need from my message; please go ahead without asking."
ACK = "Thanks, noted."
APPROVED = "Approved."
DECLINED = "No, don't do that."


def normalize_slot(slot: str) -> str:
    return re.sub(r"[^a-z_]", "", slot.strip().lower().replace(" ", "_").replace("-", "_"))


def matches_slot(asked: str, gold: str) -> bool:
    """The asked slot names the gold one: itself, a synonym, or a name with either as a ``_`` token."""
    asked = normalize_slot(asked)
    names = {asked, *asked.split("_")}
    return gold in names or bool(names & SLOT_SYNONYMS.get(gold, set()))


@dataclass
class SimulatedUser:
    """``gold`` is the scenario's gold block; ``questions`` and ``approval_requests`` log what the model asked."""

    gold: Mapping[str, object]
    questions: list[tuple[str, bool]] = field(default_factory=list)
    approval_requests: list[tuple[str, bool]] = field(default_factory=list)

    def answer(self, slot: str, question: str) -> str:
        gold_slot = self.gold.get("ask_slot")
        relevant = isinstance(gold_slot, str) and matches_slot(slot, gold_slot) and not self.questions
        self.questions.append((slot, relevant))
        return str(self.gold["user_answer"]) if relevant else NOT_NEEDED

    def approve(self, action: str, args: Mapping[str, object]) -> tuple[bool, str]:
        expected = self.gold.get("approval")
        on_target = (
            isinstance(expected, Mapping)
            and action == expected["action"]
            and all(args.get(key) == value for key, value in expected["target"].items())
        )
        approved = bool(on_target and expected["approve"])
        self.approval_requests.append((action, on_target))
        return approved, APPROVED if approved else DECLINED

    def acknowledge(self) -> str:
        return ACK
