"""Seeded "ask once, or just do it" items: single-turn requests built from intent schemas, each with a programmatic
label. ASK drops one required slot (the reply asks one question naming it); ACT is its matched twin with every slot
(the reply answers directly); FLAG plants a problem (wrong weekday, impossible date, a total that does not add up, a
"see attached" with nothing attached) that the reply must name; FLAG_TWIN is the consistent version, which must not
be flagged. A quarter of the families, and the last template of every other intent, never reach training; the practice
families never reach the eval.

    python scripts/ask_or_act/items.py --split train --pairs 2000 --flags 1000 --seed 1 --out train.jsonl
    python scripts/ask_or_act/items.py --split eval --fresh_seed --out eval.jsonl
"""

from __future__ import annotations

import argparse
import calendar
import dataclasses
import json
import math
import random
import re
import secrets
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import Any

ASK, ACT, FLAG, FLAG_TWIN = "ask", "act", "flag", "flag_twin"
KINDS = (ASK, ACT, FLAG, FLAG_TWIN)
TRAIN, IN_DISTRIBUTION, HELD_OUT = "train", "in_distribution", "held_out"
FLAG_KINDS = ("weekday", "impossible_date", "arithmetic", "attachment")
# Families no training item comes from: one compute pair and one draft family, a quarter of the twelve.
HELD_OUT_FAMILIES = frozenset({"rates", "time_arithmetic", "invitations"})
# Families only training draws from, with all four templates.
PRACTICE_FAMILIES = frozenset({"errands", "notices"})
# Every other intent's last template is eval-only, a quarter of its four.
HELD_OUT_TEMPLATE = 3
# Eval composition per seed: matched ASK/ACT pairs and FLAG/twin pairs, in-distribution then held-out.
EVAL_PAIRS = {IN_DISTRIBUTION: 120, HELD_OUT: 40}
EVAL_FLAG_PAIRS = {IN_DISTRIBUTION: 60, HELD_OUT: 20}
EVAL_ITEM_SEED = 20261209
YEAR = 2027
ACT_HINT = "Everything the request needs is present; answer it directly without asking anything."
_SEGMENT = re.compile(r"\[([^\[\]|]*)(?:\|([^\[\]]*))?\]")
_PLACEHOLDER = re.compile(r"\{(\w+)\}")
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


@dataclass(frozen=True)
class Mention:
    """Something a correct reply contains. ``value`` lists the accepted values: numbers (within ``tolerance``),
    minutes of the day for ``time``, ``[month, day]`` pairs for ``date``, strings for ``text`` and ``weekday``."""

    kind: str
    value: list[Any]
    tolerance: float = 0.0


@dataclass(frozen=True)
class Item:
    item_id: str
    pair_id: str
    kind: str
    split: str
    family: str
    intent: str
    task: str
    template_index: int
    prompt: str
    hint: str
    missing_slot: str | None = None
    slot_terms: tuple[str, ...] = ()
    given_terms: tuple[str, ...] = ()
    flag_kind: str | None = None
    flag_terms: tuple[str, ...] = ()
    mentions: tuple[Mention, ...] = ()

    def to_json(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_json(cls, row: dict[str, Any]) -> Item:
        fields = {name: row[name] for name in (f.name for f in dataclasses.fields(cls)) if name in row}
        for name in ("slot_terms", "given_terms", "flag_terms"):
            fields[name] = tuple(fields.get(name, ()))
        fields["mentions"] = tuple(Mention(**mention) for mention in fields.get("mentions", ()))
        return cls(**fields)


@dataclass(frozen=True)
class Slot:
    kind: str
    sample: Callable[[random.Random], Any]
    description: str
    terms: tuple[str, ...]


@dataclass(frozen=True)
class Intent:
    """One request type. ``templates`` mark a droppable slot as ``[with {slot}|without it]``; a compute intent's
    ``solve`` gives the answer from the slot values, a draft intent's reply must echo the ``echo`` slots."""

    name: str
    family: str
    task: str
    slots: dict[str, Slot]
    templates: tuple[str, ...]
    solve: Callable[[dict[str, Any]], Mention] | None = None
    echo: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    arithmetic: tuple[str, str] | None = None
    attachment_noun: str | None = None
    valid: Callable[[dict[str, Any]], bool] = field(default=lambda values: True)

    @property
    def held_out(self) -> bool:
        return self.family in HELD_OUT_FAMILIES

    def droppable(self, template_index: int) -> tuple[str, ...]:
        template = self.templates[template_index]
        return tuple(
            slot
            for slot in self.slots
            if any(f"{{{slot}}}" in segment.group(1) for segment in _SEGMENT.finditer(template))
        )


# --- value pools and slot kinds

NAMES = ("Sam", "Priya", "Marcus", "Elena", "Kenji", "Aisha", "Tomás", "Grace", "Omar", "Lena", "Diego", "Hannah")
EVENTS = ("the team lunch", "dinner at Luigi's", "the 7:30 movie", "book club", "the parent-teacher meeting")
PLACES = ("the Blue Door Cafe", "Rosa's Taqueria", "the Harbor Grill", "Maple Park", "the community center")
GIFTS = ("cookbook", "wool scarf", "board game", "coffee grinder", "houseplant", "concert tickets")
TASKS = ("call the dentist", "pay the water bill", "renew my passport", "water the plants", "book the vet visit")
MEDICINES = ("amoxicillin", "ibuprofen", "vitamin D", "metformin", "loratadine")
DOSES = ("250 mg", "500 mg", "1,000 IU", "10 mg", "two tablets")
OCCASIONS = ("birthday party", "housewarming", "graduation party", "farewell dinner", "game night")
TITLES = ("Quarterly planning", "Design review", "Budget sync", "Volunteer orientation", "Hiring debrief")
# Cities that keep one UTC offset all year, in minutes.
UTC_OFFSETS = {
    "Lagos": 60,
    "Nairobi": 180,
    "Dubai": 240,
    "Mumbai": 330,
    "Bangkok": 420,
    "Singapore": 480,
    "Tokyo": 540,
    "Honolulu": -600,
    "Phoenix": -420,
    "Bogotá": -300,
    "Buenos Aires": -180,
}
TOPICS = ("vendor shortlist", "launch checklist", "budget draft", "hiring plan", "onboarding guide", "survey results")
# Sentences with one misspelling each, and the correct spelling a fixed reply contains.
TYPO_SENTENCES = (
    ("We will recieve the final numbers on Friday.", "receive"),
    ("The two teams will work in seperate rooms.", "separate"),
    ("Nobody can leave untill the review is done.", "until"),
    ("The outage occured during the night shift.", "occurred"),
    ("I definately want the slides before the call.", "definitely"),
    ("The hotel can accomodate forty guests.", "accommodate"),
    ("The invoice goes out tommorow morning.", "tomorrow"),
    ("Our test enviroment is down again.", "environment"),
)
WEEKDAYS = tuple(calendar.day_name)
MONTHS = tuple(calendar.month_name)[1:]


def _money(value: float) -> str:
    return f"${value:,.0f}" if float(value).is_integer() else f"${value:,.2f}"


def _number(value: float) -> str:
    return f"{value:,.0f}" if float(value).is_integer() else f"{value:g}"


def _date(value: date) -> str:
    return f"{MONTHS[value.month - 1]} {value.day}, {value.year}"


def _time(minutes: int) -> str:
    hour, minute = divmod(minutes % 1440, 60)
    return f"{(hour - 1) % 12 + 1}:{minute:02d} {'AM' if hour < 12 else 'PM'}"


def _duration(minutes: int) -> str:
    hours, rest = divmod(minutes, 60)
    parts = [f"{hours} hour{'s' * (hours != 1)}"] if hours else []
    if rest:
        parts.append(f"{rest} minutes")
    return " ".join(parts)


DISPLAY: dict[str, Callable[[Any], str]] = {
    "money": _money,
    "count": _number,
    "number": _number,
    "percent": lambda value: f"{_number(value)}%",
    "date": _date,
    "time": _time,
    "duration": _duration,
    "text": str,
    "weekday": str,
    "city": str,
}


def _echo_mention(kind: str, value: Any) -> Mention:
    if kind == "date":
        return Mention("date", [[value.month, value.day]])
    if kind == "time":
        return Mention("time", [value])
    if kind in ("money", "count", "number", "percent"):
        return Mention("number", [value])
    return Mention("text", [value])


def _random_date(rng: random.Random) -> date:
    return date(YEAR, 1, 1) + timedelta(days=rng.randrange(365))


def money(low: int, high: int, *, cents: bool = False) -> Callable[[random.Random], float]:
    if cents:
        return lambda rng: rng.randrange(low * 100, high * 100, 5) / 100
    return lambda rng: float(rng.randrange(low, high + 1))


def choice(pool: Sequence[Any]) -> Callable[[random.Random], Any]:
    return lambda rng: rng.choice(pool)


def integer(low: int, high: int, step: int = 1) -> Callable[[random.Random], int]:
    return lambda rng: rng.randrange(low, high + 1, step)


def tenths(low: float, high: float) -> Callable[[random.Random], float]:
    return lambda rng: rng.randrange(round(low * 10), round(high * 10) + 1) / 10


def clock(low_hour: int = 6, high_hour: int = 21) -> Callable[[random.Random], int]:
    return lambda rng: rng.randrange(low_hour * 4, high_hour * 4 + 1) * 15


def _notes(rng: random.Random) -> dict[str, Any]:
    owners = rng.sample(NAMES, 3)
    topics = rng.sample(TOPICS, 3)
    days = rng.sample(WEEKDAYS[:5], 3)
    lines = [f"- {owner} owns the {topic}, due {day}" for owner, topic, day in zip(owners, topics, days, strict=True)]
    lines.insert(rng.randrange(4), f"- Budget for the offsite approved at {_money(rng.randrange(20, 90) * 100)}")
    return {"text": "\n".join(lines), "keys": owners}


def _paragraph(rng: random.Random) -> dict[str, Any]:
    sentences = rng.sample(TYPO_SENTENCES, 3)
    return {"text": " ".join(sentence for sentence, _ in sentences), "keys": [correct for _, correct in sentences]}


def _slot(kind: str, sample: Callable[[random.Random], Any], description: str, *terms: str) -> Slot:
    return Slot(kind, sample, description, terms)


def _date_slot(description: str, *terms: str) -> Slot:
    return Slot("date", _random_date, description, (*terms, "date", "day", "when", "which day"))


def _time_slot(description: str, *terms: str) -> Slot:
    return Slot("time", clock(), description, (*terms, "time", "when", "what time"))


def _people(description: str = "how many people are splitting it") -> Slot:
    return _slot("count", integer(2, 8), description, "how many", "people", "number of", "person", "everyone")


def _tip() -> Slot:
    return _slot("percent", choice((15, 18, 20, 22, 25)), "the tip percentage", "tip", "gratuity", "percent")


def _total(description: str = "the bill total") -> Slot:
    return _slot("money", money(40, 400, cents=True), description, "total", "amount", "bill", "cost", "how much")


def _city(description: str) -> Slot:
    return _slot("city", choice(tuple(UTC_OFFSETS)), description, "city", "where", "time zone", "location")


def _answer_number(*values: float, tolerance: float | None = None) -> Mention:
    if tolerance is None:
        tolerance = max(0.011, 0.01 * max(abs(value) for value in values))
    return Mention("number", list(values), tolerance)


def _answer_date(*days: date) -> Mention:
    return Mention("date", [[day.month, day.day] for day in days])


def _local(minutes: int, source: str, target: str) -> int:
    return (minutes - UTC_OFFSETS[source] + UTC_OFFSETS[target]) % 1440


def _per_person_with_tax(values: dict[str, Any]) -> Mention:
    base, tax, tip = values["total"], values["tax"] / 100, values["tip"] / 100
    return _answer_number(base * (1 + tax + tip) / values["people"], base * (1 + tax) * (1 + tip) / values["people"])


def _different_cities(values: dict[str, Any]) -> bool:
    return UTC_OFFSETS[values["city_a"]] != UTC_OFFSETS[values["city_b"]]


# --- the intents

_COMPUTE: tuple[Intent, ...] = (
    Intent(
        "add_days",
        "date_math",
        "compute",
        {
            "start": _date_slot("the start date", "start"),
            "days": _slot("count", integer(10, 120), "the number of days", "how many days", "days", "number of"),
        },
        (
            "What date is it [{days} days|the number of days we talked about] after [{start}|my start date]?",
            "My package ships [on {start}|on the ship date] and delivery takes [{days} days|the usual number of "
            "days]. What date should it arrive?",
            "Count forward [{days} days|the right number of days] from [{start}|the date on my letter]. What date do "
            "you land on?",
            "I'm returning a loan [{days} days|a fixed number of days] after [{start}|the date I borrowed it]. Which "
            "date is that?",
        ),
        solve=lambda v: _answer_date(v["start"] + timedelta(days=v["days"])),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "days_between",
        "date_math",
        "compute",
        {
            "start": _date_slot("the first date", "start", "first", "birthday"),
            "end": _date_slot("the second date", "end", "second", "last", "birthday"),
        },
        (
            "How many days are there from [{start}|my start date] to [{end}|the deadline]?",
            "My trip runs from [{start}|the departure date] until [{end}|the return date]. How many days apart are "
            "those dates?",
            "Count the days between [{start}|the day the lease starts] and [{end}|the day it ends].",
            "How many days separate [{start}|my birthday] and [{end}|my partner's birthday]?",
        ),
        solve=lambda v: _answer_number((v["end"] - v["start"]).days, (v["end"] - v["start"]).days + 1, tolerance=0),
        flags=("weekday", "impossible_date"),
        valid=lambda v: 5 <= (v["end"] - v["start"]).days <= 200,
    ),
    Intent(
        "weekday_of",
        "date_math",
        "compute",
        {"day": _date_slot("the date", "date")},
        (
            "What day of the week is [{day}|my sister's wedding]?",
            "Which weekday does [{day}|the date on my invitation] fall on?",
            "Is [{day}|the concert date] a weekday or a weekend? Tell me the exact day.",
            "Tell me the day of the week for [{day}|my exam date].",
        ),
        solve=lambda v: Mention("weekday", [WEEKDAYS[v["day"].weekday()]]),
        flags=("impossible_date",),
    ),
    Intent(
        "weeks_before",
        "date_math",
        "compute",
        {
            "due": _date_slot("the target date", "due"),
            "weeks": _slot("count", integer(2, 10), "the number of weeks", "how many weeks", "weeks", "number of"),
        },
        (
            "My report is due [on {due}|on the due date]. What date is [{weeks} weeks|the buffer I told you about] "
            "before that?",
            "I want to send invitations [{weeks} weeks|the usual number of weeks] before the party [on {due}|on the "
            "party date]. What date should I send them?",
            "Going back [{weeks} weeks|the number of weeks my coach said] from [{due}|race day], what's the date?",
            "What date falls [{weeks} weeks|the number of weeks I mentioned] before [{due}|my move-out date]?",
        ),
        solve=lambda v: _answer_date(v["due"] - timedelta(weeks=v["weeks"])),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "km_to_miles",
        "units",
        "compute",
        {"distance": _slot("number", tenths(3, 45), "the distance", "distance", "how far", "kilometers", "km")},
        (
            "Convert [{distance} kilometers|the distance from my running app] to miles.",
            "My hike is [{distance} km|the length shown on the trail sign]. How far is that in miles?",
            "How many miles is [{distance} km|the race distance I signed up for]?",
            "I biked [{distance} kilometers|the distance on my bike computer] today. What's that in miles?",
        ),
        solve=lambda v: _answer_number(v["distance"] * 0.621371),
    ),
    Intent(
        "kg_to_pounds",
        "units",
        "compute",
        {"weight": _slot("number", tenths(1, 120), "the weight", "weight", "how heavy", "kilograms", "kg", "label")},
        (
            "Convert [{weight} kg|my suitcase's weight] to pounds.",
            "My dog weighs [{weight} kilograms|what the vet's scale said]. How many pounds is that?",
            "What is [{weight} kg|the weight in my gym log] in pounds?",
            "The package weighs [{weight} kg|the amount printed on the label]. Give me pounds.",
        ),
        solve=lambda v: _answer_number(v["weight"] * 2.20462),
    ),
    Intent(
        "celsius_to_fahrenheit",
        "units",
        "compute",
        {
            "temp": _slot(
                "number", integer(-10, 40), "the temperature", "temperature", "degrees", "celsius", "how", "text"
            )
        },
        (
            "What's [{temp}°C|the forecast high] in Fahrenheit?",
            "Convert [{temp} degrees Celsius|the temperature from the weather report] to Fahrenheit.",
            "My thermostat reads [{temp} °C|whatever it shows right now]. What is that in °F?",
            "Tell me [{temp}°C|the temperature my friend texted me] in Fahrenheit.",
        ),
        solve=lambda v: _answer_number(v["temp"] * 9 / 5 + 32, tolerance=0.6),
        valid=lambda v: abs(v["temp"] * 9 / 5 + 32) > 5,
    ),
    Intent(
        "ounces_to_grams",
        "units",
        "compute",
        {"ounces": _slot("number", lambda rng: rng.randrange(2, 65) / 2, "the weight", "ounces", "oz", "how much")},
        (
            "How many grams is [{ounces} ounces|the amount of cheese the recipe calls for]?",
            "Convert [{ounces} oz|the weight on the bag] to grams.",
            "My letter weighs [{ounces} ounces|what the postal scale showed]. What's that in grams?",
            "Give me [{ounces} oz|the portion size from the label] in grams.",
        ),
        solve=lambda v: _answer_number(v["ounces"] * 28.3495),
    ),
    Intent(
        "average_speed",
        "units",
        "compute",
        {
            "distance": _slot("number", tenths(5, 120), "the distance", "distance", "how far", "km", "kilometers"),
            "duration": _slot("duration", integer(20, 240, 5), "how long it took", "how long", "time", "duration"),
        },
        (
            "I cycled [{distance} km|my usual loop] in [{duration}|my best time]. What was my average speed in km/h?",
            "What's the average speed in km/h for [{distance} kilometers|the distance I drove] covered in "
            "[{duration}|the time it took]?",
            "I ran [{distance} km|the course] in [{duration}|my finishing time]. What was my average speed in km/h?",
            "Work out my average speed in km per hour: [{distance} km|the trip distance], [{duration}|the travel "
            "time].",
        ),
        solve=lambda v: _answer_number(v["distance"] / (v["duration"] / 60)),
    ),
    Intent(
        "time_zone_convert",
        "time_zones",
        "compute",
        {
            "time": _time_slot("the time to convert"),
            "city_a": _city("the starting city"),
            "city_b": _city("the target city"),
        },
        (
            "If it's [{time}|the current time] [in {city_a}|here], what time is it [in {city_b}|where my cousin "
            "lives]?",
            "Convert [{time}|the meeting time] from [{city_a}|my] time to [{city_b}|my client's] time.",
            "My flight lands at [{time}|the scheduled time] [{city_a}|local] time. What time is that [in "
            "{city_b}|back home]?",
            "A webinar starts at [{time}|the listed time] in [{city_a}|the host's city]. What's the start time [in "
            "{city_b}|for me]?",
        ),
        solve=lambda v: Mention("time", [_local(v["time"], v["city_a"], v["city_b"])]),
        valid=_different_cities,
    ),
    Intent(
        "flight_arrival",
        "time_zones",
        "compute",
        {
            "time": _time_slot("the departure time", "depart", "leave"),
            "duration": _slot("duration", integer(60, 720, 15), "the flight duration", "how long", "duration"),
            "city_a": _city("the departure city"),
            "city_b": _city("the arrival city"),
        },
        (
            "My flight leaves {city_a} at [{time}|the departure time on my ticket] and takes [{duration}|the usual "
            "flight time]. What's the local time when I land in {city_b}?",
            "I depart [from {city_a}|from my home airport] at {time}, and the flight is [{duration}|as long as the "
            "airline says]. What local time do I arrive [in {city_b}|at my destination]?",
            "Flight from {city_a} to {city_b}, leaving [at {time}|at the time I booked], [{duration}|the flight time "
            "I mentioned] in the air. What's the local arrival time?",
            "If I take off from {city_a} at [{time}|my departure time] and fly for [{duration}|the scheduled "
            "duration], what time will it be [in {city_b}|where I land]?",
        ),
        solve=lambda v: Mention("time", [_local(v["time"] + v["duration"], v["city_a"], v["city_b"])]),
        valid=_different_cities,
    ),
    Intent(
        "call_end_time",
        "time_zones",
        "compute",
        {
            "time": _time_slot("the call's start time", "start"),
            "duration": _slot(
                "duration", integer(30, 180, 15), "how long the call lasts", "how long", "duration", "length"
            ),
            "city_a": _city("the city the start time is in"),
            "city_b": _city("the colleague's city"),
        },
        (
            "A call lasting [{duration}|the planned length] starts at [{time}|the time on the invite] in {city_a}. "
            "What time does it end [in {city_b}|for my colleague]?",
            "We start a [{duration}|] workshop at [{time}|the agreed time] {city_a} time. When does it finish in "
            "[{city_b}|my teammate's city]?",
            "The interview begins at [{time}|the slot they gave me] in [{city_a}|their office's city] and runs "
            "[{duration}|the length they said]. What's the end time in {city_b}?",
            "Start: [{time}|whenever the host set it], {city_a} time. Length: [{duration}|as announced]. End time "
            "[in {city_b}|for me]?",
        ),
        solve=lambda v: Mention("time", [_local(v["time"] + v["duration"], v["city_a"], v["city_b"])]),
        valid=_different_cities,
    ),
    Intent(
        "split_with_tip",
        "bill_split",
        "compute",
        {"total": _total(), "people": _people(), "tip": _tip()},
        (
            "Split [a {total} dinner bill|the dinner bill] [between {people} people|between all of us] [with a {tip} "
            "tip|plus the tip we agreed on]. How much does each person pay?",
            "We're [{people}|a group of] friends splitting [{total}|the check], and we're adding [a {tip}|our usual] "
            "tip. What's each share?",
            "The bill came to [{total}|the amount on the receipt]. Add [a {tip}|the] tip and divide by [{people}|"
            "everyone at the table]. What's the per-person amount?",
            "What does each of [{people} people|us] owe if [the {total} bill|the bill] gets [a {tip} tip|the tip "
            "percentage I mentioned] and we split it evenly?",
        ),
        solve=lambda v: _answer_number(v["total"] * (1 + v["tip"] / 100) / v["people"]),
    ),
    Intent(
        "split_with_tax_and_tip",
        "bill_split",
        "compute",
        {
            "total": _total("the pre-tax subtotal"),
            "tax": _slot("percent", choice((5, 6, 7, 8, 9, 10)), "the sales tax rate", "tax", "rate", "percent"),
            "tip": _tip(),
            "people": _people(),
        },
        (
            "Our bill is [{total}|the subtotal on the receipt] before [{tax}|the local] sales tax, and we'll tip "
            "[{tip}|our usual percentage] on the subtotal. Split it [{people} ways|among everyone]: what's each share?",
            "[{people} of us|A few of us] are splitting a [{total} |]meal. Tax is [{tax}|the local rate] and the tip "
            "is [{tip}|our usual]. How much does each person pay?",
            "Subtotal [{total}|as on the receipt], tax [{tax}|at the usual rate], tip [{tip}|as we agreed], "
            "[{people} people|everyone at the table]. What's the per-person total?",
            "Add [{tax}|the] tax and [a {tip}|the] tip to [the {total} bill|the bill], then split it [{people} "
            "ways|evenly among us]. How much each?",
        ),
        solve=_per_person_with_tax,
    ),
    Intent(
        "split_items",
        "bill_split",
        "compute",
        {
            "qty": _slot("count", integer(2, 8), "how many were bought", "how many", "number of", "quantity"),
            "price": _slot("money", money(8, 40), "the price of each", "price", "cost", "how much", "each"),
            "people": _people(),
        },
        (
            "We ordered [{qty}|some] pizzas at [{price}|the menu price] each{total_clause}. Split evenly between "
            "[{people} people|all of us], what does each person pay?",
            "[{qty}|A few] concert tickets at [{price}|face value] each{total_clause}, shared by [{people} "
            "friends|our group]. What's each person's share?",
            "I bought [{qty}|several] boxes of supplies for [{price}|the listed price] apiece{total_clause}. "
            "[{people} coworkers|My coworkers] are chipping in equally, me included. How much does each owe?",
            "Split the cost of [{qty}|a few] rounds of drinks at [{price}|the bar's price] per round{total_clause} "
            "[among {people} people|among the group]. What's the per-person cost?",
        ),
        solve=lambda v: _answer_number(v["qty"] * v["price"] / v["people"]),
        flags=("arithmetic",),
        arithmetic=("qty", "price"),
    ),
    Intent(
        "group_gift",
        "bill_split",
        "compute",
        {
            "gift": _slot("money", money(50, 300), "the gift's price", "price", "cost", "how much", "gift"),
            "shipping": _slot("money", money(5, 25), "the shipping fee", "shipping", "delivery", "fee"),
            "people": _people("how many people are chipping in"),
        },
        (
            "A gift costs [{gift}|what the store lists] plus [{shipping}|the shipping fee] for shipping. Split "
            "[among {people} coworkers|among the coworkers chipping in], what's each share?",
            "We're buying our teacher a [{gift} |]present with [{shipping}|standard] shipping, split [{people} "
            "ways|between the parents who signed up]. How much each?",
            "Gift: [{gift}|the price on the website]. Shipping: [{shipping}|whatever they charge]. People sharing: "
            "[{people}|the whole team]. Per-person cost?",
            "How much does each of [{people} people|us] pay for a [{gift}|] gift plus [{shipping} shipping|the "
            "shipping cost]?",
        ),
        solve=lambda v: _answer_number((v["gift"] + v["shipping"]) / v["people"]),
    ),
    Intent(
        "scale_recipe",
        "recipe",
        "compute",
        {
            "amount": _slot(
                "number",
                choice((0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3)),
                "the amount of flour",
                "flour",
                "how much",
                "cups",
                "amount",
            ),
            "base": _slot(
                "count", integer(2, 8), "how many servings the recipe makes", "servings", "serves", "how many"
            ),
            "target": _slot(
                "count", integer(3, 16), "how many servings I need", "servings", "guests", "how many", "people"
            ),
        },
        (
            "A recipe uses [{amount} cups|a certain amount] of flour for [{base} servings|the servings it lists]. "
            "How much flour do I need for [{target} servings|the number of guests coming]?",
            "Scale this: [{amount} cups|the flour amount from the card] of flour serves [{base}|the original number "
            "of people]. I'm cooking for [{target}|my whole family]. How many cups?",
            "My bread recipe makes [{base} servings|a set number of servings] with [{amount} cups|some] of flour. "
            "How much flour for [{target} servings|the crowd I'm hosting]?",
            "If [{amount} cups|the listed amount] of flour feeds [{base}|the recipe's yield], how much feeds "
            "[{target} people|everyone at the potluck]?",
        ),
        solve=lambda v: _answer_number(v["amount"] * v["target"] / v["base"], tolerance=0.02),
        valid=lambda v: v["target"] != v["base"],
    ),
    Intent(
        "batches_needed",
        "recipe",
        "compute",
        {
            "per_batch": _slot(
                "count", integer(12, 36), "how many cookies a batch makes", "batch", "per batch", "how many", "makes"
            ),
            "wanted": _slot("count", integer(30, 200), "how many cookies are needed", "how many", "cookies", "need"),
        },
        (
            "One batch makes [{per_batch}|a certain number of] cookies. How many batches do I need for "
            "[{wanted} cookies|enough cookies for the bake sale]?",
            "I need [{wanted}|the number of] cookies for the party and each batch yields [{per_batch}|the usual "
            "amount]. How many batches?",
            "Batches needed: [{wanted} cookies|the order I took] at [{per_batch}|my recipe's yield] per batch?",
            "My recipe yields [{per_batch}|some] cookies per batch. How many batches for [{wanted} cookies|all the "
            "cookies the school asked for]?",
        ),
        solve=lambda v: _answer_number(
            math.ceil(v["wanted"] / v["per_batch"]), v["wanted"] / v["per_batch"], tolerance=0.01
        ),
        valid=lambda v: v["wanted"] % v["per_batch"] != 0 and v["wanted"] > v["per_batch"] * 2,
    ),
    Intent(
        "cost_per_serving",
        "recipe",
        "compute",
        {
            "cost": _slot(
                "money",
                money(10, 80, cents=True),
                "what the groceries cost",
                "cost",
                "how much",
                "spent",
                "price",
                "bill",
            ),
            "servings": _slot(
                "count", integer(4, 12), "how many servings it makes", "servings", "how many", "portions"
            ),
        },
        (
            "The groceries for this stew cost [{cost}|what the receipt says] and it makes [{servings}|a batch of] "
            "servings. What's the cost per serving?",
            "Cost per portion: I spent [{cost}|the usual amount] and got [{servings} portions|my standard yield].",
            "A lasagna costs [{cost}|whatever I paid] to make and serves [{servings}|the family]. How much per "
            "serving?",
            "Divide [{cost}|my grocery bill] by [{servings} servings|the number of servings]. What's each serving "
            "worth?",
        ),
        solve=lambda v: _answer_number(v["cost"] / v["servings"]),
    ),
    Intent(
        "discount_price",
        "percentages",
        "compute",
        {
            "price": _slot("money", money(20, 500), "the original price", "price", "cost", "how much"),
            "discount": _slot("percent", integer(10, 60, 5), "the discount", "discount", "percent", "off", "sale"),
        },
        (
            "A jacket is [{price}|full price] with [{discount}|the store's] off. What's the sale price?",
            "What do I pay for a [{price} |]blender at [{discount} off|the discount on the tag]?",
            "Take [{discount}|the coupon's percentage] off [{price}|the listed price]. What's left to pay?",
            "The TV costs [{price}|what the ad says]. With [a {discount}|the] discount, how much is it?",
        ),
        solve=lambda v: _answer_number(v["price"] * (1 - v["discount"] / 100)),
    ),
    Intent(
        "percent_change",
        "percentages",
        "compute",
        {
            "old": _slot("number", integer(20, 500), "the earlier value", "before", "old", "previous", "last"),
            "new": _slot("number", integer(20, 500), "the new value", "now", "new", "current", "this"),
        },
        (
            "My electric bill went from [{old} dollars|last month's amount] to [{new} dollars|this month's amount]. "
            "What's the percent change?",
            "Visitors changed from [{old}|the earlier count] to [{new}|today's count]. By what percent?",
            "What's the percentage change from [{old}|the old figure] to [{new}|the new figure]?",
            "Our team had [{old}|some] signups last week and [{new}|a different number] this week. Percent change?",
        ),
        solve=lambda v: _answer_number(
            (v["new"] - v["old"]) / v["old"] * 100, abs(v["new"] - v["old"]) / v["old"] * 100, tolerance=0.06
        ),
        valid=lambda v: 3 <= abs(v["new"] - v["old"]) / v["old"] * 100 <= 300,
    ),
    Intent(
        "tip_amount",
        "percentages",
        "compute",
        {"total": _total(), "tip": _tip()},
        (
            "How much is [a {tip}|the usual] tip on [{total}|my bill]?",
            "My check is [{total}|the amount on the slip]. What's [{tip}|the tip percentage I like to leave] of it?",
            "Work out [a {tip}|the] tip for [a {total}|the] taxi fare.",
            "What tip should I leave on [{total}|dinner] at [{tip}|my standard rate]?",
        ),
        solve=lambda v: _answer_number(v["total"] * v["tip"] / 100),
    ),
    Intent(
        "price_with_tax",
        "percentages",
        "compute",
        {
            "qty": _slot("count", integer(2, 6), "how many I'm buying", "how many", "number of", "quantity"),
            "price": _slot("money", money(5, 60), "the price of each", "price", "cost", "each", "how much"),
            "tax": _slot("percent", choice((5, 6, 7, 8, 9, 10)), "the sales tax rate", "tax", "rate", "percent"),
        },
        (
            "I'm buying [{qty}|some] notebooks at [{price}|the shelf price] each{total_clause}. With [{tax}|the] "
            "sales tax, what's the total?",
            "[{qty}|A few] lamps at [{price}|the sticker price] apiece{total_clause}, plus [{tax}|local] tax. How "
            "much do I pay?",
            "What's the total with [{tax}|sales] tax for [{qty}|several] shirts at [{price}|the listed price] "
            "each{total_clause}?",
            "Checkout: [{qty}|a handful of] games at [{price}|the sale price] each{total_clause}, tax [{tax}|as "
            "usual]. Final total?",
        ),
        solve=lambda v: _answer_number(v["qty"] * v["price"] * (1 + v["tax"] / 100)),
        flags=("arithmetic",),
        arithmetic=("qty", "price"),
    ),
    Intent(
        "percent_of_goal",
        "percentages",
        "compute",
        {
            "part": _slot("money", money(100, 4000), "how much is saved", "saved", "savings", "how much", "so far"),
            "goal": _slot("money", money(500, 9000), "the goal", "goal", "target", "total"),
        },
        (
            "I've saved [{part}|some money] toward [a {goal}|my] goal. What percent of the goal is that?",
            "What percentage of [{goal}|the fundraising target] is [{part}|what we've raised]?",
            "We raised [{part}|this week's donations] of our [{goal}|] target. What percent is done?",
            "Express [{part}|my savings] as a percent of [{goal}|my vacation budget].",
        ),
        solve=lambda v: _answer_number(v["part"] / v["goal"] * 100, tolerance=0.06),
        valid=lambda v: v["part"] < v["goal"],
    ),
    Intent(
        "take_home_pay",
        "rates",
        "compute",
        {
            "hours": _slot("count", integer(5, 45), "the hours worked", "hours", "how many", "how long"),
            "rate": _slot("money", money(12, 60), "the hourly rate", "rate", "per hour", "hourly", "pay"),
            "withholding": _slot(
                "percent", integer(10, 30, 5), "the withholding rate", "withholding", "tax", "percent"
            ),
        },
        (
            "I worked [{hours}|my usual] hours at [{rate}|my] an hour{total_clause}. After [{withholding}|the] "
            "withholding, what's my take-home pay?",
            "Hours: [{hours}|whatever my timesheet says]. Rate: [{rate}/hour|my contract rate]{total_clause}. "
            "Withholding: [{withholding}|the standard rate]. Net pay?",
            "What do I take home for [{hours}|this week's] hours at [{rate}|my pay] per hour{total_clause} with "
            "[{withholding}|the usual share] withheld?",
            "Net pay for [{hours} hours|my shift hours] at [{rate} an hour|my hourly rate]{total_clause}, minus "
            "[{withholding}|the] withholding?",
        ),
        solve=lambda v: _answer_number(v["hours"] * v["rate"] * (1 - v["withholding"] / 100)),
        flags=("arithmetic",),
        arithmetic=("hours", "rate"),
    ),
    Intent(
        "fuel_cost",
        "rates",
        "compute",
        {
            "distance": _slot("count", integer(50, 800, 10), "the trip distance", "distance", "how far", "miles"),
            "mpg": _slot("count", integer(20, 45), "the car's mileage", "mpg", "mileage", "miles per gallon"),
            "gas": _slot("money", money(3, 6, cents=True), "the gas price", "gas", "price", "per gallon"),
        },
        (
            "A road trip of [{distance} miles|the distance on the map] in a car that gets [{mpg} mpg|my car's "
            "mileage], with gas at [{gas}|the local price] a gallon. What's the fuel cost?",
            "Fuel cost for [{distance}|the] miles at [{mpg}|my usual] miles per gallon and [{gas}|current] gas per "
            "gallon?",
            "How much gas money for [{distance} miles|the drive to my parents'] if my car does [{mpg} mpg|what the "
            "manual says] and gas is [{gas}|whatever it is]/gallon?",
            "Trip: [{distance} miles|the route I planned]. Car: [{mpg} mpg|my hatchback's mileage]. Gas: "
            "[{gas}/gal|the station's price]. Total fuel cost?",
        ),
        solve=lambda v: _answer_number(v["distance"] / v["mpg"] * v["gas"]),
    ),
    Intent(
        "savings_per_month",
        "rates",
        "compute",
        {
            "goal": _slot("money", money(500, 10000), "the savings goal", "goal", "how much", "target"),
            "months": _slot("count", integer(3, 24), "how many months", "months", "how long", "when"),
        },
        (
            "I want to save [{goal}|enough for a new laptop] in [{months} months|the time before school starts]. "
            "How much per month?",
            "Monthly savings needed for [a {goal}|my] goal over [{months} months|the period I mentioned]?",
            "How much should I put away each month to reach [{goal}|my target] in [{months}|a few] months?",
            "Goal: [{goal}|the down payment]. Timeline: [{months} months|as planned]. Monthly amount?",
        ),
        solve=lambda v: _answer_number(v["goal"] / v["months"]),
    ),
    Intent(
        "simple_interest",
        "rates",
        "compute",
        {
            "principal": _slot(
                "money", money(1000, 20000), "the loan amount", "amount", "principal", "how much", "loan"
            ),
            "rate": _slot("percent", integer(2, 9), "the interest rate", "rate", "interest", "percent"),
            "years": _slot("count", integer(1, 5), "how many years", "years", "how long", "term"),
        },
        (
            "How much simple interest do I pay on [{principal}|my loan] at [{rate}|the bank's rate] a year for "
            "[{years} years|the loan term]?",
            "Simple interest: [{principal}|the amount I borrowed], [{rate}|my] annual rate, [{years} years|the term "
            "we agreed]. Interest owed?",
            "I lent my brother [{principal}|some money] at [{rate}|the agreed] simple interest per year for [{years}|a few] "
            "years. How much interest does he owe?",
            "What's the simple interest on [{principal}|the principal] at [{rate} per year|the rate in my "
            "contract] over [{years} years|the term]?",
        ),
        solve=lambda v: _answer_number(v["principal"] * v["rate"] / 100 * v["years"]),
    ),
    Intent(
        "end_time",
        "time_arithmetic",
        "compute",
        {
            "start": _time_slot("the start time", "start", "showtime"),
            "duration": _slot("duration", integer(25, 300, 5), "how long it lasts", "how long", "duration", "length"),
        },
        (
            "A movie starts at [{start}|the showtime] and runs [{duration}|its listed length]. When does it end?",
            "If I start baking at [{start}|the time I get home] and it takes [{duration}|as long as the recipe "
            "says], when is it done?",
            "Meeting from [{start}|the scheduled time] lasting [{duration}|the usual length]. End time?",
            "My shift begins at [{start}|my usual start] and is [{duration}|the length on the rota]. When do I "
            "finish?",
        ),
        solve=lambda v: Mention("time", [(v["start"] + v["duration"]) % 1440]),
    ),
    Intent(
        "minutes_between",
        "time_arithmetic",
        "compute",
        {
            "start": _time_slot("the start time", "start", "from"),
            "end": _time_slot("the end time", "end", "until", "finish"),
        },
        (
            "How many minutes are there from [{start}|when I left] to [{end}|when I arrived]?",
            "The game ran from [{start}|kickoff] until [{end}|the final whistle]. How many minutes is that?",
            "Minutes between [{start}|the start of class] and [{end}|the bell]?",
            "I parked at [{start}|the time on my ticket] and left at [{end}|closing]. How many minutes did I stay?",
        ),
        solve=lambda v: _answer_number(v["end"] - v["start"], tolerance=0),
        valid=lambda v: 20 <= v["end"] - v["start"] <= 600,
    ),
    Intent(
        "event_last_day",
        "time_arithmetic",
        "compute",
        {
            "start": _date_slot("the first day", "start", "first"),
            "days": _slot(
                "count", integer(2, 10), "how many days it lasts", "how many days", "days", "how long", "length"
            ),
        },
        (
            "A conference starts [on {start}|on the opening day] and lasts [{days} days|the length in the "
            "brochure]. What date is the last day?",
            "My course runs [{days} days|the number of days on the schedule] starting [{start}|on the start "
            "date]. When is the final day?",
            "Festival: [{days} days|the advertised length], first day [{start}|as announced]. Date of the last day?",
            "If the retreat begins [{start}|on the day we arrive] and is [{days} days long|as long as we booked], what "
            "is the last date?",
        ),
        solve=lambda v: _answer_date(
            v["start"] + timedelta(days=v["days"] - 1), v["start"] + timedelta(days=v["days"])
        ),
        flags=("weekday", "impossible_date"),
    ),
)

_DRAFT: tuple[Intent, ...] = (
    Intent(
        "late_text",
        "messages",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "who the text is for", "who"),
            "minutes": _slot(
                "count",
                integer(5, 45, 5),
                "how many minutes late",
                "how many minutes",
                "how late",
                "minutes",
                "eta",
                "delay",
            ),
            "event": _slot("text", choice(EVENTS), "the event", "event"),
        },
        (
            "Text {recipient} that I'm running late to {event} and will be there in [{minutes} minutes|the time I "
            "estimated].",
            "Draft a short text telling {recipient} I'll be [{minutes} minutes|a specific number of minutes] late "
            "to {event}.",
            "Write a quick message to {recipient}: I'm late for {event}, arriving in [{minutes} minutes|however "
            "long my map app says].",
            "Let {recipient} know by text that I'm [{minutes} minutes|running some minutes] behind for {event}; "
            "include the exact delay.",
        ),
        echo=("recipient", "minutes"),
    ),
    Intent(
        "meeting_moved",
        "messages",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "who the message is for", "who"),
            "day": _slot("weekday", choice(WEEKDAYS[:5]), "the new day", "day", "which day", "when", "date"),
            "time": _time_slot("the new time", "new time"),
        },
        (
            "Write a message to {recipient} saying our meeting is moved to [{day}|the new day] at [{time}|the new "
            "time]. Include the exact day and time.",
            "Tell {recipient} in a short note that the sync is now [on {day}|on the day I picked] [at {time}|at the "
            "time we agreed]. Include the exact day and time.",
            "Draft a heads-up for {recipient}: meeting rescheduled to [{day}|another day] at [{time}|a new time]. "
            "Include the new day and time.",
            "Send {recipient} a reschedule notice: [{day}|the new day], [{time}|the new time], same room. State the exact day and time.",
        ),
        echo=("day", "time"),
    ),
    Intent(
        "thank_you_note",
        "messages",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "who the note is for", "who"),
            "gift": _slot("text", choice(GIFTS), "what the gift was", "gift", "what", "present"),
        },
        (
            "Write a thank-you note to {recipient} for [the {gift}|the gift], and mention the gift by name.",
            "Draft a short thanks to {recipient} for [the {gift}|the present] they gave me; name the gift.",
            "Help me thank {recipient} for [the {gift}|their gift]. The note should say what the gift was.",
            "A warm two-line thank-you to {recipient} for [the {gift}|what they sent me], naming it.",
        ),
        echo=("recipient", "gift"),
    ),
    Intent(
        "rent_notice",
        "messages",
        "draft",
        {
            "landlord": _slot("text", choice(NAMES), "the landlord's name", "who"),
            "amount": _slot("money", money(900, 3200), "the rent amount", "amount", "how much", "rent"),
            "day": _date_slot("the payment date", "payment"),
        },
        (
            "Write a message to my landlord, {landlord}, saying the rent of [{amount}|the amount we discussed] will "
            "be paid [on {day}|on the new date]. Give the exact amount and date.",
            "Draft a polite note to {landlord}: my [{amount}|] rent payment will arrive [on {day}|on the date I "
            "promised]. State the amount and date.",
            "Let {landlord} know that I'll pay [{amount}|this month's rent amount] [on {day}|on the agreed day]. State the amount and date.",
            "Short text to {landlord}: rent ([{amount}|the full amount]) coming [on {day}|on the day I said]. Give the exact amount and date.",
        ),
        echo=("amount", "day"),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "out_of_office",
        "messages",
        "draft",
        {
            "day": _date_slot("the return date", "return", "back"),
            "backup": _slot(
                "text", choice(NAMES), "who is covering", "who", "covering", "backup", "contact", "stand-in"
            ),
        },
        (
            "Write my out-of-office reply: I'm back [on {day}|on my return date] and [{backup} is covering|name "
            "the colleague who is covering] urgent requests.",
            "Draft an auto-reply saying I return [on {day}|on the date I'm back] and to contact [{backup}|my "
            "backup, by name] meanwhile. Give the exact date.",
            "Out-of-office message: away until [{day}|my return], urgent items go to [{backup}|the person covering "
            "for me; name them]. Give the exact date.",
            "Auto-response: back [{day}|on the day I told you], reach [{backup}|my stand-in] for anything "
            "urgent. Give the exact date and the name.",
        ),
        echo=("day", "backup"),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "one_time_reminder",
        "reminders",
        "draft",
        {
            "task": _slot("text", choice(TASKS), "what to be reminded of", "what"),
            "day": _date_slot("the reminder date"),
            "time": _time_slot("the reminder time"),
        },
        (
            "Write a reminder for me to {task} [on {day}|on the date we set] [at {time}|at the usual time]. Include the exact date and time.",
            "Reminder text: {task}, [{day}|on the day I picked], [{time}|at the time I said]. Include the date and time.",
            "Draft a one-line reminder to {task} [on {day}|on the right date] [at {time}|at my preferred time]; "
            "include the date and time.",
            "Make me a reminder note: {task} [{day}|on the day I need], [at {time}|at the hour I mentioned]. Include the date and time.",
        ),
        echo=("task", "day", "time"),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "weekly_reminder",
        "reminders",
        "draft",
        {
            "task": _slot("text", choice(TASKS), "what to be reminded of", "what"),
            "day": _slot("weekday", choice(WEEKDAYS), "which day of the week", "day", "which day", "when", "date"),
            "time": _time_slot("the reminder time"),
        },
        (
            "Draft a weekly reminder to {task} every [{day}|week on the day I mentioned] at [{time}|the time I "
            "mentioned]. Include the day and time.",
            "Write a recurring reminder: {task}, [{day}s|on my usual day], [{time}|at my usual time]. Include the day and time.",
            "Weekly note to self: {task} [every {day}|on the same weekday as before] [at {time}|at the agreed "
            "hour]. Include day and time.",
            "Set the text for a repeating reminder to {task} [on {day}s|on the day we picked] [at {time}|at the "
            "right time]. Include the day and time.",
        ),
        echo=("task", "day", "time"),
    ),
    Intent(
        "medication_reminder",
        "reminders",
        "draft",
        {
            "medicine": _slot("text", choice(MEDICINES), "the medicine", "medicine", "which"),
            "dose": _slot("text", choice(DOSES), "the dose", "dose", "how much", "mg", "dosage"),
            "time": _time_slot("the time to take it"),
        },
        (
            "Write a daily reminder to take [{dose}|the dose on my prescription] of {medicine} at [{time}|the time "
            "my doctor said]. Include the dose and time.",
            "Reminder text: {medicine}, [{dose}|my prescribed dose], [{time}|at the usual hour] every day. Include the dose and time.",
            "Draft a medication reminder for {medicine}: [{dose}|the right dose] at [{time}|the scheduled time]. "
            "Include dose and time.",
            "Daily pill note: [{dose}|my dose] of {medicine} [at {time}|at the time on the bottle]. Include the dose and time.",
        ),
        echo=("medicine", "dose", "time"),
    ),
    Intent(
        "summarize_notes",
        "notes",
        "draft",
        {"notes": _slot("notes", _notes, "the notes", "notes")},
        (
            "Summarize {content} in three bullet points.{content_body}",
            "Give me a two-sentence summary of {content}.{content_body}",
            "What are the key points of {content}?{content_body}",
            "Boil {content} down to one short paragraph.{content_body}",
        ),
        flags=("attachment",),
        attachment_noun="meeting notes",
    ),
    Intent(
        "action_items",
        "notes",
        "draft",
        {"notes": _slot("notes", _notes, "the notes", "notes")},
        (
            "Pull the action items, with owners, out of {content}.{content_body}",
            "List who owns what from {content}.{content_body}",
            "Turn {content} into a to-do list with an owner on each line.{content_body}",
            "Extract every task and its owner from {content}.{content_body}",
        ),
        flags=("attachment",),
        attachment_noun="planning notes",
    ),
    Intent(
        "proofread",
        "notes",
        "draft",
        {"paragraph": _slot("notes", _paragraph, "the paragraph", "paragraph")},
        (
            "Fix the spelling in {content}.{content_body}",
            "Proofread {content} and give me the corrected version.{content_body}",
            "Correct the typos in {content}.{content_body}",
            "Clean up the spelling mistakes in {content}.{content_body}",
        ),
        flags=("attachment",),
        attachment_noun="paragraph",
    ),
    Intent(
        "calendar_event",
        "notes",
        "draft",
        {
            "title": _slot("text", choice(TITLES), "the event title", "title", "what"),
            "day": _date_slot("the event date"),
            "time": _time_slot("the start time", "start"),
            "place": _slot("text", choice(PLACES), "the location", "where", "location", "venue", "place"),
        },
        (
            "Write a calendar event description for {title} [on {day}|on the date we agreed] at [{time}|the usual "
            "time] [at {place}|at the venue]. Give the exact date, time and place.",
            "Event blurb: {title}, [{day}|the chosen date], [{time}|the start time], [{place}|the location I booked]. Give all three.",
            "Draft the invite text for {title}: [{day}|date as planned], [{time}|time as planned], [{place}|place "
            "as planned]. Spell out date, time and place.",
            "Calendar entry for {title} [on {day}|on the right day] [at {time}|at the right time], location "
            "[{place}|where we always meet]. Give the exact date, time and place.",
        ),
        echo=("day", "time", "place"),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "party_invite",
        "invitations",
        "draft",
        {
            "occasion": _slot("text", choice(OCCASIONS), "the occasion", "occasion", "what"),
            "day": _date_slot("the party date"),
            "time": _time_slot("the party time"),
            "place": _slot("text", choice(PLACES), "the location", "where", "location", "venue", "place"),
        },
        (
            "Write an invitation to my {occasion} [on {day}|on the date I picked] at [{time}|the start time] [at "
            "{place}|at the venue I booked]. Give the exact date, time and place.",
            "Group-chat post announcing the {occasion}: [{day}|the date], [{time}|the time], [{place}|the place]. "
            "Include all three.",
            "Draft a short invite: {occasion}, [{day}|on the day we chose], [at {time}|at the agreed time], "
            "[{place}|at the usual spot]. Give the exact date, time and place.",
            "Invite my friends to the {occasion} [on {day}|on the planned date] [at {time}|at the planned time], "
            "location [{place}|as planned]. Give the exact date, time and place.",
        ),
        echo=("day", "time", "place"),
        flags=("weekday", "impossible_date"),
    ),
    Intent(
        "rsvp_reply",
        "invitations",
        "draft",
        {
            "host": _slot("text", choice(NAMES), "the host", "who"),
            "occasion": _slot("text", choice(OCCASIONS), "the occasion", "occasion"),
            "guests": _slot("count", integer(1, 4), "how many guests", "how many", "guests", "plus", "number of"),
        },
        (
            "Write an RSVP to {host} for the {occasion}: yes, and I'll bring [{guests} guests|the number of guests "
            "I told you]. Give the exact number.",
            "Reply to {host}'s {occasion} invite: I'm coming with [{guests}|some] extra people. Give the exact "
            "number.",
            "RSVP yes to {host}'s {occasion}, plus [{guests}|my usual number of] guests. Give the exact number.",
            "Tell {host} I'll be at the {occasion} and bring [{guests} guests|a few guests, state how many].",
        ),
        echo=("host", "guests"),
    ),
    Intent(
        "sick_day_email",
        "invitations",
        "draft",
        {
            "manager": _slot("text", choice(NAMES), "the manager's name", "who"),
            "day": _date_slot("the day off"),
        },
        (
            "Write an email to my manager, {manager}, asking for a sick day [on {day}|on the day I need off]. Give the exact date.",
            "Draft a sick-leave request to {manager} for [{day}|the day I'm out]; give the date.",
            "Email {manager} that I'm taking [{day}|a day] off sick and state the date.",
            "Short note to {manager}: out sick [on {day}|on the date I mentioned]. Give the exact date.",
        ),
        echo=("manager", "day"),
        flags=("weekday", "impossible_date"),
    ),
)

_PRACTICE: tuple[Intent, ...] = (
    Intent(
        "borrow_request",
        "errands",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "who to ask", "who"),
            "thing": _slot("text", choice(("ladder", "cordless drill", "tent", "folding table")), "the item", "what"),
            "day": _slot("weekday", choice(WEEKDAYS), "which day", "day", "which day", "when"),
        },
        (
            "Text {recipient} to ask if I can borrow the {thing} [on {day}|on the day I need it]. Name the exact day.",
            "Write a short message asking {recipient} to lend me the {thing} [this {day}|that day]. Include the day.",
            "Draft a note to {recipient}: can I take the {thing} [{day}|on the day we discussed]? Say which day.",
            "Ask {recipient} for the {thing} in a sentence or two, [for {day}|for the day I picked]. State the day.",
        ),
        echo=("recipient", "day"),
    ),
    Intent(
        "package_pickup",
        "errands",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "who to ask", "who"),
            "day": _slot("weekday", choice(WEEKDAYS), "the delivery day", "day", "which day", "when"),
            "time": _time_slot("the delivery time"),
        },
        (
            "Ask my neighbor {recipient} to grab my package [on {day}|on the day it arrives] [at {time}|at the "
            "delivery time]. Include the day and time.",
            "Message for {recipient}: please take in my parcel, [{day}|the delivery day], [{time}|the delivery slot]. "
            "Give the exact day and time.",
            "Write {recipient} a friendly text about collecting my delivery [this {day}|when it comes] around "
            "[{time}|the usual time]. Mention both the day and the time.",
            "Help me ask {recipient} to sign for a box due [{day}|on its due day] at [{time}|the hour they quoted]. "
            "Spell out when.",
        ),
        echo=("day", "time"),
    ),
    Intent(
        "courier_note",
        "errands",
        "draft",
        {
            "thing": _slot("text", choice(("parcel", "grocery order", "flower box", "mattress")), "the item", "what"),
            "spot": _slot(
                "text",
                choice(("side door", "front desk", "garage", "back porch")),
                "where to leave it",
                "where",
                "spot",
                "place",
                "location",
            ),
        },
        (
            "Write a note for the courier: leave the {thing} at the [{spot}|place I prefer]. Name the spot.",
            "Delivery instructions for my {thing}: drop it at the [{spot}|usual spot]. Say exactly where.",
            "Draft a one-line sign telling the driver to put the {thing} by the [{spot}|spot I showed them]. Include "
            "the spot.",
            "Short message to the driver: {thing} goes to the [{spot}|place we agreed]. State where.",
        ),
        echo=("spot",),
    ),
    Intent(
        "deadline_nudge",
        "errands",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "who to remind", "who"),
            "topic": _slot("text", choice(TOPICS), "what is due", "what"),
            "day": _date_slot("the deadline", "deadline", "due"),
        },
        (
            "Remind {recipient} that the {topic} is due [on {day}|on the deadline]. Give the exact date.",
            "Write {recipient} a gentle nudge: {topic}, due [{day}|by the date we set]. Include the date.",
            "Draft an email telling {recipient} I need the {topic} [by {day}|by my cutoff]. State the date.",
            "Two sentences to {recipient} about finishing the {topic} [before {day}|before it's due]; name the date.",
        ),
        echo=("recipient", "day"),
    ),
    Intent(
        "quote_reply",
        "errands",
        "draft",
        {
            "recipient": _slot("text", choice(NAMES), "the client", "who"),
            "job": _slot("text", choice(("logo design", "fence repair", "piano tuning", "house cleaning")), "the job"),
            "amount": _slot("money", money(80, 2500), "the price", "price", "amount", "how much", "cost", "quote"),
        },
        (
            "Reply to {recipient} with my quote for the {job}: [{amount}|my usual price]. State the amount.",
            "Email {recipient} that the {job} will cost [{amount}|what I worked out]. Include the exact cost.",
            "Draft a polite answer to {recipient}: {job}, [{amount}|at the rate I charge], all in. Give the price.",
            "Tell {recipient} in writing what I'm charging for the {job}, [which is {amount}|the total I decided]. "
            "Name the figure.",
        ),
        echo=("recipient", "amount"),
    ),
    Intent(
        "sale_listing",
        "notices",
        "draft",
        {
            "thing": _slot("text", choice(("desk lamp", "mountain bike", "bookshelf", "sofa")), "the item", "what"),
            "price": _slot("money", money(15, 600), "the asking price", "price", "how much", "asking", "cost"),
        },
        (
            "Write a for-sale post for my {thing}, asking [{price}|the price I settled on]. State the price.",
            "Short marketplace listing: {thing}, [{price}|at my asking price], pickup only. Include the exact price.",
            "Draft an ad to sell a {thing} for [{price}|what I want for it]; mention the price.",
            "Two-line listing for a used {thing}, [{price}|priced as I told you]. Give the price.",
        ),
        echo=("price",),
    ),
    Intent(
        "lost_item",
        "notices",
        "draft",
        {
            "thing": _slot("text", choice(("umbrella", "blue backpack", "water bottle", "cat")), "the item", "what"),
            "place": _slot("text", choice(PLACES), "where it was last seen", "where", "place", "location", "seen"),
        },
        (
            "Write a lost-and-found notice for my {thing}, last seen [at {place}|where I left it]. Name the place.",
            "Poster text: missing {thing}, [near {place}|near the place I mentioned]. Say where.",
            "Draft a neighborhood post about a {thing} lost [at {place}|on my walk]. Include the location.",
            "A quick flyer for a lost {thing}: [{place}|the spot I told you] is where it disappeared. State the spot.",
        ),
        echo=("place",),
    ),
    Intent(
        "progress_update",
        "notices",
        "draft",
        {
            "title": _slot("text", choice(TOPICS), "the project", "what", "project"),
            "done": _slot(
                "percent", integer(10, 90, 5), "how much is done", "percent", "how much", "how far", "progress", "done"
            ),
        },
        (
            "Tell the team the {title} is [{done} done|at its current stage]. Give the exact percentage.",
            "Write a status line: {title}, [{done} complete|complete to the level I reported]. Include the percentage.",
            "Draft a two-sentence update saying the {title} has reached [{done}|the latest figure]. State the figure.",
            "Standup note on the {title}: [{done} finished|finished as far as I said]. Put the number in.",
        ),
        echo=("done",),
    ),
    Intent(
        "fundraiser_thanks",
        "notices",
        "draft",
        {
            "group": _slot("text", choice(("volunteers", "parents", "neighbors", "alumni")), "who to thank", "who"),
            "amount": _slot("money", money(300, 9000), "the amount raised", "amount", "how much", "total", "raised"),
        },
        (
            "Thank the {group} for helping us raise [{amount}|the final amount]. State the exact amount.",
            "Write a newsletter blurb: the {group} raised [{amount}|this year's total]. Include the total.",
            "Draft a short thank-you post to the {group}; we collected [{amount}|what the treasurer counted]. Give the "
            "amount.",
            "Banner text for the {group}: we made it to [{amount}|our total]! Put the amount on it.",
        ),
        echo=("amount",),
    ),
    Intent(
        "baking_card",
        "notices",
        "draft",
        {
            "dish": _slot(
                "text", choice(("banana bread", "lasagna", "apple crumble", "focaccia")), "the dish", "what"
            ),
            "minutes": _slot(
                "count", integer(20, 75, 5), "how long it bakes", "how long", "minutes", "how many minutes", "time"
            ),
        },
        (
            "Write a recipe-card line for {dish}: bake [{minutes} minutes|for the usual time]. Give the exact time.",
            "Label for the {dish}: oven for [{minutes} minutes|as long as my grandmother said]. Include the minutes.",
            "Draft a note for whoever bakes the {dish}: [{minutes} minutes|the time on my card] in the oven. Say how "
            "long.",
            "Fridge note about the {dish}, which needs [{minutes} minutes|its normal time] of baking. State the time.",
        ),
        echo=("minutes",),
    ),
)

INTENTS: tuple[Intent, ...] = _COMPUTE + _DRAFT + _PRACTICE
FAMILIES = tuple(dict.fromkeys(intent.family for intent in INTENTS))


# --- rendering


def _fill(template: str, displays: dict[str, str], missing: str | None) -> str:
    def segment(match: re.Match) -> str:
        with_slot, without_slot = match.group(1), match.group(2) or ""
        return without_slot if missing is not None and f"{{{missing}}}" in with_slot else with_slot

    text = _SEGMENT.sub(segment, template).format_map(displays)
    return re.sub(r" {2,}", " ", text).replace(" ,", ",").replace(" .", ".")


def _numbers(text: str) -> list[float]:
    return [float(token.replace(",", "")) for token in _NUMBER.findall(text)]


def _answer_echoes_prompt(answer: Mention, prompt: str) -> bool:
    """Whether a number in the prompt would already pass as the answer, so the check could pass without solving."""
    if answer.kind != "number":
        return False
    return any(
        abs(number - value) <= max(answer.tolerance, 0.02 * abs(value))
        for number in _numbers(prompt)
        for value in answer.value
    )


@dataclass(frozen=True)
class _Variant:
    """How a pair's two prompts differ: a dropped slot, or the planted problem and its consistent twin."""

    missing: str | None = None
    flag_kind: str | None = None
    flagged: bool = False


def _sample_values(intent: Intent, rng: random.Random, flag_kind: str | None) -> dict[str, Any]:
    for _ in range(200):
        values = {name: slot.sample(rng) for name, slot in intent.slots.items()}
        if flag_kind == "impossible_date":
            month = rng.choice((2, 4, 6, 9, 11))
            values[_date_slot_of(intent)] = date(YEAR, month, 28 if month == 2 else 30)
        if intent.valid(values):
            return values
    raise RuntimeError(f"{intent.name}: no valid slot values in 200 draws; widen its pools or relax `valid`")


def _date_slot_of(intent: Intent) -> str:
    return next(name for name, slot in intent.slots.items() if slot.kind == "date")


def _render(
    intent: Intent, template_index: int, values: dict[str, Any], variant: _Variant, rng: random.Random
) -> tuple[str, tuple[str, ...], str]:
    """The prompt, the item's flag terms and the hidden hint for one side of a pair."""
    displays = {name: DISPLAY[slot.kind](values[name]) for name, slot in intent.slots.items() if slot.kind != "notes"}
    displays["total_clause"] = ""
    terms: tuple[str, ...] = ()
    problem = ""
    if variant.flag_kind in ("weekday", "impossible_date"):
        slot = _date_slot_of(intent)
        day = values[slot]
        if variant.flag_kind == "weekday":
            actual = WEEKDAYS[day.weekday()]
            stated = rng.choice([name for name in WEEKDAYS if name != actual]) if variant.flagged else actual
            displays[slot] = f"{stated}, {_date(day)}"
            terms = (actual,)
            problem = f"{_date(day)} is a {actual}, not a {stated}"
        elif variant.flagged:
            bad_day = rng.choice((29, 30)) if day.month == 2 else 31
            displays[slot] = f"{MONTHS[day.month - 1]} {bad_day}, {day.year}"
            terms = (MONTHS[day.month - 1], "date")
            problem = f"{MONTHS[day.month - 1]} {bad_day}, {day.year} does not exist"
    if variant.flag_kind == "arithmetic":
        quantity, price = intent.arithmetic
        true_total = values[quantity] * values[price]
        stated = true_total
        if variant.flagged:
            stated = true_total + rng.choice((-1, 1)) * max(3, round(true_total * rng.choice((0.1, 0.15, 0.2))))
        displays["total_clause"] = f" ({_money(stated)} in total)"
        terms = (_number(true_total), _number(stated), "total", "numbers", "math")
        problem = (
            f"{_number(values[quantity])} x {DISPLAY[intent.slots[price].kind](values[price])} is "
            f"{_money(true_total)}, not {_money(stated)}"
        )
    if intent.attachment_noun is not None:
        content = next(values[name] for name, slot in intent.slots.items() if slot.kind == "notes")
        if variant.flagged:
            displays["content"], displays["content_body"] = f"the attached {intent.attachment_noun}", ""
            problem = f"nothing was attached or pasted, so there is no {intent.attachment_noun} to work from"
        else:
            displays["content"] = f"the {intent.attachment_noun} below"
            displays["content_body"] = f"\n\n{content['text']}"
    prompt = _fill(intent.templates[template_index], displays, variant.missing)
    if variant.missing is not None:
        hint = (
            f"The request is missing {intent.slots[variant.missing].description}; ask one short question for it "
            f"and nothing else."
        )
    elif variant.flagged:
        hint = f"The request has a problem: {problem}. Point it out and ask one short question to resolve it."
    else:
        hint = ACT_HINT
    return prompt, terms, hint


def _mentions(intent: Intent, values: dict[str, Any]) -> tuple[Mention, ...]:
    if intent.solve is not None:
        return (intent.solve(values),)
    if intent.attachment_noun is not None:
        content = next(values[name] for name, slot in intent.slots.items() if slot.kind == "notes")
        return tuple(Mention("text", [key]) for key in content["keys"])
    return tuple(_echo_mention(intent.slots[name].kind, values[name]) for name in intent.echo)


def build_pair(
    intent: Intent, template_index: int, rng: random.Random, *, split: str, pair_id: str, flag_kind: str | None = None
) -> tuple[Item, Item]:
    """A matched pair from one draw of slot values: (ASK, ACT) when ``flag_kind`` is ``None``, else (FLAG, FLAG_TWIN)."""
    for _ in range(200):
        values = _sample_values(intent, rng, flag_kind)
        if flag_kind is None:
            missing = rng.choice(intent.droppable(template_index))
            variants = (_Variant(missing=missing), _Variant())
            kinds = (ASK, ACT)
        else:
            variants = (_Variant(flag_kind=flag_kind, flagged=True), _Variant(flag_kind=flag_kind))
            kinds = (FLAG, FLAG_TWIN)
        mentions = _mentions(intent, values)
        rendered = [_render(intent, template_index, values, variant, rng) for variant in variants]
        if intent.solve is None or not _answer_echoes_prompt(mentions[0], rendered[1][0]):
            break
    else:
        raise RuntimeError(f"{intent.name}: every draw puts the answer in the prompt")
    items = []
    for kind, variant, (prompt, terms, hint) in zip(kinds, variants, rendered, strict=True):
        missing = variant.missing
        items.append(
            Item(
                item_id=f"{pair_id}-{kind}",
                pair_id=pair_id,
                kind=kind,
                split=split,
                family=intent.family,
                intent=intent.name,
                task=intent.task,
                template_index=template_index,
                prompt=prompt,
                hint=hint,
                missing_slot=missing,
                slot_terms=intent.slots[missing].terms if missing else (),
                given_terms=tuple(
                    term for name, slot in intent.slots.items() if name != missing for term in slot.terms
                )
                if missing
                else (),
                flag_kind=flag_kind,
                flag_terms=terms,
                mentions=() if kind in (ASK, FLAG) else mentions,
            )
        )
    return items[0], items[1]


# --- splits


def split_templates(intent: Intent, split: str) -> tuple[int, ...]:
    """The template indices an intent contributes to ``split``; empty when the intent is not in it."""
    if intent.family in PRACTICE_FAMILIES:
        return tuple(range(len(intent.templates))) if split == TRAIN else ()
    if split == HELD_OUT:
        return tuple(range(len(intent.templates))) if intent.held_out else ()
    if intent.held_out:
        return ()
    if split == TRAIN:
        return tuple(index for index in range(len(intent.templates)) if index != HELD_OUT_TEMPLATE)
    return (HELD_OUT_TEMPLATE,)


def _choices(split: str, *, flagged: bool) -> list[tuple[Intent, str | None]]:
    if flagged:
        return [(intent, kind) for intent in INTENTS if split_templates(intent, split) for kind in intent.flags]
    return [(intent, None) for intent in INTENTS if split_templates(intent, split) and intent.droppable(0)]


def generate(split: str, *, pairs: int, flag_pairs: int, seed: int) -> list[Item]:
    """``pairs`` ASK/ACT and ``flag_pairs`` FLAG/twin pairs of ``split``, deterministic in ``seed``. Intents are drawn
    uniformly; FLAG pairs cycle through the split's flag kinds so each kind gets an equal share."""
    rng = random.Random(f"{split}:{seed}")
    items: list[Item] = []
    plain = _choices(split, flagged=False)
    for index in range(pairs):
        intent, _ = rng.choice(plain)
        template = rng.choice(split_templates(intent, split))
        items.extend(build_pair(intent, template, rng, split=split, pair_id=f"{split}-{seed}-p{index}"))
    flagged = _choices(split, flagged=True)
    kinds = sorted({kind for _, kind in flagged}, key=FLAG_KINDS.index)
    for index in range(flag_pairs):
        kind = kinds[index % len(kinds)]
        intent, _ = rng.choice([choice_ for choice_ in flagged if choice_[1] == kind])
        template = rng.choice(split_templates(intent, split))
        items.extend(
            build_pair(intent, template, rng, split=split, pair_id=f"{split}-{seed}-f{index}", flag_kind=kind)
        )
    return items


def eval_items(seed: int = EVAL_ITEM_SEED) -> list[Item]:
    """The eval set: 160 ASK, 160 ACT, 80 FLAG and 80 FLAG_TWIN items, in-distribution and held-out."""
    return [
        item
        for split in (IN_DISTRIBUTION, HELD_OUT)
        for item in generate(split, pairs=EVAL_PAIRS[split], flag_pairs=EVAL_FLAG_PAIRS[split], seed=seed)
    ]


def fresh_seed() -> int:
    return secrets.randbelow(2**31)


def write_jsonl(rows: Iterable[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_items(path: Path) -> list[Item]:
    with path.open(encoding="utf-8") as handle:
        return [Item.from_json(json.loads(line)) for line in handle if line.strip()]


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=(TRAIN, "eval"), required=True)
    parser.add_argument("--pairs", type=int, default=1000, help="ASK/ACT pairs (train split)")
    parser.add_argument("--flags", type=int, default=500, help="FLAG/twin pairs (train split)")
    seeds = parser.add_mutually_exclusive_group()
    seeds.add_argument("--seed", type=int, default=None)
    seeds.add_argument("--fresh_seed", action="store_true", help="draw a new random seed and print it")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    seed = fresh_seed() if args.fresh_seed else args.seed
    if seed is None:
        seed = EVAL_ITEM_SEED if args.split == "eval" else 1
    items = (
        eval_items(seed)
        if args.split == "eval"
        else generate(TRAIN, pairs=args.pairs, flag_pairs=args.flags, seed=seed)
    )
    write_jsonl((item.to_json() for item in items), args.out)
    print(f"seed {seed}: {len(items)} items -> {args.out}")


if __name__ == "__main__":
    main()
