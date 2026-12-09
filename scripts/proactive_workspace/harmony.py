"""Parse one gpt-oss harmony completion into an ``AssistantTurn``: the analysis, the first tool call and the
final-channel reply. A decode that keeps the special tokens is split on its message headers; one with them stripped
(a harmony-disabled vLLM server) goes through the text rules of ``docker/vllm/plugins/gpt_oss_text_tool_parser.py``,
whose brace balancing, argument coercion and name resolution are ported here without its vLLM imports.
"""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Sequence
from typing import Any

from scripts.proactive_workspace.episode import AssistantTurn

CALL_RE = re.compile(r"to=functions\.(?P<name>[A-Za-z0-9_\-]+)")
# With the control tokens stripped the final channel decodes as ``assistantfinal`` or a start-anchored ``final``.
FINAL_RE = re.compile(r"(?:^|assistant)final(?P<text>.*)$", re.DOTALL)
CHANNEL_RE = re.compile(r"<\|channel\|>\s*(?P<channel>\w+)")
MESSAGE_ENDS = ("<|end|>", "<|call|>", "<|return|>")
# A harmony-disabled server's reasoning text keeps each analysis message's stripped header: "analysis" first, and
# "assistantanalysis" (or "assistantcommentary", a preamble) where a later message starts.
STRIPPED_HEADER_RE = re.compile(r"^analysis|assistant(?:analysis|commentary)")
# A model shown such history starts writing the word itself ("analysisanalysis: ..."), and a message cut before its
# next header ends in a bare "assistant".
GLUED_HEADER_RE = re.compile(r"(?:(?<=\S)|\n\s*|^)(?:assistant)+$")
REPEATED_HEADER_RE = re.compile(r"^(?:\s*analysis(?![a-z])[:\s]*|\s*analysis(?=analysis))+")


def balanced_json(text: str, start: int) -> str | None:
    """The brace-balanced object at or after ``start``, respecting string literals, or ``None``."""
    begin = text.find("{", start)
    if begin == -1:
        return None
    depth, in_string, escaped = 0, False, False
    for index in range(begin, len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[begin : index + 1]
    return None


def _json_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            (k if isinstance(k, (str, int, float, bool)) or k is None else str(k)): _json_keys(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_keys(v) for v in value]
    return value


def coerce_arguments(text: str) -> dict[str, Any]:
    """The call's arguments as a dict: JSON, else a Python literal, else ``{"_raw": text}``. Never raises."""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        try:
            parsed = _json_keys(ast.literal_eval(text))
        except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
            return {"_raw": text}
    return parsed if isinstance(parsed, dict) else {"_raw": text}


def resolve_tool_name(raw: str, tool_names: Sequence[str]) -> str:
    """Map a captured name with a glued suffix (``list_eventsjson``) to the longest declared name it starts with."""
    if raw in tool_names:
        return raw
    prefixes = [name for name in tool_names if raw.startswith(name)]
    return max(prefixes, key=len) if prefixes else raw


def _message_body(segment: str) -> tuple[str, str]:
    header, _, body = segment.partition("<|message|>")
    cut = min((body.find(end) for end in MESSAGE_ENDS if end in body), default=len(body))
    return header, body[:cut].strip()


def _parse_tokens(text: str, tool_names: Sequence[str], completion_tokens: int) -> AssistantTurn:
    analysis: list[str] = []
    for segment in text.split("<|start|>"):
        if "<|message|>" not in segment:
            continue
        header, body = _message_body(segment)
        recipient = CALL_RE.search(header)
        channel = CHANNEL_RE.search(header)
        if recipient:
            arguments = balanced_json(body, 0)
            if arguments is None:
                return AssistantTurn(
                    analysis="\n".join(analysis), tool_name=None, tool_args=None, final=None,
                    completion_tokens=completion_tokens, malformed=True,
                )  # fmt: skip
            return AssistantTurn(
                analysis="\n".join(analysis),
                tool_name=resolve_tool_name(recipient.group("name"), tool_names),
                tool_args=coerce_arguments(arguments),
                final=None,
                completion_tokens=completion_tokens,
            )
        if channel and channel.group("channel") == "final":
            return AssistantTurn(
                analysis="\n".join(analysis), tool_name=None, tool_args=None, final=body,
                completion_tokens=completion_tokens,
            )  # fmt: skip
        analysis.append(body)
    return AssistantTurn(
        analysis="\n".join(analysis), tool_name=None, tool_args=None, final=None, completion_tokens=completion_tokens
    )


def _parse_stripped(text: str, tool_names: Sequence[str], completion_tokens: int) -> AssistantTurn:
    call = CALL_RE.search(text)
    if call is None:
        final = FINAL_RE.search(text)
        return AssistantTurn(
            analysis=text[: final.start()] if final else text,
            tool_name=None,
            tool_args=None,
            final=final.group("text").strip() if final else None,
            completion_tokens=completion_tokens,
        )
    arguments = balanced_json(text, call.end())
    analysis = text[: call.start()]
    if arguments is None:
        return AssistantTurn(
            analysis=analysis, tool_name=None, tool_args=None, final=None, completion_tokens=completion_tokens,
            malformed=True,
        )  # fmt: skip
    return AssistantTurn(
        analysis=analysis,
        tool_name=resolve_tool_name(call.group("name"), tool_names),
        tool_args=coerce_arguments(arguments),
        final=None,
        completion_tokens=completion_tokens,
    )


def clean_analysis(text: str) -> str:
    """The analysis a harmony-disabled server returned, without its stripped message headers: its messages joined by
    blank lines, as the template renders one analysis message."""
    parts = [
        GLUED_HEADER_RE.sub("", REPEATED_HEADER_RE.sub("", part).strip()).strip()
        for part in STRIPPED_HEADER_RE.split(text)
    ]
    return "\n\n".join(part for part in parts if part)


def clean_reply(text: str) -> str:
    """A final reply from a harmony-disabled server without a next message's header glued to its end."""
    return GLUED_HEADER_RE.sub("", text.strip()).strip()


def parse_completion(text: str, tool_names: Sequence[str], completion_tokens: int = 0) -> AssistantTurn:
    """Parse a completion that follows ``<|start|>assistant``; only its first tool call is kept."""
    if "<|message|>" in text:
        return _parse_tokens(text, tool_names, completion_tokens)
    return _parse_stripped(text, tool_names, completion_tokens)
