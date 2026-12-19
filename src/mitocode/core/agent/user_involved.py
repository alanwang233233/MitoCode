"""User-Involved level parsing and prompt synchronization.

The ultrateam workflow reads its participation level from a
``User-Involved: <value>`` line in the system prompt.  The canonical levels
are ``Sleep``, ``None``, ``Low``, ``Medium``, ``High`` and ``All`` (matched
case-insensitively); an absent, empty or unrecognised value means ``Low``.

The helpers live in ``core.agent`` because both the CLI (``/involved``,
``build_system_prompt``, session switching) and the orchestrator (template
children inheriting the current default) need the same pure string rules.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from loguru import logger as loguru_logger

from mitocode.core.agent.agent_session import _PlainTextMessageBlock

USER_INVOLVED_LEVELS: tuple[str, ...] = (
    "Sleep",
    "None",
    "Low",
    "Medium",
    "High",
    "All",
)
"""Canonical ultrateam user-involvement levels, most autonomous to most active."""

DEFAULT_USER_INVOLVED = "Low"
"""Level used when the system prompt does not name a valid one."""

_USER_INVOLVED_LINE = re.compile(
    r"^[ \t]*user-involved[ \t]*:[ \t]*(.*?)[ \t]*\r?$", re.IGNORECASE | re.MULTILINE
)
_USER_INVOLVED_PREFIX = re.compile(r"^[ \t]*user-involved[ \t]*:", re.IGNORECASE)


def normalize_user_involved(value: Optional[str]) -> Optional[str]:
    """Return the canonical level matching *value*, or ``None``.

    Args:
        value: Candidate level, in any case, or ``None``.

    Returns:
        One of :data:`USER_INVOLVED_LEVELS`, or ``None`` when unrecognised.
    """
    if not isinstance(value, str):
        return None
    wanted = value.strip().lower()
    for level in USER_INVOLVED_LEVELS:
        if level.lower() == wanted:
            return level
    return None


def find_user_involved(prompt: str) -> Optional[str]:
    """Return the canonical level from a prompt's ``User-Involved`` line.

    Args:
        prompt: System prompt text to scan.

    Returns:
        The first valid level, or ``None`` when no line carries a recognised
        value.
    """
    if isinstance(prompt, str):
        for match in _USER_INVOLVED_LINE.finditer(prompt):
            level = normalize_user_involved(match.group(1))
            if level is not None:
                return level
    return None


def read_user_involved(prompt: str) -> str:
    """Read the effective level from a system prompt.

    Args:
        prompt: System prompt text, possibly carrying a ``User-Involved`` line.

    Returns:
        The canonical level named by the first valid line, otherwise
        :data:`DEFAULT_USER_INVOLVED`.
    """
    return find_user_involved(prompt) or DEFAULT_USER_INVOLVED


def with_user_involved(prompt: str, level: str) -> str:
    """Return *prompt* with its ``User-Involved`` line set to *level*.

    An existing line is replaced in place; extra copies are dropped.  When
    no line exists, one is appended at the end.  An unrecognised *level*
    falls back to :data:`DEFAULT_USER_INVOLVED`, matching the workflow's rule
    that an unrecognised prompt value means ``Low``.

    Args:
        prompt: System prompt text to update.
        level: Desired level, in any case.

    Returns:
        The updated prompt.
    """
    canonical = normalize_user_involved(level) or DEFAULT_USER_INVOLVED
    line = f"User-Involved: {canonical}"
    text = prompt if isinstance(prompt, str) else ""
    lines = text.splitlines(keepends=True)
    found = False
    rendered: list[str] = []
    for raw in lines:
        if _USER_INVOLVED_PREFIX.match(raw):
            if found:
                continue
            if raw.endswith("\r\n"):
                ending = "\r\n"
            elif raw.endswith("\n"):
                ending = "\n"
            else:
                ending = ""
            rendered.append(line + ending)
            found = True
            continue
        rendered.append(raw)
    if found:
        return "".join(rendered)
    newline = "\r\n" if "\r\n" in text else "\n"
    result = "".join(rendered)
    if result and not result.endswith(("\n", "\r")):
        result += newline
    return result + line + newline


def sync_session_user_involved(session: Any, level: str) -> None:
    """Rewrite one session's prompt and first system block to *level*.

    A missing ``system_prompt``/system block is filled in when the session
    exposes either attribute, so a live agent created before the prompt line
    existed still carries the current level.  Sessions that expose neither
    (bare test doubles) are left alone.

    Args:
        session: Session-like object with ``system_prompt`` and/or
            ``messages`` attributes.
        level: Desired level, in any case.
    """
    has_prompt_attr = hasattr(session, "system_prompt")
    messages = getattr(session, "messages", None)
    message_list = messages if isinstance(messages, list) else None

    system_block: Any = None
    block_message = ""
    for block in message_list or []:
        role = (
            block.get("role")
            if isinstance(block, dict)
            else getattr(block, "role", None)
        )
        if role != "system":
            continue
        system_block = block
        raw_message = (
            block.get("message")
            if isinstance(block, dict)
            else getattr(block, "message", "")
        )
        block_message = raw_message if isinstance(raw_message, str) else ""
        break

    if not has_prompt_attr and system_block is None and message_list is None:
        return

    prompt = getattr(session, "system_prompt", "")
    prompt_text = prompt if isinstance(prompt, str) else ""
    updated = with_user_involved(prompt_text or block_message, level)

    try:
        session.system_prompt = updated
    except Exception:  # pylint: disable=broad-exception-caught
        loguru_logger.debug("Could not update session system_prompt")

    if system_block is not None:
        try:
            if isinstance(system_block, dict):
                system_block["message"] = updated
            else:
                system_block.message = updated
        except Exception:  # pylint: disable=broad-exception-caught
            loguru_logger.debug("Could not update session system message block")
        return

    if message_list is not None:
        try:
            message_list.insert(0, _PlainTextMessageBlock("system", updated))
        except Exception:  # pylint: disable=broad-exception-caught
            loguru_logger.debug("Could not insert session system message block")


def sync_default_user_involved(owner: Any, level: str) -> None:
    """Update an orchestrator-like object's default prompt to *level*.

    Args:
        owner: Object exposing ``system_prompt`` or ``_system_prompt``.
        level: Desired level, in any case.
    """
    current: Optional[str] = None
    for attr in ("system_prompt", "_system_prompt"):
        value = getattr(owner, attr, None)
        if isinstance(value, str) and value:
            current = value
            break
    if current is None:
        return
    updated = with_user_involved(current, level)
    if updated == current:
        return
    setter = getattr(owner, "set_system_prompt", None)
    try:
        if callable(setter):
            setter(updated)
        elif hasattr(owner, "system_prompt"):
            owner.system_prompt = updated
        else:
            setattr(owner, "_system_prompt", updated)
    except Exception:  # pylint: disable=broad-exception-caught
        loguru_logger.debug("Could not update default system prompt")
