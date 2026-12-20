"""Replay an agent template's message blocks into a live session."""

from pathlib import Path
import re
from typing import Any, List, Mapping, Optional

from mitocode.core.agent.agent_session import (
    AgentSession,
    _PlainTextMessageBlock,
    _ToolCallMessageBlock,
    _ToolResultMessageBlock,
)
from mitocode.core.agent.template.template import AgentTemplate

#: Every placeholder a template's text blocks may carry, substituted in one
#: pass: a match is replaced by its value and the replacement is never
#: scanned again, so a workspace path containing ``{id}`` or a catalogue line
#: containing ``{workspace}`` survives the replay untouched.
_TEMPLATE_PLACEHOLDER_RE = re.compile(r"\{workspace\}|\{skills\}|\{id\}")


def apply_template(
    session: AgentSession,
    template: AgentTemplate,
    workspace: Optional[Path] = None,
    skills_catalogue: Optional[str] = None,
) -> None:
    """Seed `session` with `template`'s blocks.

    Replayed blocks are tagged `from_template = True`. If the first block is
    a system text message, it replaces the session's existing system prompt
    and system messages.

    Args:
        session: Constructed session modified in place.
        template: Validated template to replay.
        workspace: Value for `{workspace}` in text blocks; `None` leaves the
            placeholder visible.
        skills_catalogue: Value for `{skills}` in text blocks; `None` leaves
            the placeholder visible.
    """
    blocks: List[Any] = [
        _build_block(raw, workspace, session.agent_id, skills_catalogue)
        for raw in template.session_autoload
    ]
    if not blocks:
        return

    for block in blocks:
        # Kept as an attribute rather than a subclass so every reader of
        # `session.messages` keeps seeing the same three block types.  What it
        # buys: `QueryAgent` must not report a template's prepared assistant
        # turn as something the new agent produced, which is exactly what a
        # "last assistant message" scan would otherwise find before the agent
        # has run a single turn.
        block.from_template = True

    if _is_system_text(blocks[0]):
        # Replacement, not accumulation: two personas contradict each other,
        # and the template is the one that was chosen for this agent.
        session.messages = [
            block
            for block in session.messages
            if getattr(block, "role", None) != "system"
        ]
        session.system_prompt = blocks[0].message

    session.messages.extend(blocks)


def _is_system_text(block: Any) -> bool:
    """Report whether *block* is a system text message.

    Args:
        block: Any message block.

    Returns:
        ``True`` for a plain text block whose role is ``"system"``.
    """
    return isinstance(block, _PlainTextMessageBlock) and block.role == "system"


def _build_block(
    raw: Mapping[str, Any],
    workspace: Optional[Path],
    agent_id: int,
    skills_catalogue: Optional[str],
) -> Any:
    """Build an internal message block from a validated template block.

    Args:
        raw: Normalised block from `parse_template_json`.
        workspace: Value for `{workspace}`.
        agent_id: Session id for `{id}`; negative leaves it visible.
        skills_catalogue: Value for `{skills}`; `None` leaves it visible.

    Returns:
        The corresponding internal message block.

    Raises:
        ValueError: If the block kind is unsupported.
        KeyError: If a required field is missing.
    """
    kind = raw.get("kind")
    if kind == "text":
        message = _render_template_text(
            str(raw["message"]), workspace, agent_id, skills_catalogue
        )
        block = _PlainTextMessageBlock(raw["role"], message)
        block.reasoning_content = str(raw.get("reasoning_content", ""))
        return block
    if kind == "tool_call":
        call = _ToolCallMessageBlock(raw["name"], raw["id"])
        # `finish()` parses the argument string, so `parameter` is filled the
        # same way it is for a call that streamed in.
        call.arguments_string = str(raw["arguments_string"])
        call.finish()
        return call
    if kind == "tool_result":
        return _ToolResultMessageBlock(
            raw["tool_call_id"], str(raw["content"]), bool(raw.get("success", True))
        )
    raise ValueError(f"unsupported template block kind: {kind!r}")


def _render_template_text(
    message: str,
    workspace: Optional[Path],
    agent_id: int,
    skills_catalogue: Optional[str],
) -> str:
    """Fill a template text block's placeholders in one pass.

    Args:
        message: The block's authored text.
        workspace: Value for ``{workspace}``, or ``None`` to leave it.
        agent_id: Value for ``{id}``; negative leaves it.
        skills_catalogue: Value for ``{skills}``, or ``None`` to leave it.

    Returns:
        *message* with each known placeholder replaced by its value where a
        value exists.  One alternation pass, never sequential replaces: a
        replacement is not rescanned, so a workspace path that literally
        contains ``{id}`` or ``{skills}`` comes through unchanged, and only a
        placeholder the author wrote is ever touched.
    """
    if not _TEMPLATE_PLACEHOLDER_RE.search(message):
        return message

    def _replace(match: "re.Match[str]") -> str:
        slot = match.group()
        if slot == "{workspace}":
            return str(workspace) if workspace is not None else slot
        if slot == "{skills}":
            return skills_catalogue if skills_catalogue is not None else slot
        return str(agent_id) if agent_id is not None and agent_id >= 0 else slot

    return _TEMPLATE_PLACEHOLDER_RE.sub(_replace, message)
