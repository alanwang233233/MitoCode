"""Tools for spawning, listing, and querying sub-agents.

``Agent`` creates a sub-agent and sends it a prompt, ``ListAgent`` renders the
agent tree as text, and ``QueryAgent`` reports one agent's state and last
assistant message.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Optional, Tuple

from loguru import logger as loguru_logger

from mitocode.core.tool.builtin.context import (
    ToolContext,
    clamp,
    current,
    current_agent_context,
)
from mitocode.core.tool.builtin.errors import tool_boundary

logger = loguru_logger.bind(name=__name__)

#: Longest name :func:`_derive_name` will give a sub-agent.  The name is a tree
#: label drawn by :class:`~mitocode.core.agent.agent_node.AgentNode`, not prose
#: the model reads: a model that wants the full text has the description, which
#: is kept intact and is what :func:`query_agent` shows.  Forty characters is
#: about what fits one line of the tree without pushing the rest of the row off
#: it.
MAX_NAME_CHARS = 40

#: Prefix of the generated fallback name.  Paired with the new agent's id, so
#: two sub-agents spawned with empty descriptions still have distinguishable
#: labels.
NAME_FALLBACK_PREFIX = "sub-"

#: Value of :attr:`~mitocode.core.agent.agent_state.AgentState` for a session
#: mid-turn, and the value :func:`query_agent` scans message blocks for.  The
#: block role and the state value are separate literals that happen to be the
#: same word; neither is imported, for the reason in the module docstring.
ASSISTANT_ROLE = "assistant"

#: Keys a tree snapshot may carry its children under.  ``AgentNode.to_dict()``
#: writes ``sub_agent`` while a hand-rolled snapshot may write
#: ``sub_agent_ids``; both are read so this module works against either shape
#: instead of rendering an empty child count for one of them.
CHILD_KEYS = ("sub_agent_ids", "sub_agent")

#: What every tool here answers with when no orchestrator is attached.
#:
#: A shared constant rather than three worded sentences, for the same reason
#: :mod:`~mitocode.core.tool.builtin.errors` has exactly one boundary: the
#: rendering must not be able to drift between tools.  It names the missing
#: thing, the method that supplies it, and that retrying will not help -- which
#: are the three things the model needs in order to tell a wiring mistake from
#: a request it should try again.
NO_ORCHESTRATOR = (
    "Error: no orchestrator is attached to the tool context, so agents cannot "
    "be created, listed or queried. This is a wiring problem rather than a bad "
    "request: attach one during startup with "
    "ToolContext.attach_orchestrator(orchestrator). Retrying will not help "
    "until it is attached."
)

#: What :func:`spawn_agent` answers when the caller asks for a template but no
#: catalogue is wired.  Naming the way forward matters more than naming the
#: missing object: the model can still spawn the agent it wanted, without the
#: template, which is a usable answer rather than a dead end.
NO_TEMPLATE_MANAGER = (
    "Error: no agent templates are available, because no template manager is "
    "attached to the tool context. This is a wiring problem rather than a bad "
    "request: spawn the agent again without template, or attach one during "
    "startup with ToolContext.template_manager = manager."
)


def require_orchestrator(ctx: ToolContext) -> Optional[Any]:
    """Return the orchestrator attached to *ctx*, or ``None`` if absent.

    Args:
        ctx: Tool context; ``None`` is accepted and treated as having none.

    Returns:
        The attached orchestrator, or ``None``. The result is duck-typed.
    """
    return getattr(ctx, "orchestrator", None) if ctx is not None else None


def depth_of(ctx: ToolContext, agent_id: Optional[int]) -> int:
    """Return the number of ancestors of *agent_id*.

    Stops at a root, a missing session, or a cycle (which is logged). A missing
    orchestrator or ``None`` agent id yields ``0``.

    Args:
        ctx: Tool context supplying the orchestrator.
        agent_id: Agent to measure, or ``None``.

    Returns:
        Number of ancestors found.
    """
    orchestrator = getattr(ctx, "orchestrator", None) if ctx is not None else None
    if orchestrator is None or agent_id is None:
        return 0

    depth = 0
    seen = {agent_id}
    walking = agent_id
    while True:
        session = orchestrator.get_session(walking)
        if session is None:
            return depth
        parent_id = getattr(session, "parent_id", None)
        if parent_id is None:
            return depth
        if parent_id in seen:
            # Malformed, and it should not happen: `parent_id` is written by
            # `create_session`, which only ever points a child at an existing
            # session.  Logged because a silent stop here reads like "this
            # agent is a root" and a wrong depth refusal is not something a
            # model can explain.
            logger.error(
                "Agent {} declares parent {}, which is already in its own "
                "ancestor chain {}; the parent chain is malformed and the "
                "depth of {} is reported as {}.",
                walking,
                parent_id,
                sorted(seen),
                agent_id,
                depth,
            )
            return depth
        seen.add(parent_id)
        walking = parent_id
        depth += 1


def _within_caller_subtree(orchestrator: Any, caller_id: int, agent_id: int) -> bool:
    """Return whether *agent_id* is *caller_id* or one of its descendants.

    Args:
        orchestrator: Object exposing ``get_session``.
        caller_id: Agent making the spawn.
        agent_id: Requested parent to check.

    Returns:
        True when the parent chain reaches *caller_id*. False when it ends at
        a root, an unknown session, or a cycle (which is logged).
    """
    seen = {agent_id}
    walking = agent_id
    while True:
        if walking == caller_id:
            return True
        session = orchestrator.get_session(walking)
        if session is None:
            return False
        parent_id = getattr(session, "parent_id", None)
        if parent_id is None:
            return False
        if parent_id in seen:
            logger.error(
                "Agent {} declares parent {}, which is already in its own "
                "ancestor chain {}; the parent chain is malformed and the "
                "subtree check for {} is answered as False.",
                walking,
                parent_id,
                sorted(seen),
                caller_id,
            )
            return False
        seen.add(parent_id)
        walking = parent_id


def _derive_name(description: Any, agent_id: Optional[int]) -> str:
    """Return the tree label derived from *description*.

    Uses the first line clipped to `MAX_NAME_CHARS`, falling back to
    ``sub-<agent_id>`` when there is no first line. Non-string input is treated
    as absent.

    Args:
        description: Model-supplied description text.
        agent_id: New agent's id, or ``None`` if not yet allocated.

    Returns:
        The label, or ``""`` when there is no first line and no id.
    """
    text = description.strip() if isinstance(description, str) else ""
    first_line = text.splitlines()[0].strip() if text else ""
    if first_line:
        return first_line[:MAX_NAME_CHARS]
    if agent_id is None:
        return ""
    return f"{NAME_FALLBACK_PREFIX}{agent_id}"


def _state_text(value: Any) -> str:
    """Return the ``"running"``-style state string behind *value*.

    Accepts an enum member, a bare string, or anything else, so neither this
    module nor a test double has to import
    :class:`~mitocode.core.agent.agent_state.AgentState` to answer it.

    Args:
        value: A session's ``state`` attribute, a snapshot's ``state`` entry,
            or ``None``.

    Returns:
        The enum's ``.value`` when there is one, the string itself when it
        already is one, and ``"unknown"`` otherwise.  ``"unknown"`` rather
        than an empty string because this value is rendered to the model, and
        a blank state reads like a tool that failed rather than one reporting
        something it could not identify.
    """
    candidate = getattr(value, "value", value)
    return candidate if isinstance(candidate, str) and candidate else "unknown"


def _child_ids(entry: Any) -> Sequence[Any]:
    """Return the child ids recorded in one tree-snapshot *entry*.

    Reads both keys in :data:`CHILD_KEYS` rather than one, because
    :meth:`~mitocode.core.agent.agent_node.AgentNode.to_dict` writes
    ``sub_agent`` and a snapshot built by hand elsewhere may write
    ``sub_agent_ids``.  Rendering a real agent as having no children because
    the key was spelled differently is a silent wrong answer, which is worse
    than reading two names.

    Args:
        entry: One item of ``get_tree_snapshot()``.  Anything that is not a
            mapping simply has no children.

    Returns:
        The recorded child ids, or an empty tuple when the entry carries none
        in either shape.
    """
    if not isinstance(entry, Mapping):
        return ()
    for key in CHILD_KEYS:
        value = entry.get(key)
        if isinstance(value, (list, tuple)):
            return value
    return ()


def _field(entry: Any, key: str, default: Any = "") -> Any:
    """Return ``entry[key]``, or *default* when *entry* cannot supply it.

    Args:
        entry: One item of ``get_tree_snapshot()``, expected to be a mapping.
        key: The key to read.
        default: What to return for a missing key or an entry that is not a
            mapping at all.

    Returns:
        The recorded value, or *default*.
    """
    if not isinstance(entry, Mapping):
        return default
    value = entry.get(key, default)
    return default if value is None else value


def _last_assistant_message(session: Any) -> str:
    """Return the text of the last assistant message in *session*.

    Scans ``session.messages`` backwards for the first block with role
    ``"assistant"``, skipping template-seeded blocks. Returns ``""`` when none
    exists or the message is unreadable.

    Args:
        session: Session-like object with an optional ``messages`` sequence.

    Returns:
        The last assistant message text, or ``""``.
    """
    messages = getattr(session, "messages", None)
    if not isinstance(messages, (list, tuple)):
        return ""
    for block in reversed(messages):
        if getattr(block, "role", None) != ASSISTANT_ROLE:
            continue
        if getattr(block, "from_template", False):
            continue
        text = getattr(block, "message", None)
        return text if isinstance(text, str) else ""
    return ""


def _render_snapshot(entries: Sequence[Any]) -> str:
    """Render one line per tree-snapshot entry.

    Args:
        entries: The list ``get_tree_snapshot()`` returned.

    Returns:
        A header naming how many agents there are, followed by one line each
        carrying the id, the name, the state, the parent and the number of
        children -- the five things a model needs to decide whether to spawn,
        wait, or send work somewhere.
    """
    lines = [f"{len(entries)} agent{'s' if len(entries) != 1 else ''}:"]
    for entry in entries:
        children = _child_ids(entry)
        parent = _field(entry, "parent_id", None)
        name = _field(entry, "name") or "<unnamed>"
        state = _state_text(_field(entry, "state"))
        shown_parent = "none" if parent is None else parent
        plural = "" if len(children) == 1 else "ren"
        agent_id = _field(entry, "id", "?")
        lines.append(
            f"[{agent_id}] {name} ({state}) | parent {shown_parent} | "
            f"{len(children)} child{plural}"
        )
    return "\n".join(lines)


def _resolve_template(ctx: ToolContext, name: str) -> Tuple[Optional[Any], str]:
    """Look *name* up in the context's template catalogue.

    Resolution happens here rather than in the orchestrator so that an unknown
    name can be answered with the names that *do* exist -- the same recovery the
    ``Skill`` tool offers for a misread skill name -- and so that a failed
    lookup never allocates an agent id.

    Args:
        ctx: The context carrying the duck-typed ``template_manager``.
        name: The template name the model supplied.  Matched exactly.

    Returns:
        ``(template, "")`` on success, or ``(None, error)`` where *error* is a
        complete ``"Error: ..."`` sentence: no catalogue is wired, no template
        is installed, or the name is unknown (with the catalogue listed so the
        next call can succeed).
    """
    manager = getattr(ctx, "template_manager", None)
    if manager is None:
        return None, NO_TEMPLATE_MANAGER

    template = manager.get(name)
    if template is not None:
        return template, ""

    available = [item.name for item in manager.list_templates()]
    if not available:
        return None, (
            f"Error: unknown agent template '{name}'. No agent templates are "
            f"installed, so retry without template."
        )
    return None, (
        f"Error: unknown agent template '{name}'. Available templates: "
        f"{', '.join(available)}."
    )


@tool_boundary
async def spawn_agent(
    description: str,
    prompt: str,
    parent_id: Optional[int] = None,
    template: Optional[str] = None,
) -> str:
    """Create a sub-agent, send it *prompt*, and return its id immediately.

    This is the ``Agent`` tool. The child runs in the background; use
    `query_agent` to read its result later.

    Args:
        description: What the agent is for; its first line becomes the tree
            label and the whole string is the session description.
        prompt: Task sent to the new agent as its first user message.
        parent_id: Parent agent id. ``None`` uses the calling agent, or no
            parent when there is no calling turn. When a calling turn exists,
            an explicit parent must be the caller or within its subtree; with
            no calling turn, any existing parent is accepted. The depth cap
            (`ToolContext.max_sub_agent_depth`) applies.
        template: Optional template name. Its messages seed the new session's
            history; an unknown name is refused with the available names
            listed.

    Returns:
        A sentence with the new agent's id and name, or an ``"Error: ..."``
        string on failure (missing orchestrator, unknown parent or template,
        depth cap, or orchestrator error).
    """
    caller_id, ctx = current_agent_context()
    orchestrator = require_orchestrator(ctx)
    if orchestrator is None:
        return NO_ORCHESTRATOR

    # A blank name is what a model sends when it means "no template"; refusing
    # it as an unknown name would fail a request that is already correct.
    wanted = template.strip() if isinstance(template, str) else template
    selected, error = (None, "")
    if wanted:
        selected, error = _resolve_template(ctx, wanted)
        if error:
            return error

    if parent_id is None:
        parent_id = caller_id

    if parent_id is not None:
        parent = orchestrator.get_session(parent_id)
        if parent is None:
            return (
                f"Error: no agent with id {parent_id}, so nothing can be "
                f"spawned under it. ListAgent shows the agents that exist."
            )
        if caller_id is not None and not _within_caller_subtree(
            orchestrator, caller_id, parent_id
        ):
            return (
                f"Error: agent {parent_id} is not you (agent {caller_id}) and "
                f"not inside your subtree, so you cannot spawn under it — "
                f"spawning under a shallower ancestor would step around the "
                f"nesting depth cap. Omit parent_id to spawn under yourself, "
                f"or name yourself or one of your descendants."
            )
        # Inherited, not re-created: a user who picked a model for this
        # conversation picked it for the delegated work too.  `None` here would
        # silently fall back to the orchestrator default.
        provider = getattr(parent, "provider", None)
    else:
        parent = None
        # `None` is what tells `create_session` to use its own default. Building
        # a provider here would hard-code a model this context never chose.
        provider = None

    depth = depth_of(ctx, parent_id)
    if depth >= ctx.max_sub_agent_depth:
        return (
            f"Error: refusing to spawn a sub-agent under agent {parent_id}. That "
            f"agent is already at nesting depth {depth}, and the limit is "
            f"{ctx.max_sub_agent_depth} nested Agent calls, so this would be "
            f"depth {depth + 1}. Do the work in this agent, or send it to an "
            f"existing agent instead of starting a deeper one."
        )

    # Only when one was asked for: an orchestrator that knows nothing about
    # templates must keep accepting this call unchanged.
    template_settings = {} if selected is None else {"template": selected}
    session = await orchestrator.create_session(
        name=_derive_name(description, None),
        provider=provider,
        description=description,
        parent_id=parent_id,
        **template_settings,
    )

    agent_id = getattr(session, "agent_id", None)
    if agent_id is None:
        return (
            "Error: the orchestrator created a session that carries no agent "
            "id, so the prompt could not be delivered to it."
        )

    # The fallback name needs the id, which only exists now.  Assigned before
    # the send so the tree sync that `send_message` pushes already carries it;
    # the sync `create_session` pushed showed the placeholder.
    name = _derive_name(description, agent_id)
    if getattr(session, "name", None) != name:
        try:
            session.name = name
        except AttributeError:  # pragma: no cover - a frozen session double
            logger.error(
                "Session {} would not accept the generated name '{}'; it will "
                "appear in the tree with the name it was created with.",
                agent_id,
                name,
            )

    await orchestrator.send_message(agent_id, prompt)

    under = f" under agent {parent_id}" if parent_id is not None else " at the root"
    seeded = f" with template {selected.name}" if selected is not None else ""
    return (
        f"Created agent {agent_id} ({name}){under}{seeded} and sent it the "
        f"prompt. It runs in the background: use QueryAgent({agent_id}) to ask "
        f"what it has produced."
    )


@tool_boundary
async def list_agents() -> str:
    """Render every agent and its state as text.  This is ``ListAgent``.

    Reads ``get_tree_snapshot()`` rather than walking sessions: the snapshot is
    the same pure data the TUI renders, so what the model is told and what the
    human sees cannot drift apart.

    Args:
        None.  The whole world comes from the current context.

    Returns:
        One line per agent with its id, name, state, parent and child count, or
        a sentence saying there are none.  An ``"Error: ..."`` string when no
        orchestrator is attached.
    """
    ctx = current()
    orchestrator = require_orchestrator(ctx)
    if orchestrator is None:
        return NO_ORCHESTRATOR

    entries = orchestrator.get_tree_snapshot()
    if not entries:
        return "There are no agents yet."

    if not isinstance(entries, (list, tuple)):
        return (
            f"Error: get_tree_snapshot() returned "
            f"{type(entries).__name__}; a list of agent records was expected."
        )

    return clamp(_render_snapshot(entries), ctx.max_output_chars)


@tool_boundary
async def query_agent(agent_id: int) -> str:
    """Report one agent's identity, state, and last assistant message.

    This is the ``QueryAgent`` tool.

    Args:
        agent_id: Id of the agent to report on.

    Returns:
        The agent's id, name, description, state, and last assistant message.
        Returns an ``"Error: ..."`` string for an unknown id or missing
        orchestrator.
    """
    ctx = current()
    orchestrator = require_orchestrator(ctx)
    if orchestrator is None:
        return NO_ORCHESTRATOR

    session = orchestrator.get_session(agent_id)
    if session is None:
        return (
            f"Error: no agent with id {agent_id}. ListAgent shows the agents "
            f"that currently exist."
        )

    name = getattr(session, "name", "") or "<unnamed>"
    description = getattr(session, "description", "") or ""
    lines = [
        f"Agent {agent_id} ({name}) " f"[{_state_text(getattr(session, 'state', ''))}]"
    ]
    lines.append(
        f"description: {description}" if description else "description: (none)"
    )

    message = _last_assistant_message(session)
    if message.strip():
        lines.append("last message:\n" + clamp(message, ctx.max_output_chars))
    else:
        lines.append(
            "last message: (none yet -- this agent has not produced an "
            "assistant message)"
        )

    return "\n".join(lines)
