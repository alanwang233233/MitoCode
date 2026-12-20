"""Delivery safety gate for background notifications.

Decides whether an agent session is positively safe to receive a notification
prompt, using an allow-list of recognised non-running states.
"""

from __future__ import annotations

from typing import Any, FrozenSet, Optional, Tuple

from loguru import logger as loguru_logger

logger = loguru_logger.bind(name=__name__)

#: Value of :attr:`mitocode.core.agent.agent_state.AgentState.RUNNING`, spelled
#: out here so this module never has to import the agent package to reason about
#: it.  **It is a duplicated literal that nothing in this repository checks.**
#: The package dependency is one-way — ``agent_session`` imports
#: ``tool_manager``, so the tool package may not import the agent package at
#: runtime — and ``TYPE_CHECKING`` cannot help, because the value is needed at
#: runtime.
#:
#: It is no longer the value compared against; :data:`DELIVERABLE_STATE_VALUES`
#: is.  It stays because it is the anchor a reader lands on when changing
#: ``AgentState``, and :func:`park_reason` re-checks it as a guard against a
#: future edit that adds the running value to the deliverable set.
#:
#: **If it drifts, the failure is a stalled notification, not a killed turn.**
#: Rename the member or change its value and the deliverable set keeps matching
#: the old strings, so an idle caller still receives its notification; a
#: *running* caller, whose new value is not on the set, has its notification
#: parked instead of delivered — and that park is logged rather than silent.
#: Nothing is destroyed: the result stays collectable.  Anything that changes
#: ``AgentState`` must update :data:`DELIVERABLE_STATE_VALUES`; a test is the
#: right home for that check and none exists yet.
RUNNING_STATE_VALUE = "running"

#: Every state value this build knows it can safely deliver into: each
#: :attr:`~mitocode.core.agent.agent_state.AgentState` value other than the
#: running one.  ``idle`` and ``finished`` are obvious; ``cancelled`` and
#: ``error`` are here because they are *identifiable and safe* —
#: ``send_message`` only cancels a session that is running, so neither can lose
#: a turn.  Parking them would mean a caller that ended in either state never
#: hears about the background task it launched, which is a permanent silent
#: non-delivery for a case this module can read perfectly well.
#:
#: This is an allow-list on purpose, and that is what keeps the gate
#: fail-closed: delivery happens on a value this build recognises, never on a
#: value merely *not equal to* :data:`RUNNING_STATE_VALUE`.  Drift therefore
#: stops delivery instead of starting it — the dangerous direction is the one
#: the rule is built to block.
DELIVERABLE_STATE_VALUES: FrozenSet[str] = frozenset(
    {"idle", "finished", "cancelled", "error"}
)

#: Park reason: the caller is mid-turn.  Expected on every completion of a task
#: the caller is still waiting on, so it is never logged — it is the whole
#: ordinary path, not an anomaly.
PARKED_RUNNING = "the caller is running"

#: Park reason: the caller's state could not be identified at all — an
#: unfamiliar string, a ``state`` attribute that is missing or not a string, or
#: no session object.  **This should never happen in normal operation**, which
#: is exactly why it is logged: a bare ``AgentState`` rename turns every
#: notification into a silent stall, and silence is what hides the drift.
PARKED_UNKNOWN_STATE = "the caller state could not be identified"

#: Park reason: ``get_session`` returned nothing for the caller.  Expected
#: while a session is being torn down, and cheap to re-check on the next
#: dispatch, so it is not logged.
PARKED_NO_SESSION = "the caller has no session"

#: Longest fragment of an unrecognised state value echoed into the drift log.
#: The value originates in our own enum rather than in a model response or a
#: socket, so it is not untrusted input — but :func:`_state_value` will hand
#: back *any* string a malformed session object carries, and a log line is the
#: last place that should be able to grow without bound.  Truncated, and shown
#: through :func:`repr` so a value containing quotes or newlines cannot forge
#: extra log lines.
_MAX_STATE_VALUE_CHARS = 60


def park_reason(session: Any) -> Optional[Tuple[str, str]]:
    """Return why *session* cannot receive a notification, or ``None``.

    Delivery is allowed only for recognisable states in
    :data:`DELIVERABLE_STATE_VALUES`.

    Args:
        session: A session object, test double, or ``None``.

    Returns:
        ``None`` if deliverable, else ``(reason, state_value)`` with
        *state_value* the raw state string or ``""``.
    """
    if session is None:
        return (PARKED_NO_SESSION, "")
    value = _state_value(getattr(session, "state", None))
    if value == RUNNING_STATE_VALUE:
        return (PARKED_RUNNING, value)
    if value in DELIVERABLE_STATE_VALUES:
        return None
    # Guard, not redundancy: if a future edit adds the running value to the
    # deliverable set, every caller below that line starts having its turn
    # killed, and the set alone would not object.  Cheap enough to check on
    # every delivery, and it names the constant it is protecting.
    return (PARKED_UNKNOWN_STATE, value)


def log_unrecognised_state(handle: str, value: str) -> None:
    """Log a parked notification caused by an unrecognised caller state.

    Args:
        handle: The background handle whose notification was parked.
        value: Raw state value read off the session, possibly empty.
    """
    shown = value if value else "<missing, not a string, or not an enum>"
    # Bounded before it is formatted, not after: `_state_value` passes through
    # any string a session carries, and this value is expected to come from our
    # own enum but is not guaranteed to.
    if len(shown) > _MAX_STATE_VALUE_CHARS:
        shown = shown[:_MAX_STATE_VALUE_CHARS] + "... (truncated)"
    logger.error(
        "Parking the notification for background handle '{}': its caller's "
        "state is {}. Recognised and deliverable states are [{}]. This is "
        "drift, not a busy agent -- AgentState in "
        "mitocode.core.agent.agent_state and DELIVERABLE_STATE_VALUES in "
        "mitocode.core.tool.builtin.delivery_gate have diverged, or the session "
        "object is malformed. The notification is parked rather than lost: it "
        "is delivered on the first dispatch after the value is recognised, and "
        "the result stays collectable.",
        handle,
        repr(shown),
        ", ".join(sorted(DELIVERABLE_STATE_VALUES)),
    )


def _state_value(state: Any) -> str:
    """Return the string value behind an enum member, string, or other state.

    Args:
        state: A session's ``state`` attribute, or ``None``.

    Returns:
        The enum's ``.value``, the string itself, or ``""`` when unidentifiable.
    """
    value = getattr(state, "value", state)
    return value if isinstance(value, str) else ""
