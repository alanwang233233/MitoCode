"""``Background`` and ``BackgroundResult`` built-in tools.

``Background`` detaches a tool call without blocking and returns a handle;
``BackgroundResult`` redeems that handle once and renders its outcome.
"""

from __future__ import annotations

import inspect
import math
import re
from typing import Any, Optional, Tuple

from loguru import logger as loguru_logger

from mitocode.core.tool.builtin.background import (
    BACKGROUND_EVENT_TEXT,
    DEFAULT_TIMEOUT_MS,
    HANDLE_PREFIX,
    UNKNOWN_HANDLE,
    BackgroundRegistry,
    BackgroundTask,
    TaskState,
)
from mitocode.core.tool.builtin.call_dsl import bind_arguments, parse_call
from mitocode.core.tool.builtin.context import (
    clamp,
    current,
    current_agent_context,
)
from mitocode.core.tool.builtin.errors import (
    MitoCodeBuiltinToolError,
    tool_boundary,
)

logger = loguru_logger.bind(name=__name__)

#: Largest ceiling :func:`background` will hand to the registry, in
#: milliseconds.  One hour: longer than any single tool call this harness
#: expects to host, short enough that a wedged call cannot pin an agent
#: session open past the working day.  The bound lives here, in the tool,
#: rather than in the registry, because this is the first place a
#: model-supplied number is believed: the registry's own fallback covers only
#: a *falsy* timeout, and a value that arrives at ``launch`` unbounded is a
#: promise this module already had one chance to bound and did not take.
MAX_TIMEOUT_MS = 3_600_000

#: The tools Background refuses to detach, by name.
#:
#: Detaching ``Background`` would mean a background task whose whole job is
#: to launch another background task -- the nesting the one-layer rule
#: exists to prevent -- and detaching ``BackgroundResult`` would hide a
#: collect behind a handle nobody waits on when the System Event already
#: delivers results.  This is a lifecycle policy about two known names, not
#: a second security allowlist: dispatch still resolves every other name
#: through the registry alone.
_BACKGROUND_MANAGEMENT_TOOLS = frozenset({"Background", "BackgroundResult"})

#: Longest fragment of an untrusted name echoed back in an error message.
#: ``parsed.tool_name`` is model-authored and unbounded, and a 50 000
#: character identifier has no business reaching the transcript whole.
_MAX_ECHO = 60

#: What :func:`background` answers when no tool manager is attached.
#:
#: A shared constant rather than an inline sentence, matching the practice of
#: ``agent_tools``: the wording must not be able to drift between call sites,
#: and the three things the model needs — what is missing, that nothing was
#: dispatched, and that retrying will not help — are exactly what it names.
NO_TOOL_MANAGER = (
    "Error: no tool manager is attached to the tool context, so Background "
    "has no registry to resolve the requested call against and nothing was "
    "dispatched. This is a wiring problem rather than a bad request: attach "
    "one during startup so ToolContext.tool_manager is set. Retrying will "
    "not help until it is attached."
)

#: Recognises one handle inside a longer piece of model-supplied text.
#: :data:`~mitocode.core.tool.builtin.background.HANDLE_PREFIX` is escaped so
#: a future prefix change cannot quietly turn this into a different pattern.
_HANDLE_PATTERN = re.compile(rf"{re.escape(HANDLE_PREFIX)}\d+")


async def _collect(registry: BackgroundRegistry, handle: str) -> BackgroundTask:
    """Redeem *handle*, falling back to the first ``bg_<n>`` token in it.

    Args:
        registry: The registry to redeem from.
        handle: Raw argument, possibly a full reply sentence.

    Returns:
        The record for the raw argument, else for the first embedded handle,
        else the unknown-handle record.
    """
    record = await registry.collect(handle)
    if not (record.state is TaskState.RUNNING and record.result == UNKNOWN_HANDLE):
        return record
    text = handle if isinstance(handle, str) else str(handle)
    match = _HANDLE_PATTERN.search(text)
    if match is None or match.group() == text:
        # "bg_42" handed back whole: the retry would be the identical
        # lookup, and the raw record is already the answer to render.
        return record
    return await registry.collect(match.group())


def _clip(text: Any) -> str:
    """Render untrusted *text* for inclusion in an error message, bounded.

    A local sibling of ``call_dsl._clip_name`` rather than a reuse of it:
    that helper is private to its module, and this one is reached with a
    model-authored tool name that may be any string at all.  Total, like the
    helpers it is modelled on: it never raises, so it stays safe inside the
    error paths that call it.

    Args:
        text: The offending value.  Anything without the string protocol
            renders as its type name instead of being measured.

    Returns:
        *text* unchanged when it is a string within :data:`_MAX_ECHO`,
        otherwise its first ``_MAX_ECHO`` characters plus a count of the
        remainder, or a ``<TypeName>`` marker for a non-string.
    """
    if not isinstance(text, str):
        return f"<{type(text).__name__}>"
    if len(text) <= _MAX_ECHO:
        return text
    return f"{text[:_MAX_ECHO]}... (+{len(text) - _MAX_ECHO} more characters)"


def _resolve_timeout(timeout: Any) -> Tuple[int, Optional[str]]:
    """Validate and normalise a model-supplied timeout ceiling.

    ``None`` and non-positive values use
    :data:`~mitocode.core.tool.builtin.background.DEFAULT_TIMEOUT_MS`;
    finite values above :data:`MAX_TIMEOUT_MS` are clamped.

    Args:
        timeout: Requested ceiling in milliseconds.

    Returns:
        ``(timeout_ms, note)`` where *note* is a prose sentence when clamped,
        else ``None``.

    Raises:
        MitoCodeBuiltinToolError: For a non-number, boolean, or non-finite
            float.
    """
    if timeout is None:
        return DEFAULT_TIMEOUT_MS, None
    if isinstance(timeout, bool):
        raise MitoCodeBuiltinToolError(
            "timeout must be a number of milliseconds; got the boolean " f"{timeout}."
        )
    if isinstance(timeout, int):
        # Every int is finite by construction, so no finiteness check here;
        # an absurd magnitude is handled by the clamp below.
        value = timeout
    elif isinstance(timeout, float):
        # `math.isfinite` on an int converts to float and overflows for very
        # large integers, which is why the finiteness check is deliberately
        # float-only and reached through this branch alone.
        if not math.isfinite(timeout):
            raise MitoCodeBuiltinToolError(
                f"timeout must be a finite number of milliseconds; got "
                f"{timeout}. An infinite ceiling would never fire, which is "
                "the hang the timeout exists to prevent. State a concrete "
                "ceiling such as timeout=300000."
            )
        value = int(timeout)
    else:
        raise MitoCodeBuiltinToolError(
            "timeout must be a number of milliseconds; got "
            f"{type(timeout).__name__}."
        )

    if value <= 0:
        # "No ceiling" is what a zero or negative value plausibly means, and
        # the default is what the registry applies to a falsy one.
        return DEFAULT_TIMEOUT_MS, None
    if value > MAX_TIMEOUT_MS:
        return MAX_TIMEOUT_MS, (
            f"The requested ceiling of {value} ms was clamped to "
            f"{MAX_TIMEOUT_MS} ms (one hour), the largest ceiling Background "
            "grants."
        )
    return value, None


@tool_boundary
async def background(call: str, timeout: int) -> str:
    """Detach ``ToolName("arg")`` as a background task and return its handle.

    Never blocks; ``timeout`` bounds the detached task. The call is validated
    and bound against the tool registry before dispatch. Detaching
    ``Background`` or ``BackgroundResult`` is refused.

    Args:
        call: One tool call in the mini-DSL, e.g. ``Bash("ls -la")``.
        timeout: Ceiling for the detached call, in milliseconds.

    Returns:
        A reply starting with the fresh ``bg_<n>`` handle and the effective
        ceiling, or an ``"Error: ..."`` string with nothing dispatched.
    """
    caller_id, ctx = current_agent_context()
    manager = ctx.tool_manager
    if manager is None:
        return NO_TOOL_MANAGER

    try:
        parsed = parse_call(call)
        if parsed.tool_name in _BACKGROUND_MANAGEMENT_TOOLS:
            return (
                f"Error: Background cannot detach '{_clip(parsed.tool_name)}': "
                "the background management tools run only in the foreground, "
                "so detaching one is refused and nothing was dispatched. "
                "Detach the real work tool directly, e.g. "
                'Background(Bash("python -m pytest test/")), or call '
                f"{_clip(parsed.tool_name)} in the foreground."
            )
        spec = manager.get_spec(parsed.tool_name)
        if spec is None:
            return (
                f"Error: unknown tool '{_clip(parsed.tool_name)}': no tool "
                "is registered under that exact name, so the call was "
                "refused and nothing was dispatched. Tool names are resolved "
                "by exact match; check the registered name and re-issue the "
                "call."
            )
        bound = bind_arguments(spec, parsed)
        timeout_ms, note = _resolve_timeout(timeout)
    except MitoCodeBuiltinToolError as exc:
        return f"Error: {exc}"

    async def _detached() -> str:
        """Run the resolved tool and render its outcome as text.

        Returns:
            The tool's return value coerced with ``str()``: the registry
            stores a string, and the runtime renders tool output with
            ``str(result)``, so the coercion happens here where the value is
            born rather than wherever it is read later.
        """
        outcome = spec.func(**bound)
        if inspect.isawaitable(outcome):
            outcome = await outcome
        return str(outcome)

    # Route the settled outcome into the caller's System Event buffer.  The
    # notifier is resolved when the task finishes (not at launch) so a
    # context whose orchestrator is attached later still delivers, and any
    # failure here degrades to the BackgroundResult fallback instead of
    # breaking the detached task.
    def _notify(record: BackgroundTask, on_delivered: Any) -> Any:
        orchestrator = ctx.orchestrator
        if orchestrator is None:
            return None
        post_event = getattr(orchestrator, "post_system_event", None)
        if not callable(post_event):
            return None
        text = BACKGROUND_EVENT_TEXT.format(
            handle=record.handle,
            state=record.state.value,
            result=clamp(record.result, ctx.max_output_chars),
        )
        try:
            return post_event(
                caller_id,
                text,
                source="background",
                on_delivered=on_delivered,
            )
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.opt(exception=exc).error(
                "Could not post System Event for background handle '{}'; "
                "the result stays collectable with BackgroundResult.",
                record.handle,
            )
            return None

    handle = ctx.background.launch(
        _detached,
        caller_id=caller_id,
        timeout=timeout_ms,
        notify=_notify if caller_id is not None else None,
    )

    if caller_id is None:
        tail = (
            "No agent turn is associated with this call, so automatic "
            "notification is unavailable; use "
            f'BackgroundResult("{handle}") to check on it and collect the '
            "result."
        )
    else:
        tail = (
            "Wait for the automatic System Event that will deliver the result "
            "here when it finishes. BackgroundResult is only a fallback; once "
            "the result has been delivered through the System Event it can no "
            "longer be claimed with BackgroundResult."
        )
    reply = (
        f"{handle}: detached '{_clip(parsed.tool_name)}' with a "
        f"{timeout_ms} ms ceiling; the call was not waited on. {tail}"
    )
    if note is not None:
        reply = f"{reply} {note}"
    return reply


@tool_boundary
async def background_result(handle: str) -> str:
    """Redeem one background handle and render its state or result.

    Does not wait; a running task is reported as running.

    Args:
        handle: The ``bg_<n>`` handle, or a reply sentence containing it.

    Returns:
        A rendering for each lifecycle state: running, done with output,
        failed with error, timed out, cancelled, already collected, or
        unknown handle.
    """
    ctx = current()
    record = await _collect(ctx.background, handle)
    state = record.state

    if state is TaskState.RUNNING:
        if record.result == UNKNOWN_HANDLE:
            body = (
                f'Error: unknown handle "{_clip(str(record.handle))}": no '
                "background task with that handle was issued, so there is "
                "nothing to collect and waiting will not change that. "
                f"Handles look like {HANDLE_PREFIX}3 and are returned by "
                "Background; re-issue the original call with Background if "
                "the handle was lost."
            )
        else:
            body = (
                f"{record.handle} is still running. BackgroundResult does "
                "not wait; ask again later."
            )
    elif state is TaskState.DONE:
        body = (
            f"{record.handle} finished successfully:\n"
            f"{clamp(record.result, ctx.max_output_chars)}"
        )
    elif state is TaskState.FAILED:
        body = (
            f"{record.handle} failed:\n" f"{clamp(record.result, ctx.max_output_chars)}"
        )
    elif state is TaskState.TIMEOUT:
        body = (
            f"{record.handle} {record.result} and produced no result. "
            "Re-issue the call with a larger timeout if it needs more time."
        )
    elif state is TaskState.CANCELLED:
        body = (
            f"{record.handle} was {record.result}; its result will not "
            "arrive. Re-issue the call if the work is still wanted."
        )
    elif state is TaskState.COLLECTED:
        if ctx.background.was_event_delivered(record.handle):
            body = (
                f"{record.handle} was already delivered through a System "
                "Event: its result was handed to you as a System Event prompt "
                "and can no longer be claimed with BackgroundResult. Asking "
                "again cannot return it. This is not an unknown handle — the "
                "task ran and its result was delivered via the event. "
                "Re-issue the original call with Background if you need the "
                "output again."
            )
        else:
            body = (
                f"{record.handle} was already collected: its result was handed "
                "over once and then dropped, so asking again cannot return it. "
                "This is not an unknown handle — the task ran and was read. "
                "Re-issue the original call with Background if you need the "
                "output again."
            )
    else:
        # A TaskState member this build predates.  Rendered rather than
        # raised so the boundary's type-name format stays reserved for
        # genuinely unexpected failures.
        body = (
            f"Error: background task {record.handle} reports the "
            f"unrecognised state '{state.value}', so there is nothing "
            "sensible to report."
        )
    return body
