"""Detached background execution of tool calls.

BackgroundRegistry schedules async work under a timeout ceiling, tracks task
state, and delivers each result once via collection or notification.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, replace
from enum import Enum
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    FrozenSet,
    List,
    Optional,
    Set,
    TYPE_CHECKING,
)

from loguru import logger as loguru_logger

from mitocode.core.tool.builtin.delivery_gate import (
    PARKED_UNKNOWN_STATE,
    log_unrecognised_state,
    park_reason,
)
from mitocode.core.tool.builtin.errors import (
    MitoCodeBuiltinToolError,
    safe_exception_message,
)

if TYPE_CHECKING:
    # Type annotation only.  `context.py` imports this module at module level,
    # so importing it back at runtime would be a cycle; see the module
    # docstring.  Nothing in this file calls into the context.
    from mitocode.core.tool.builtin.context import ToolContext

logger = loguru_logger.bind(name=__name__)

#: Shape of the callable :meth:`BackgroundRegistry.launch` is given.  A
#: *factory*, not a coroutine: a coroutine object is created at call time and
#: would hold its frame — and therefore its arguments — even if the launch is
#: never scheduled.  A factory defers all of that to the moment the task runs.
CoroFactory = Callable[[], Awaitable[Any]]

#: ``result`` handed back for a handle this registry never issued.
UNKNOWN_HANDLE = "unknown handle"

#: How many times a single handle's notification may fail to send before it is
#: retired from notification entirely.  Bounded because an orchestrator that
#: answers ``get_session`` but always raises from ``send_message`` would
#: otherwise produce an unbounded retry loop and an unbounded stream of log
#: lines.  Five is deliberately generous: transient causes (a session mid
#: teardown, a loop briefly busy) clear within a couple of dispatches, so the
#: cap only fires against a sink that is genuinely broken.
MAX_DELIVERY_ATTEMPTS = 5

#: Prefix of a generated handle; the counter starts at 1 so the first handle a
#: registry issues is ``bg_1`` rather than a zero that reads like a
#: placeholder.
HANDLE_PREFIX = "bg_"

#: Ceiling applied when a caller passes ``None`` or a non-positive timeout.
#: Five minutes: long enough for a test suite, short enough that a wedged
#: subprocess does not pin a session open for the rest of the day.
DEFAULT_TIMEOUT_MS = 300_000

#: Recorded when a task is cancelled from outside.  Distinct from a failure so
#: the model is not told something went wrong with the work when in fact the
#: work was deliberately stopped.
CANCELLED_TEXT = "cancelled before it finished"

#: Template for the timeout outcome.  Names the handle and the ceiling, because
#: "timed out" without them tells the model nothing it can act on.
TIMEOUT_TEXT = "timed out after {timeout} ms"

#: Template for the notification body handed to ``send_message`` by the
#: legacy manual dispatch path.
NOTIFICATION_TEXT = "Background task {handle} finished ({state}):\n{result}"

#: Prompt delivered through the owning agent's System Event buffer when a
#: detached call settles.  It carries the outcome and the usage rule the model
#: must follow: prefer waiting for the event, treat ``BackgroundResult`` as a
#: fallback only, and do not try to collect a result that already arrived by
#: event because it is no longer claimable.
BACKGROUND_EVENT_TEXT = (
    "Background task {handle} finished ({state}):\n{result}\n\n"
    "This result was delivered through a System Event. Prefer waiting for the "
    "System Event; BackgroundResult is only a fallback. Once a result has been "
    "delivered through a System Event it can no longer be claimed with "
    "BackgroundResult."
)


class TaskState(Enum):
    """Lifecycle state of one detached call.

    ``RUNNING`` is the only non-terminal member.
    """

    #: The task is live.  ``result`` is empty, except for the unknown-handle
    #: case where it carries :data:`UNKNOWN_HANDLE`.
    RUNNING = "running"

    #: The coroutine returned; ``result`` is its rendered return value.
    DONE = "done"

    #: The coroutine raised an ordinary ``Exception``; ``result`` is the
    #: rendered ``"<Type>: <message>"`` pair, never the exception object.
    FAILED = "failed"

    #: The ceiling fired and the inner work was asked to stop.  Guaranteed:
    #: the deadline future completed, and any value the inner produced anyway
    #: was discarded.  **Not** guaranteed: that the inner work actually
    #: stopped.  A coroutine that suppresses ``CancelledError`` or that awaits
    #: inside ``asyncio.shield`` keeps running past this point, and this state
    #: is recorded anyway — a late failure is logged, never promoted to a
    #: result.  Recorded instead of a fabricated ``DONE``, which is the whole
    #: point: exceeding the ceiling is a fact about the call, whatever the
    #: callee does with its cancellation.
    TIMEOUT = "timeout"

    #: The task was cancelled from outside — ``cancel_all``, shutdown, a
    #: caller changing its mind — and the wrapper re-raised the signal rather
    #: than absorbing it.  Never reported as success.
    CANCELLED = "cancelled"

    #: The result was handed to somebody (via ``collect``) and has been
    #: dropped.  Reaching this state means "ask again and you will get
    #: nothing", which is not the same as an unknown handle.
    COLLECTED = "collected"


#: States a task can no longer leave.  ``pending_notifications`` walks this
#: rather than testing ``state is not RUNNING`` so that adding a member of
#: :class:`TaskState` is a decision that has to be made twice rather than
#: silently included by omission.
TERMINAL_STATES: FrozenSet[TaskState] = frozenset(
    {
        TaskState.DONE,
        TaskState.FAILED,
        TaskState.TIMEOUT,
        TaskState.CANCELLED,
    }
)


@dataclass
class BackgroundTask:
    """Snapshot of one detached call.

    Attributes:
        handle: The ``bg_<n>`` handle string.
        state: Current lifecycle state.
        result: Rendered outcome; emptied once collected or delivered.
        caller_id: Id of the agent that launched the call, or ``None`` when it
            has no owning turn and cannot be notified.
        timeout: Requested ceiling in milliseconds.
    """

    handle: str
    state: TaskState
    result: str
    caller_id: Optional[int]
    timeout: int


#: Callable supplied at launch to route a settled task into the caller's
#: System Event buffer.  It receives a snapshot of the terminal record and an
#: ``on_delivered`` callback to invoke once the event actually reaches the
#: conversation.  Returning ``None`` means no event was queued; any other
#: value is treated as a cancellation token with an optional ``cancel()``.
EventNotifier = Callable[[BackgroundTask, Callable[[], None]], Any]


class BackgroundRegistry:
    """Tracks detached tool calls and the notifications they still owe.

    One instance per :class:`~mitocode.core.tool.builtin.context.ToolContext`,
    constructed by the context's ``default_factory`` so two contexts cannot
    share a registry and leak each other's handles into a notification.

    The class is not thread-safe, and does not need to be: every entry point is
    reached from inside an agent turn, which is running on the event loop
    thread.  The mutable state here is guarded by that fact rather than by a
    lock.
    """

    def __init__(self) -> None:
        """Create an empty registry whose first handle is ``bg_1``."""
        # handle -> record.  Ordered by launch, which is what makes
        # `pending_notifications` deterministic.
        self._records: Dict[str, BackgroundTask] = {}
        # handle -> the single task created for it.  Kept apart from the
        # record because the record is handed to callers as a copy and must
        # not carry a live task with it.
        self._tasks: Dict[str, "asyncio.Task[None]"] = {}
        # handle -> the task running the *work* itself.  The wrapper in
        # `_tasks` can finish while the work it started keeps running -- a
        # callee that suppresses its own cancellation, or one that awaits
        # inside `asyncio.shield`.  Tracking the work separately is what
        # lets `has_active_tasks` report the truth and `stop_all` wait for
        # it, instead of returning while it is still writing the workspace.
        self._inner: Dict[str, "asyncio.Future[Any]"] = {}
        # Handles whose notification has been claimed.  Separate from the
        # record's state: a delivered task is still DONE and still collectable,
        # it just has nothing left to announce.
        self._delivered: Set[str] = set()
        # Handles given up on after MAX_DELIVERY_ATTEMPTS failed sends.  Kept
        # apart from `_delivered` so `mark_delivered` can be told "this was
        # announced" from "this was retired" -- the difference decides whether
        # the stored result is cleared or preserved for a later `collect`.
        self._abandoned: Set[str] = set()
        # handle -> how many delivery attempts have failed.  Survives a
        # successful delivery so a handle that flaps does not reset its budget.
        self._attempts: Dict[str, int] = {}
        # --- System Event delivery (per-launch notifier) -------------------
        # handle -> notifier callback supplied by the Background tool.  A
        # registry launched directly without one keeps the legacy manual
        # dispatch_pending behaviour untouched.
        self._notifiers: Dict[str, EventNotifier] = {}
        # Handles for which an event was successfully queued or delivered.
        # Excluded from pending_notifications so legacy dispatch cannot send
        # the same completion twice.
        self._event_announced: Set[str] = set()
        # Handles whose notifier has already been invoked.  Separate from
        # `_event_announced` so a notifier that returns None (no event queued)
        # is still attempted at most once and legacy dispatch stays available.
        self._event_attempted: Set[str] = set()
        # Handles whose result was actually injected into a conversation via
        # their System Event.  These are spent: BackgroundResult must refuse
        # them with a distinct "delivered via System Event" message.
        self._event_delivered: Set[str] = set()
        # handle -> cancellation token (the SystemEvent) for an event that is
        # queued but not yet injected.  collect() cancels it before spending
        # the result through the fallback path.
        self._event_tokens: Dict[str, Any] = {}
        self._counter = 0

    def launch(
        self,
        coro_factory: CoroFactory,
        *,
        caller_id: Optional[int],
        timeout: int,
        notify: Optional[EventNotifier] = None,
    ) -> str:
        """Schedule *coro_factory* as a detached task and return its handle.

        Args:
            coro_factory: Zero-argument callable returning the awaitable to run.
            caller_id: Owning agent id, or ``None`` for an unnotified task.
            timeout: Ceiling in milliseconds; non-positive or ``None`` falls
                back to :data:`DEFAULT_TIMEOUT_MS`.
            notify: Optional System Event sink invoked once on a terminal
                state; receives a record snapshot and an ``on_delivered``
                callback, and returns a cancellation token or ``None``.

        Returns:
            The fresh handle (``bg_1`` for the first launch).

        Raises:
            MitoCodeBuiltinToolError: When no event loop is running.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError as exc:
            raise MitoCodeBuiltinToolError(
                "BackgroundRegistry.launch() was called outside a running "
                "event loop; a built-in tool body is always inside one."
            ) from exc

        self._counter += 1
        handle = f"{HANDLE_PREFIX}{self._counter}"
        record = BackgroundTask(
            handle=handle,
            state=TaskState.RUNNING,
            result="",
            caller_id=caller_id,
            timeout=timeout if timeout else DEFAULT_TIMEOUT_MS,
        )
        self._records[handle] = record
        if notify is not None and caller_id is not None:
            self._notifiers[handle] = notify
        # The single task.  Never re-wrapped: see the module docstring on why
        # a second wait_for around a task orphans it.
        task = loop.create_task(
            self._run(record, coro_factory), name=f"mitocode-background-{handle}"
        )
        self._tasks[handle] = task
        # Safety net, not the main path: `_run` settles the record itself, and
        # it does so *before* the task is marked done.  This callback only
        # matters for a task cancelled before its first line ran, where the
        # coroutine body never got the chance to record anything.
        task.add_done_callback(
            lambda finished, key=handle: self._on_done(key, finished)
        )
        return handle

    async def collect(self, handle: str) -> BackgroundTask:
        """Redeem *handle* and return a snapshot of its state.

        Does not wait. The result is spent on the first terminal collection.

        Args:
            handle: The ``bg_<n>`` handle returned by :meth:`launch`.

        Returns:
            A copy of the record: ``DONE``/``FAILED``/``TIMEOUT``/``CANCELLED``
            with the result the first time, ``COLLECTED`` with an empty result
            after it is taken, or ``RUNNING`` with :data:`UNKNOWN_HANDLE` for
            an unissued handle.
        """
        record = self._records.get(handle)
        if record is None:
            # Never issued.  RUNNING plus the marker, so this cannot be
            # confused with a spent handle: the model has to re-issue the
            # call rather than wait for something that will never land.
            return BackgroundTask(
                handle=handle,
                state=TaskState.RUNNING,
                result=UNKNOWN_HANDLE,
                caller_id=None,
                timeout=0,
            )
        if record.state is TaskState.COLLECTED:
            return replace(record)
        task = self._tasks.get(handle)
        if task is None or not task.done():
            return replace(record)
        # Done, but the done-callback may not have run yet: callbacks are
        # scheduled with call_soon, not executed inline.  Settling here makes
        # the answer independent of callback timing.
        self._settle(handle, task)
        if record.state is TaskState.RUNNING:
            return replace(record)
        outcome = replace(record)
        # A result claimed through the fallback path makes any still-buffered
        # System Event about it stale: cancel it so the model is not handed
        # the same outcome twice.  The token is the SystemEvent itself, whose
        # cancel() is a no-op if it already reached the conversation.
        token = self._event_tokens.pop(handle, None)
        if token is not None:
            cancel = getattr(token, "cancel", None)
            if callable(cancel):
                cancel()
        # Spent.  Clearing the text is what makes a second call answer
        # COLLECTED rather than repeating an answer the model already has.
        record.state = TaskState.COLLECTED
        record.result = ""
        return outcome

    def pending_notifications(self) -> List[BackgroundTask]:
        """Return finished tasks whose notification has not been delivered.

        Returns:
            Copies of every record in a terminal state that has not been
            claimed by :meth:`mark_delivered`, retired by :meth:`_abandon`,
            announced through a System Event notifier, or whose result has
            not been spent through :meth:`collect` — a collected task has
            already told the model, so announcing it again would be noise.
            Ordered by launch.
        """
        pending: List[BackgroundTask] = []
        for record in self._records.values():
            if record.state not in TERMINAL_STATES:
                continue
            if (
                record.handle in self._delivered
                or record.handle in self._abandoned
                or record.handle in self._event_announced
            ):
                continue
            pending.append(replace(record))
        return pending

    def was_event_delivered(self, handle: str) -> bool:
        """Return whether *handle*'s result was injected through a System Event.

        A result delivered by event is spent just like one collected through
        :meth:`collect`, but the two are distinguished so ``BackgroundResult``
        can tell the model *why* it cannot claim the result again.

        Args:
            handle: The background handle to check.

        Returns:
            ``True`` only after the event carrying this handle's outcome was
            actually injected into the agent's conversation.
        """
        return handle in self._event_delivered

    def _announce(self, record: BackgroundTask) -> None:
        """Offer a terminal record to its System Event notifier at most once.

        Idempotent. A notifier that raises or returns ``None`` leaves the
        record collectable and visible to legacy dispatch.

        Args:
            record: The terminal record to announce.
        """
        handle = record.handle
        notifier = self._notifiers.get(handle)
        if notifier is None or handle in self._event_attempted:
            return
        if record.state not in TERMINAL_STATES:
            return
        self._event_attempted.add(handle)

        def _on_delivered() -> None:
            self._mark_event_delivered(handle)

        try:
            token = notifier(replace(record), _on_delivered)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            logger.opt(exception=exc).error(
                "System Event notification for background handle '{}' failed; "
                "the result stays collectable with BackgroundResult.",
                handle,
            )
            return
        if token is None:
            return
        self._event_announced.add(handle)
        if handle not in self._event_delivered:
            self._event_tokens[handle] = token

    def _mark_event_delivered(self, handle: str) -> None:
        """Spend a record after its System Event entered the conversation.

        Only a terminal record transitions: a callback arriving after the
        result was already collected (or after the record was cancelled and
        collected) is stale and must not relabel the spent reason.

        Args:
            handle: The background handle whose event was injected.
        """
        record = self._records.get(handle)
        if record is None or record.state not in TERMINAL_STATES:
            return
        self._event_tokens.pop(handle, None)
        self._event_delivered.add(handle)
        record.state = TaskState.COLLECTED
        record.result = ""

    def mark_delivered(self, handle: str) -> None:
        """Record that *handle*'s notification has been sent.

        Idempotent, and a no-op for a handle this registry never issued — a
        late or duplicated call must not raise in a delivery path.

        Args:
            handle: The handle whose notification was delivered.
        """
        self._delivered.add(handle)
        record = self._records.get(handle)
        if record is not None:
            # The text has been read out; keeping it would only pin memory for
            # as long as the registry lives.
            record.result = ""

    async def dispatch_pending(self, ctx: "ToolContext") -> List[str]:
        """Deliver owed notifications whose callers are safe to message.

        Must be awaited. Caller sessions are read live; callers that are
        missing, running, or in an unrecognised state are parked and retried
        on the next dispatch. Unrecognised states are logged.

        Args:
            ctx: Context supplying the orchestrator.

        Returns:
            Handles delivered, in launch order. Failed sends are retried up to
            :data:`MAX_DELIVERY_ATTEMPTS`; after that only notification stops.
        """
        delivered: List[str] = []
        for record in self.pending_notifications():
            caller_id = record.caller_id
            if caller_id is None or ctx is None or ctx.orchestrator is None:
                continue
            # Read live, every iteration: the session and its state are fetched
            # here and not cached, so a caller that finished since the task
            # launched is seen as finished.  Nothing to invalidate.
            session = ctx.orchestrator.get_session(caller_id)
            parked = park_reason(session)
            if parked is not None:
                if parked[0] == PARKED_UNKNOWN_STATE:
                    # The only park that is an anomaly rather than the
                    # ordinary "not yet" case.  Logged so enum drift is
                    # visible; the other two are expected and stay silent.
                    log_unrecognised_state(record.handle, parked[1])
                # Parked, not dropped: the registry cannot tell "removed for
                # now" from "removed for good", and a stale notification is
                # cheaper than a lost one.
                continue
            text = NOTIFICATION_TEXT.format(
                handle=record.handle, state=record.state.value, result=record.result
            )
            self._delivered.add(record.handle)
            try:
                await ctx.orchestrator.send_message(caller_id, text)
            except asyncio.CancelledError:
                # `dispatch_pending` itself was cancelled while awaiting the
                # send — teardown, a user interrupt.  CancelledError is a
                # BaseException, so the `except Exception` below never sees it;
                # without this clause the claim taken above would survive it and
                # the handle would never be pending again.  Re-raised, never
                # absorbed: the cancellation is the caller's to act on, and
                # swallowing it would make an interrupted turn look completed.
                self._delivered.discard(record.handle)
                raise
            except Exception as exc:  # pylint: disable=broad-exception-caught
                # A failed delivery must not become a failed dispatch call:
                # this runs on an agent's turn, and an exception here would
                # take that turn down over a notification.
                self._delivered.discard(record.handle)
                if self._count_attempt(record.handle) >= MAX_DELIVERY_ATTEMPTS:
                    self._abandon(record.handle)
                    continue
                logger.opt(exception=exc).error(
                    "Delivery of background notification for handle '{}' "
                    "failed; it stays pending and will be retried.",
                    record.handle,
                )
                continue
            self.mark_delivered(record.handle)
            delivered.append(record.handle)
        return delivered

    def _count_attempt(self, handle: str) -> int:
        """Record one delivery failure against *handle* and return the total.

        Args:
            handle: The handle whose delivery just failed.

        Returns:
            How many times delivery has now failed for this handle, counting
            the failure that just happened.
        """
        attempts = self._attempts.get(handle, 0) + 1
        self._attempts[handle] = attempts
        return attempts

    def _abandon(self, handle: str) -> None:
        """Stop notifying about *handle* after too many failed sends.

        Retires the handle from notification only.  The record itself stays
        in :attr:`_records` with its state and result intact, so an agent that
        still holds the handle can ``collect`` the outcome; what is given up is
        the automatic announcement, which is the part that cannot succeed.

        Args:
            handle: The handle to retire.
        """
        self._abandoned.add(handle)
        self._delivered.add(handle)
        logger.error(
            "Giving up on delivering the background notification for handle "
            "'{}' after {} failed attempts. The result is not discarded: "
            "collect('{}') still returns it.",
            handle,
            MAX_DELIVERY_ATTEMPTS,
            handle,
        )

    def cancel_all(self) -> None:
        """Request cancellation of every running task and mark it cancelled.

        Synchronous: state is updated immediately, though the tasks unwind
        asynchronously. Terminal tasks are left unchanged.
        """
        for handle, record in list(self._records.items()):
            if record.state is not TaskState.RUNNING:
                continue
            record.state = TaskState.CANCELLED
            record.result = CANCELLED_TEXT
            task = self._tasks.get(handle)
            if task is not None and not task.done():
                task.cancel()

    def has_active_tasks(self) -> bool:
        """Return whether any detached call is still running.

        The *work* counts as running even when its wrapper has already
        settled: a callee that suppresses its own cancellation, or one that
        awaits inside ``asyncio.shield``, keeps going after the wrapper is
        done.  Reporting "idle" then would let a session switch happen
        underneath that work, which can still write the workspace afterwards.

        Returns:
            ``True`` while at least one launched task or its work has not
            finished.
        """
        return any(not task.done() for task in self._tasks.values()) or any(
            not inner.done() for inner in self._inner.values()
        )

    async def stop_all(self) -> None:
        """Cancel all running detached calls and await their completion."""
        self.cancel_all()
        running = [task for task in self._tasks.values() if not task.done()]
        inner_work = [inner for inner in self._inner.values() if not inner.done()]
        if running or inner_work:
            await asyncio.gather(*running, *inner_work, return_exceptions=True)

    async def _run(self, record: BackgroundTask, coro_factory: CoroFactory) -> None:
        """Run *coro_factory* under its ceiling and settle *record*.

        The deadline races the work in a sibling task; exceeding it records
        ``TIMEOUT`` regardless of what the work later produces. Cancellation
        is recorded and re-raised.

        Args:
            record: The record to settle in place.
            coro_factory: The factory handed to :meth:`launch`.
        """
        inner = asyncio.ensure_future(coro_factory())
        # Register the work itself so the registry can tell that it is still
        # running even after this wrapper has settled, and so `stop_all` can
        # wait for it instead of returning while it is still going.
        self._inner[record.handle] = inner
        expired = False

        async def _expire() -> None:
            """Arm the ceiling: record that it fired, then stop the work."""
            nonlocal expired
            await asyncio.sleep(_seconds(record.timeout))
            expired = True
            # Requested, not guaranteed.  A callee that suppresses its own
            # cancellation keeps going; TIMEOUT is recorded regardless.
            inner.cancel()

        deadline = asyncio.ensure_future(_expire())

        def _drain(survived: "asyncio.Future[Any]") -> None:
            """Consume a late outcome from work that outlived its ceiling.

            ``shield``, or a bare ``except asyncio.CancelledError`` in the tool,
            lets the inner future outlive this coroutine.  If it then raises,
            nobody is left to retrieve the exception and asyncio answers that
            with a "Task exception was never retrieved" line on stderr that
            nothing here asked for.  Retrieving it here also gets it into the
            log, where an operator can actually see it.

            Args:
                survived: The finished inner future.
            """
            if survived.cancelled():
                return
            error = survived.exception()
            if error is None:
                return
            if record.state is TaskState.RUNNING:
                # `_run` has not settled yet; it reads the same exception.
                return
            logger.opt(exception=error).error(
                "Background task '{}' exceeded its {} ms ceiling and the work "
                "it could not stop then raised anyway: {}: {}",
                record.handle,
                record.timeout,
                type(error).__name__,
                safe_exception_message(error),
            )

        inner.add_done_callback(_drain)
        try:
            await asyncio.wait({inner, deadline}, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            # The wrapper itself was cancelled — `cancel_all`, shutdown, the
            # interpreter going away.  Recorded, the inner work asked to stop,
            # then re-raised on purpose.  Returning normally here would leave
            # the task looking like it completed successfully with a None
            # result — the exact bug class `errors.py` documents for the tool
            # boundary, and the reason that module keeps CancelledError out of
            # its `except Exception`.
            record.state = TaskState.CANCELLED
            record.result = CANCELLED_TEXT
            inner.cancel()
            raise
        finally:
            if not deadline.done():
                # The work won the race; disarm the ceiling so it cannot fire
                # afterwards and cancel an already-finished task.
                deadline.cancel()

        if expired:
            # The ceiling fired, so TIMEOUT wins over anything the inner
            # produced — including a value it returned after suppressing the
            # cancellation it was just handed.
            record.state = TaskState.TIMEOUT
            record.result = TIMEOUT_TEXT.format(timeout=record.timeout)
            self._announce(record)
            inner.cancel()
            return

        if inner.cancelled():
            record.state = TaskState.CANCELLED
            record.result = CANCELLED_TEXT
            return

        error = inner.exception()
        if error is not None:
            # Read off the inner future rather than caught from an `except`,
            # which is what keeps a tool's own TimeoutError on the FAILED
            # side of the ledger on every supported interpreter.
            message = safe_exception_message(error)
            record.state = TaskState.FAILED
            record.result = f"Error: {type(error).__name__}: {message}"
            logger.opt(exception=error).error(
                "Background task '{}' raised; it is recorded as failed and "
                "never re-raised into the agent: {}: {}",
                record.handle,
                type(error).__name__,
                message,
            )
            self._announce(record)
            return

        record.state = TaskState.DONE
        record.result = _render(inner.result())
        self._announce(record)

    def _on_done(self, handle: str, task: "asyncio.Task[None]") -> None:
        """Settle *handle* if its task ended without recording an outcome.

        Args:
            handle: The handle whose task just finished.
            task: The finished task, used only to read its disposition.
        """
        self._settle(handle, task)

    def _settle(self, handle: str, task: "asyncio.Task[None]") -> None:
        """Settle a record whose task finished while still ``RUNNING``.

        Args:
            handle: The handle to reconcile.
            task: That handle's finished task.
        """
        record = self._records.get(handle)
        if record is None or record.state is not TaskState.RUNNING:
            return
        if task.cancelled():
            record.state = TaskState.CANCELLED
            record.result = CANCELLED_TEXT
            return
        error = task.exception()
        if error is None:
            # Reachable whenever the wrapper body completed without recording
            # anything, which `_run` itself never does — every one of its exits
            # settles the record.  Kept as the honest reading of "the wrapper
            # returned without settling": success rather than a handle left
            # RUNNING forever, with an empty result because there is nothing
            # better to say.  Unreachable only while `_run` is the sole creator
            # of these tasks; a future caller that creates one differently would
            # land here, and leaving the record RUNNING would be the worse
            # outcome.
            record.state = TaskState.DONE
            record.result = ""
            self._announce(record)
            return
        record.state = TaskState.FAILED
        record.result = (
            f"Error: {type(error).__name__}: {safe_exception_message(error)}"
        )
        self._announce(record)


def _seconds(timeout_ms: int) -> float:
    """Convert a millisecond ceiling to non-negative seconds.

    Args:
        timeout_ms: The ceiling in milliseconds.

    Returns:
        Seconds, floored at zero; falls back to :data:`DEFAULT_TIMEOUT_MS` for
        a non-numeric value.
    """
    try:
        return max(float(timeout_ms), 0.0) / 1000.0
    except (TypeError, ValueError):
        # A model can emit anything; a broken ceiling must not become a
        # crashed tool body.
        return DEFAULT_TIMEOUT_MS / 1000.0


def _render(value: Any) -> str:
    """Return ``str(value)``, or a type-only placeholder if that raises.

    Args:
        value: Value returned by the detached coroutine.

    Returns:
        The rendered value, or ``"<unrenderable <ValueType>: str() raised
        <ErrorType>>"`` when rendering fails.
    """
    if isinstance(value, str):
        return value
    try:
        return str(value)
    except Exception as exc:  # pylint: disable=broad-exception-caught
        return (
            f"<unrenderable {type(value).__name__}: "
            f"str() raised {type(exc).__name__}>"
        )
