"""Error boundary for built-in tools.

Converts escaping ``Exception`` instances into ``"Error: <Type>: <message>"``
strings and logs them, while letting ``BaseException`` cancellation and exit
signals propagate.
"""

from __future__ import annotations

import functools
from typing import Any, Awaitable, Callable

from loguru import logger as loguru_logger

from mitocode.core.exception.mitocode_exception import MitoCodeBaseError

logger = loguru_logger.bind(name=__name__)

#: Callable shape of a built-in tool before the boundary is applied.
ToolFunction = Callable[..., Awaitable[Any]]


class MitoCodeBuiltinToolError(MitoCodeBaseError):
    """Raised when a built-in tool cannot proceed for a wiring-level reason.

    Distinguishes "the model asked for something impossible" (an ordinary
    ``"Error: ..."`` return string) from "this code path was never wired up"
    — no orchestrator attached for an agent tool, a tool name the mini-DSL
    parser produced that is not in the registry, a background handle that was
    never issued.  The second kind is a bug in MitoCode rather than a
    mistake in the request, so it deserves its own type in a log even though
    the boundary renders it to the model exactly like everything else.

    Inherits :class:`~mitocode.core.exception.mitocode_exception.MitoCodeBaseError`,
    so the existing top-level error handling already catches it.
    """


#: Rendered in place of an exception message that cannot be produced.  Names the
#: type ``__str__`` raised rather than saying only "unavailable", because the
#: inner failure is usually the more diagnostic half of the story: an
#: ``AttributeError: 'NoneType' object has no attribute 'command'`` explains a
#: broken proxy exception far better than the proxy's own type does.
UNPRINTABLE_MESSAGE = "<message unavailable: __str__ raised {}>"


def safe_exception_message(exc: BaseException) -> str:
    """Return ``str(exc)``, or a placeholder if rendering it raises.

    Args:
        exc: The exception whose message is wanted.

    Returns:
        ``str(exc)``, or :data:`UNPRINTABLE_MESSAGE` naming the type raised by
        ``__str__``. An empty message is returned as ``""``.

    Raises:
        BaseException: Non-``Exception`` ``BaseException`` subclasses raised by
            ``__str__`` (for example cancellation or exit signals) propagate;
            ``Exception`` subclasses become the placeholder.
    """
    try:
        return str(exc)
    except Exception as inner:  # pylint: disable=broad-exception-caught
        # Broad on purpose and scoped to one str() call: the failure being
        # defended against is precisely that this raises something
        # unpredictable, so naming the type is the only way to keep going.
        return UNPRINTABLE_MESSAGE.format(type(inner).__name__)


def tool_boundary(func: ToolFunction) -> ToolFunction:
    """Wrap a tool coroutine so exceptions become error strings.

    Catches ``Exception`` only; ``BaseException`` signals such as cancellation
    propagate unchanged. Each caught exception is logged with its traceback
    before returning ``"Error: <Type>: <message>"``.

    Args:
        func: The tool coroutine to guard.

    Returns:
        A coroutine function with the same signature and metadata as *func*.
    """

    @functools.wraps(func)
    async def _wrapper(*args: Any, **kwargs: Any) -> Any:
        """Await *func* and convert any escaped exception into an error string.

        Args:
            *args: Positional arguments forwarded verbatim to *func*.
            **kwargs: Keyword arguments forwarded verbatim to *func*.

        Returns:
            Whatever *func* returns, or ``"Error: <Type>: <message>"`` if it
            raised.  The message is whatever
            :func:`safe_exception_message` could obtain; the type prefix is
            present either way.
        """
        try:
            return await func(*args, **kwargs)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            # Broad on purpose, and it is the whole point of this decorator:
            # thirteen tools must not be able to drift on which exception types
            # they report, and "every Exception becomes prose" is the
            # contract.  Narrowing it would put the model back at the mercy
            # of whatever a filesystem or a subprocess raised today.
            #
            # Not caught, because they are BaseException subclasses and this
            # clause names Exception: asyncio.CancelledError, KeyboardInterrupt
            # and SystemExit.  The first is how a turn is stopped.
            exc_name = type(exc).__name__
            # Computed once and reused for both sinks.  Interpolating `exc`
            # into either string is what made this path unsafe: an exception
            # whose __str__ raises would then raise here, mid-unwind, and the
            # new exception would escape the decorator.
            message = safe_exception_message(exc)
            logger.opt(exception=exc).error(
                "Built-in tool '{}' raised; the model will see one line: {}: {}",
                func.__name__,
                exc_name,
                message,
            )
            return f"Error: {exc_name}: {message}"

    return _wrapper
