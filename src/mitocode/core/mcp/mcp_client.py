"""Connection lifecycle and tool invocation for a single MCP server.

`McpClient` owns one server connection: opening the transport, caching the
advertised tool catalogue, and invoking tools by name.
"""

import asyncio
import json
import re
from contextlib import AsyncExitStack
from enum import Enum
from typing import Any, Dict, List, Optional

from fastmcp import Client
from fastmcp.exceptions import ToolError

from mitocode.core.exception.mitocode_exception import MitoCodeMcpToolCallError
from mitocode.core.mcp.mcp_config import McpServerConfig

#: Stands in for an argument payload that has been cut out of error text.
_REDACTED = "<redacted>"

#: The argument payload pydantic quotes back after rejecting a value.  A server
#: that validates its input hands the offending value straight to the client in
#: its error text, and that value is whatever the model sent — routinely a token
#: or a file's contents.  The payload runs up to ``input_type=`` when pydantic
#: supplies that trailing context and to the end of the line when it does not;
#: ``.*`` is greedy so a value that itself contains the text ``", input_type="``
#: is consumed up to the real suffix instead of leaking its tail.  ``.`` does not
#: cross a newline, so one error's payload never eats the next error's report.
_ARGUMENT_PAYLOAD = re.compile(
    r"input_value=(?:(?P<payload>.*)(?P<suffix>, input_type=[^\]\n]*)|[^\n]*)"
)

#: An endpoint quoted inside free-form error text, in either of the two shapes
#: that can carry a credential.  The first branch is a full URL — what httpx, a
#: proxy or fastmcp's own transport ``repr`` renders — and runs to the first
#: character that cannot belong to one: whitespace, the quotes an error wraps a
#: URL in, or the brackets a repr or traceback puts around it.  The second is
#: the scheme-less reference a JSON-RPC server echoes back in its own error text
#: (``/mcp?access_token=…``), which is precisely the shape the MCP SDK's own
#: URL scrubbing cannot see because it only ever parses URLs it is handed.  That
#: branch requires a ``key=`` in the query so ordinary prose containing a
#: question mark is not mistaken for an endpoint.
_ENDPOINT_RUN = re.compile(
    r"[A-Za-z][A-Za-z0-9+.\-]*://[^\s'\"<>)\]}`]+"
    r"|(?:/[^\s'\"<>)\]}`]*|[A-Za-z0-9_.~-]+)\?[A-Za-z0-9_.~-]+=[^\s'\"<>)\]}`]*"
)

#: The three parts of a URL that can carry a credential.  Each matches only the
#: first occurrence, and each is applied to a run :data:`_ENDPOINT_RUN` already
#: bounded, so none of them can reach past the endpoint into the sentence.
_ENDPOINT_USERINFO = re.compile(r"://[^/?#]*@")
_ENDPOINT_QUERY = re.compile(r"\?[^#\s]*")
_ENDPOINT_FRAGMENT = re.compile(r"#[^\s]*")


def _redact_arguments(text: str) -> str:
    """Cut argument payloads out of error text while keeping it diagnosable.

    Only the value is removed: the tool, the server, the offending field name
    and the description of what was expected all survive, so the message still
    says *what* was wrong even though it no longer says *with what*.

    Args:
        text: Error text as reported, possibly quoting the call's arguments.

    Returns:
        The same text with every ``input_value=`` payload replaced by
        :data:`_REDACTED`.
    """
    return _ARGUMENT_PAYLOAD.sub(rf"input_value={_REDACTED}\g<suffix>", text)


def _scrub_endpoint_run(match: "re.Match[str]") -> str:
    """Rewrite one matched endpoint with its credential-bearing parts removed.

    Args:
        match: One :data:`_ENDPOINT_RUN` match, either a full URL or a
            scheme-less reference.

    Returns:
        The endpoint with its userinfo, query and fragment replaced by
        :data:`_REDACTED`.  Scheme, host, port and path are kept, and so is
        the fact that something was there at all.
    """
    run = match.group(0)
    if "://" not in run:
        # A scheme-less reference: only a query can have been scrubbed, because
        # userinfo needs an authority to live in and there is none.
        return f"{run.split('?', 1)[0]}?{_REDACTED}"

    scrubbed = _ENDPOINT_USERINFO.sub(f"://{_REDACTED}@", run, count=1)
    # The query stops at a '#' so that a fragment stays a fragment rather than
    # being swallowed into the query's redaction.
    scrubbed = _ENDPOINT_QUERY.sub(f"?{_REDACTED}", scrubbed, count=1)
    return _ENDPOINT_FRAGMENT.sub(f"#{_REDACTED}", scrubbed, count=1)


def _scrub_endpoint(text: str) -> str:
    """Replace credentials in any endpoint quoted in *text* with ``_REDACTED``.

    Userinfo, query and fragment are removed while scheme, host, port and path
    are kept. Text without a matching endpoint is returned unchanged.

    Args:
        text: Error text that may quote an endpoint.

    Returns:
        The text with endpoint credentials redacted.
    """
    return _ENDPOINT_RUN.sub(_scrub_endpoint_run, text)


class McpConnectionState(str, Enum):
    """Connection state of a single :class:`McpClient`."""

    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    FAILED = "failed"


class McpClient:
    """One MCP server connection plus its cached tool catalogue.

    Args:
        config: The validated server definition to connect to.
    """

    def __init__(self, config: McpServerConfig):
        """Store the server definition; the connection opens on :meth:`connect`.

        Args:
            config: The validated server definition to connect to.
        """
        self._config = config
        self._client: Optional[Client] = None
        self._stack: Optional[AsyncExitStack] = None
        self._tools: List[Any] = []
        self._state = McpConnectionState.DISCONNECTED
        self._last_error: str = ""

    def _build_fastmcp_client(self) -> Client:
        """Construct the FastMCP client for this server.

        Exists as a seam so tests can substitute an in-memory client.

        No deadline is set on the client itself.  ``Client(timeout=...)`` becomes
        the session's default for *every* request, and the one request that
        carries no deadline of its own is the ``list_tools`` discovery inside
        :meth:`connect` — so with ``timeout`` below ``connect_timeout`` the
        discovery would be bounded by the wrong deadline and report the wrong
        one.  Both callers apply their own instead: :meth:`connect` wraps the
        handshake and the discovery in ``asyncio.wait_for``, and
        :meth:`call_tool` passes ``timeout`` to the request itself.
        """
        return Client(
            self._config.build_transport(),
            name=self._config.name,
        )

    @property
    def server_name(self) -> str:
        """Name this server's tools are namespaced under."""
        return self._config.name

    @property
    def state(self) -> McpConnectionState:
        """Current connection state, as of the last :meth:`connect` or :meth:`disconnect`."""
        return self._state

    @property
    def last_error(self) -> str:
        """Description of the most recent failure, or ``""`` when there is none."""
        return self._last_error

    @property
    def tools(self) -> List[Any]:
        """Tool objects cached by :meth:`connect`; empty while not connected."""
        return self._tools

    async def connect(self) -> bool:
        """Open the connection and cache the server's tool catalogue.

        Failures are recorded in `state` and `last_error` rather than raised.
        Timeout and failure paths close the client so no subprocess is orphaned.

        Returns:
            ``True`` when connected and tools are cached, ``False`` otherwise.

        Raises:
            asyncio.CancelledError: If the caller cancels the connection; cleanup
                runs before the cancellation is re-raised.
        """
        if self._state is McpConnectionState.CONNECTED:
            return True

        timeout = self._config.connect_timeout
        try:
            # Assigned before entering the context so that a handshake which
            # never completes still leaves close() reachable from _force_close.
            client = self._build_fastmcp_client()
            self._client = client
            stack = AsyncExitStack()
            self._stack = stack
            await asyncio.wait_for(stack.enter_async_context(client), timeout=timeout)
            # Discovery is a second round trip and needs the same deadline;
            # without it a server that accepts connections but never answers
            # would hang forever.
            self._tools = list(
                await asyncio.wait_for(client.list_tools(), timeout=timeout)
            )
        except BaseException as exc:  # pylint: disable=broad-except
            # Cleanup runs outside the timed-out await, or the teardown itself
            # would be cancelled and the subprocess orphaned after all.  The
            # shield keeps a *repeat* cancellation — a second Ctrl-C, or an
            # enclosing wait_for firing as well — from interrupting it too, for
            # as long as the loop outlives it.  See disconnect() for why that
            # is the limit of shield().
            cleanup_errors = await asyncio.shield(self._force_close())
            self._state = McpConnectionState.FAILED
            self._last_error = f"{type(exc).__name__}: {_scrub_endpoint(str(exc))}"
            if cleanup_errors:
                # Appended, never substituted.  The first half is what ended the
                # connect; the rest is the teardown saying it could not release
                # the transport either, which on the timeout path is the whole
                # warning — a subprocess that may still be running.  Discarding it
                # the way this used to leaves the one diagnostic an operator needs.
                self._last_error += "; " + "; ".join(cleanup_errors)
            if isinstance(exc, Exception):
                return False
            raise

        self._state = McpConnectionState.CONNECTED
        self._last_error = ""
        return True

    async def _force_close(self) -> List[str]:
        """Close the connection and drop its handles, returning cleanup errors.

        Returns:
            One description per handle that could not be released; empty when
            the teardown was clean.
        """
        client = self._client
        stack = self._stack
        self._client = None
        self._stack = None
        self._tools = []

        errors = []
        if client is not None:
            try:
                await client.close()
            except Exception as exc:  # pylint: disable=broad-except
                errors.append(
                    f"close failed: {type(exc).__name__}: {_scrub_endpoint(str(exc))}"
                )
        if stack is not None:
            try:
                await stack.aclose()
            except Exception as exc:  # pylint: disable=broad-except
                errors.append(
                    f"stack close failed: {type(exc).__name__}: "
                    f"{_scrub_endpoint(str(exc))}"
                )
        return errors

    async def disconnect(self) -> None:
        """Close the open connection and clear its state. Idempotent.

        Close errors are swallowed and recorded in `last_error`; non-`Exception`
        cancellations propagate. `state` is set to `DISCONNECTED` before
        teardown begins.
        """
        if self._stack is None and self._client is None:
            return
        self._state = McpConnectionState.DISCONNECTED
        errors = await asyncio.shield(self._force_close())
        if errors:
            self._last_error = "; ".join(errors)

    async def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Invoke *tool_name* on the connected server and render the result as text.

        Tool errors and exception text have argument payloads and endpoint
        credentials redacted before being raised.

        Args:
            tool_name: The tool's name as advertised by the server, without the
                ``mcp__<server>__`` namespace prefix.
            arguments: Keyword arguments to forward to the tool.

        Returns:
            The tool result as text.

        Raises:
            MitoCodeMcpToolCallError: If the client is not connected, the call
                times out, the server reports a tool error, or the transport
                fails.
        """
        server = self._config.name
        client = self._client
        if client is None:
            raise MitoCodeMcpToolCallError(
                f"MCP server '{server}' is not connected, "
                f"cannot call tool '{tool_name}'"
            )

        timeout = self._config.timeout
        try:
            result = await asyncio.wait_for(
                client.call_tool(tool_name, arguments, timeout=timeout),
                timeout=timeout,
            )
        except ToolError as exc:
            # The server's own text is the most likely place for either kind of
            # secret to reappear: an argument-validation failure quotes the
            # value it rejected, and a refused call routinely names the endpoint
            # it was made against.  Both are cut before anything is
            # interpolated.
            raise MitoCodeMcpToolCallError(
                f"MCP tool '{tool_name}' on server '{server}' failed: "
                f"{_scrub_endpoint(_redact_arguments(str(exc)))}"
            ) from exc
        except asyncio.TimeoutError as exc:
            # Scrubbed like the two branches above even though the only text the
            # server chose here is the tool name: the rule is applied where the
            # message is built, not where the leak was noticed, so a later edit
            # that quotes something else here cannot reintroduce one silently.
            raise MitoCodeMcpToolCallError(
                _scrub_endpoint(
                    f"MCP tool '{tool_name}' on server '{server}' timed out "
                    f"after {timeout} seconds"
                )
            ) from exc
        except MitoCodeMcpToolCallError:
            raise
        except Exception as exc:  # pylint: disable=broad-except
            # Arguments are never echoed here either: they routinely carry file
            # contents and credentials, and this text reaches the TUI error pane
            # and logs.  A local validation failure can quote them just as a
            # server-side one does, so the same redaction applies -- and a
            # transport failure quotes the endpoint for the same reason a
            # handshake does, so the endpoint scrub applies here too.
            raise MitoCodeMcpToolCallError(
                f"MCP tool '{tool_name}' on server '{server}' raised "
                f"{type(exc).__name__}: "
                f"{_scrub_endpoint(_redact_arguments(str(exc)))}"
            ) from exc
        return self._render_result(result)

    @staticmethod
    def _render_result(result: Any) -> str:
        """Render a fastmcp ``CallToolResult`` as plain text.

        Structured results are JSON-encoded so the model sees data rather than a
        Python repr.  A result carrying only non-text blocks — images, audio,
        embedded resources — is reported as such instead of collapsing to an
        empty string, which would read to the model as a successful empty answer.

        Args:
            result: The ``CallToolResult`` returned by fastmcp.

        Returns:
            The rendered text, possibly the empty string.
        """
        data = getattr(result, "data", None)
        if data is not None:
            if isinstance(data, str):
                return data
            return json.dumps(data, ensure_ascii=False, default=str)

        content = getattr(result, "content", None) or []
        texts = [block.text for block in content if hasattr(block, "text")]
        joined = "".join(texts)
        if joined:
            return joined
        if content:
            return (
                f"[MCP server returned {len(content)} non-text content block(s), "
                "which are not supported here]"
            )
        return ""
