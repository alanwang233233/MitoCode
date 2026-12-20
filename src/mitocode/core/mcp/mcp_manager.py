"""Lifecycle management for a set of configured MCP servers.

`McpManager` owns one `McpClient` per server and connects, refreshes and stops
them independently so one failing server cannot affect the others.
"""

import asyncio
from dataclasses import dataclass
from typing import (
    Any,
    Awaitable,
    Callable,
    Dict,
    List,
    Optional,
    Set,
    TYPE_CHECKING,
    Union,
)

from loguru import logger as loguru_logger

from mitocode.core.exception.mitocode_exception import MitoCodeMcpConfigError
from mitocode.core.mcp.mcp_client import McpClient, _scrub_endpoint
from mitocode.core.mcp.mcp_config import McpServerConfig

if TYPE_CHECKING:
    # The tool layer is reached only through the object handed in, never by
    # importing it: the dependency runs one way, tool_manager -> mcp.  A runtime
    # import here would make mitocode.core.mcp unimportable on its own and
    # would break the symmetry with tool_manager's own TYPE_CHECKING guard for
    # McpClient.  The annotation is quoted because this module has no
    # `from __future__ import annotations`, so annotations are evaluated.
    from mitocode.core.tool.tool_manager import ToolManager

logger = loguru_logger.bind(name=__name__)


def _describe(exc: BaseException) -> str:
    """Render an exception as its type plus its scrubbed message.

    The message is scrubbed of endpoint credentials because this string is what
    :meth:`McpManager.status` publishes and what the log line carries: an
    operation that fails while a server is unreachable is exactly the operation
    whose text quotes the endpoint it failed to reach, and an endpoint is
    allowed to carry a token.

    Args:
        exc: The exception to describe.

    Returns:
        ``"<TypeName>: <message>"``, or just the type when the exception
        carries no message — a bare ``CancelledError`` has none.
    """
    message = _scrub_endpoint(str(exc))
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _normalise_servers(
    config: Union[Dict[str, Any], List[McpServerConfig]],
) -> List[McpServerConfig]:
    """Convert a raw config document or server list into validated entries.

    Args:
        config: A ``{"mcpServers": {...}}`` document or a list of
            `McpServerConfig` entries.

    Returns:
        One validated configuration per entry, in order, with distinct names.

    Raises:
        MitoCodeMcpConfigError: If `config` is neither shape, a list element
            is not an `McpServerConfig`, two entries share a name, or a raw
            document holds an invalid entry. Messages never include
            configuration values.
    """
    if isinstance(config, dict):
        return McpServerConfig.parse_config(config)

    if isinstance(config, list):
        servers: List[McpServerConfig] = []
        seen: Dict[str, int] = {}
        for index, entry in enumerate(config):
            if not isinstance(entry, McpServerConfig):
                raise MitoCodeMcpConfigError(
                    f"MCP server entry {index} must be an McpServerConfig, "
                    f"got {type(entry).__name__}"
                )
            if entry.name in seen:
                raise MitoCodeMcpConfigError(
                    f"MCP server entry {index} reuses the name {entry.name!r} "
                    f"already taken by entry {seen[entry.name]}; server names "
                    "must be unique because they namespace that server's tools"
                )
            seen[entry.name] = index
            servers.append(entry)
        return servers

    raise MitoCodeMcpConfigError(
        "MCP configuration must be an object holding an 'mcpServers' mapping or "
        f"a list of McpServerConfig, got {type(config).__name__}"
    )


@dataclass(frozen=True)
class McpServerStatus:
    """A snapshot of one MCP server's state.

    Attributes:
        state: ``"connected"``, ``"disconnected"``, ``"failed"`` or ``"disabled"``.
        error: The last connection error, empty when there is none.
        tool_count: How many tools this server contributed to the registry.
    """

    state: str
    error: str
    tool_count: int


class McpManager:
    """Own the lifecycle of every configured MCP server.

    One client is built per enabled server at construction. Tools are registered
    through `tool_manager.register_mcp_client` and removed by name, so
    individual servers can be refreshed or stopped independently.

    Args:
        config: A ``{"mcpServers": {...}}`` document, or a list of
            `McpServerConfig` entries.
        tool_manager: Registry the servers' tools are published into. Any
            object with `register_mcp_client` and `unregister` methods works.
        client_factory: Builds the client for one server.

    Note:
        `start` must complete before any agent session is created, because
        sessions snapshot the tool registry at construction time.
    """

    def __init__(
        self,
        config: Union[Dict[str, Any], List[McpServerConfig]],
        *,
        tool_manager: "ToolManager",
        client_factory: Callable[[McpServerConfig], McpClient] = McpClient,
    ) -> None:
        """Validate the configuration and build a client for each enabled server.

        Args:
            config: The MCP configuration in either accepted shape. Every
                server name must be distinct.
            tool_manager: Registry the servers' tools are published into.
            client_factory: Builds the client for one server.

        Raises:
            MitoCodeMcpConfigError: If the configuration is invalid in either
                shape, or repeats a server name. Raised before any client is
                built.
        """
        servers = _normalise_servers(config)
        self._tool_manager = tool_manager
        self._client_factory = client_factory
        self._clients: Dict[str, McpClient] = {}
        self._registered: Dict[str, List[str]] = {}
        self._disabled: Set[str] = set()
        self._errors: Dict[str, str] = {}

        for server in servers:
            if server.enabled:
                self._clients[server.name] = client_factory(server)
            else:
                self._disabled.add(server.name)

    async def start(self) -> None:
        """Connect every enabled server and register the tools they advertise.

        Servers connect concurrently and independently; one that fails costs
        only its own tools and is reported by `status`. Tools are registered
        only after a successful connect. Never raises for a server that fails.

        Raises:
            asyncio.CancelledError: If a server's connect is cancelled; recorded
                against that server and re-raised.
        """
        await self._run_each(list(self._clients), self._connect_one)

    async def stop(self) -> None:
        """Unregister every MCP tool and close every connection. Idempotent.

        Tools are removed before connections are closed, and failures in either
        phase are recorded rather than stopping cleanup of the other servers.

        Raises:
            BaseException: The first cancellation or shutdown signal raised,
                after both phases complete.
        """
        deferred: Optional[BaseException] = None
        for phase in (self._unregister_one, self._disconnect_one):
            try:
                await self._run_each(list(self._clients), phase)
            except BaseException as exc:  # pylint: disable=broad-except
                # Remember the first one and carry on to the next phase; the
                # caller is told afterwards, not in place of the teardown.  The
                # whole family is deferred, not just a cancellation: the work
                # below re-raises anything that is not an Exception, and
                # catching only the cancellation let every other one out of
                # this method with the connections still open.
                deferred = deferred or exc
        if deferred is not None:
            raise deferred

    async def refresh(self, server_name: Optional[str] = None) -> None:
        """Reconnect servers so a changed tool catalogue is picked up.

        Each target's tools are unregistered before reconnecting, so a failed
        reconnect leaves that server with no tools. A server that was never
        started is connected by this call.

        Args:
            server_name: Server to refresh; ``None`` refreshes every enabled
                server.

        Raises:
            MitoCodeMcpConfigError: If `server_name` is not configured or is
                disabled. Never raised for a server that merely fails to
                reconnect.
            asyncio.CancelledError: If one target's work is cancelled.
        """
        await self._run_each(self._refresh_targets(server_name), self._reconnect_one)

    def status(self) -> Dict[str, McpServerStatus]:
        """Describe every configured server, connected or not.

        A server name resolves to exactly one entry: :func:`_normalise_servers`
        refuses a repeated name, so a server is never both enabled and
        disabled.

        Returns:
            One snapshot per server, keyed by server name.  Enabled servers are
            reported first, each with its client's own state and its most recent
            error, then the disabled ones — which have no client and no tools.
        """
        snapshot = {
            name: McpServerStatus(
                state=client.state.value,
                # A failure the manager recorded is the more recent of the two:
                # the client's own text describes an earlier attempt, and the
                # recorded one describes the step that just failed.
                error=self._errors.get(name, "") or client.last_error,
                tool_count=len(self._registered.get(name, [])),
            )
            for name, client in self._clients.items()
        }
        for name in self._disabled:
            snapshot[name] = McpServerStatus(state="disabled", error="", tool_count=0)
        return snapshot

    async def _run_each(
        self, names: List[str], operation: Callable[[str], Awaitable[Any]]
    ) -> None:
        """Run *operation* once per server name concurrently, isolating failures.

        All operations settle before returned results are inspected. Exceptions
        are recorded against their server. A `CancelledError` result is then
        re-raised; otherwise the first non-`Exception` `BaseException` is
        re-raised after every result has been visited.

        Args:
            names: Server names to run `operation` for, each visited once.
            operation: One server's work; its return value is discarded.

        Raises:
            asyncio.CancelledError: If `operation` was cancelled for one server;
                raised after the batch settles.
            BaseException: The first non-``Exception`` ``BaseException`` raised,
                after all results have been inspected.
        """
        results = await asyncio.gather(
            *(operation(name) for name in names),
            return_exceptions=True,
        )
        deferred: Optional[BaseException] = None
        for name, result in zip(names, results):
            if isinstance(result, asyncio.CancelledError):
                self._record_failure(name, result, "cancelled before it finished")
                raise result
            if isinstance(result, BaseException):
                self._record_failure(
                    name, result, "aborted with a signal that is not an Exception"
                )
                deferred = deferred or result
        if deferred is not None:
            raise deferred

    async def _connect_one(self, name: str) -> None:
        """Connect one server and register the tools it advertises.

        Never raises.  A failure the client reported itself is already in
        :attr:`McpClient.last_error`; one it raised instead is recorded here,
        because a server that failed with no stated reason is exactly the case
        that is hard to diagnose from the outside.

        Args:
            name: Name of the server to connect, as keyed in ``_clients``.
        """
        client = self._clients[name]
        try:
            connected = await client.connect()
        except Exception as exc:  # pylint: disable=broad-except
            self._record_failure(name, exc, "failed to connect")
            return

        if not connected:
            self._errors.pop(name, None)
            # The client records rather than raises, so this -- not an
            # exception -- is what an unreachable server looks like to the
            # manager.  Without the client's own text the log line says only
            # that the server was unavailable, which is the very question the
            # operator opened it to answer.
            logger.warning(
                f"MCP server '{name}' is unavailable; its tools are not registered"
                f"{': ' + client.last_error if client.last_error else ''}"
            )
            return

        # Whatever this server registered last time is released first, so a
        # repeated start or refresh cannot leave the previous names behind as
        # tools nobody owns and stop() cannot unregister.
        stuck = await self._unregister_one(name)
        try:
            specs = self._tool_manager.register_mcp_client(client)
        except Exception as exc:  # pylint: disable=broad-except
            self._record_failure(name, exc, "failed to register its tools")
            return

        # ``stuck`` is non-empty only when a removal above failed.  Those tools
        # are still in the registry, so register_mcp_client skipped their names
        # and they are absent from ``specs``: recording ``specs`` alone would
        # forget the one record a later stop() needs to reclaim them, leaving a
        # dispatchable tool nobody owns.  The error stays recorded for the same
        # reason.
        self._registered[name] = [spec.name for spec in specs] + stuck
        if not stuck:
            self._errors.pop(name, None)

    async def _reconnect_one(self, name: str) -> None:
        """Unregister, close and reconnect one server.

        The unregistration here is what makes a *failed* reconnect publish
        nothing, since :meth:`_connect_one` only registers after a successful
        connect.  Its leftover names need no handling: they stay in the
        ownership record, and :meth:`_connect_one` retries them.

        Args:
            name: Name of the server to reconnect, as keyed in ``_clients``.
        """
        await self._unregister_one(name)
        await self._disconnect_one(name)
        await self._connect_one(name)

    async def _disconnect_one(self, name: str) -> None:
        """Close one server's connection, recording a failure instead of raising.

        A teardown that raises is recorded against the server, so a
        connection left open is visible in :meth:`status` rather than silently
        swallowed.

        Args:
            name: Name of the server to close, as keyed in ``_clients``.
        """
        try:
            await self._clients[name].disconnect()
        except Exception as exc:  # pylint: disable=broad-except
            self._record_failure(name, exc, "failed to disconnect")

    async def _unregister_one(self, name: str) -> List[str]:
        """Remove every tool one server registered from the registry.

        A tool whose unregistration raises remains owned; an already-absent tool
        is dropped. Failures are recorded and never raised.

        Args:
            name: Name of the server whose tools are removed.

        Returns:
            Tool names still in the registry because removal failed; empty when
            all were released.
        """
        remaining: List[str] = []
        for tool_name in self._registered.get(name, []):
            try:
                removed = self._tool_manager.unregister(tool_name)
            except Exception as exc:  # pylint: disable=broad-except
                remaining.append(tool_name)
                self._record_failure(
                    name, exc, f"failed to unregister the tool {tool_name!r}"
                )
                continue
            if not removed:
                logger.warning(
                    f"MCP tool '{tool_name}' was not in the registry; "
                    f"server '{name}' no longer owns it"
                )
        if remaining:
            self._registered[name] = remaining
            return remaining
        self._registered.pop(name, None)
        # Nothing failed and nothing is left, so whatever this server last
        # complained about is history.  Leaving it in place would have status()
        # report a failure that no longer describes anything.
        self._errors.pop(name, None)
        return []

    def _record_failure(self, name: str, exc: BaseException, problem: str) -> None:
        """Remember a failure the client did not report itself, and log it.

        Args:
            name: Name of the MCP server that failed.
            exc: The exception that ended the operation.
            problem: A complete phrase saying what went wrong, e.g.
                ``"failed to connect"``.  It is logged verbatim and may name a
                tool.  Such a name is arbitrary text from the server, so it is
                not guaranteed to look innocuous — but it is already published
                through :meth:`status` and the tool schemas, so naming it here
                adds no exposure of its own.
        """
        self._errors[name] = _describe(exc)
        logger.error(f"MCP server '{name}': {problem}: {self._errors[name]}")

    def _refresh_targets(self, server_name: Optional[str]) -> List[str]:
        """Resolve the ``refresh`` argument into the servers to reconnect.

        Args:
            server_name: The requested server, or ``None`` for all of them.

        Returns:
            The names to reconnect.

        Raises:
            MitoCodeMcpConfigError: If *server_name* is not configured.
        """
        if server_name is None:
            return list(self._clients)
        if server_name in self._clients:
            return [server_name]
        if server_name in self._disabled:
            raise MitoCodeMcpConfigError(
                f"MCP server '{server_name}' is disabled and cannot be refreshed"
            )
        raise MitoCodeMcpConfigError(
            f"MCP server '{server_name}' is not configured; the configured "
            f"servers are {sorted(self._clients)}"
        )
