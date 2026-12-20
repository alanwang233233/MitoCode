"""Mutable runtime state shared by the CLI's REPL, event pump, and commands.

`CliState` holds the process-wide objects and counters for one interactive CLI
session.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Optional

from mitocode.cli.config import DEFAULT_USER_INVOLVED

if TYPE_CHECKING:
    from mitocode.cli.approval import CliApprover
    from mitocode.cli.args import CliArgs
    from mitocode.cli.pump import EventPump
    from mitocode.cli.sessions import SessionManager
    from mitocode.cli.ui import CliUI
    from mitocode.core.agent.agent_orchestrator import AgentOrchestrator
    from mitocode.core.agent.agent_session import AgentSession
    from mitocode.core.chat_provider.chat_provider_openai import ChatProviderOpenAI
    from mitocode.core.mcp.mcp_manager import McpManager
    from mitocode.core.skills.skills_manager import SkillsManager
    from mitocode.core.tool.builtin.context import ToolContext
    from mitocode.core.tool.tool_manager import ToolManager
    from mitocode.core.workspace.workspace import Workspace


def _block_char_count(block: Any) -> int:
    """Count the characters one history block contributes to the context.

    The internal session blocks are duck-typed here so a test fake made of
    ``SimpleNamespace`` objects works exactly like a real
    :class:`~mitocode.core.agent.agent_session._PlainTextMessageBlock`.  Plain
    text contributes its message, tool results their content, and tool calls
    their serialized arguments.

    Args:
        block: One entry from ``AgentSession.messages``, or a mapping standing
            in for one.

    Returns:
        The number of characters the block carries; ``0`` for an object that
        exposes none of the known fields.
    """
    if isinstance(block, dict):
        fields = ("message", "content", "arguments_string", "reasoning_content")
        return sum(
            len(value)
            for value in (block.get(name) for name in fields)
            if isinstance(value, str)
        )

    total = 0
    message = getattr(block, "message", None)
    if isinstance(message, str):
        total += len(message)
    content = getattr(block, "content", None)
    if isinstance(content, str):
        total += len(content)
    reasoning = getattr(block, "reasoning_content", None)
    if isinstance(reasoning, str):
        total += len(reasoning)
    arguments = getattr(block, "arguments_string", None)
    if isinstance(arguments, str) and arguments:
        total += len(arguments)
    else:
        # A finished tool call keeps the raw JSON in ``arguments_string``; a
        # fake or a partially built block may only have the parsed mapping.
        parameter = getattr(block, "parameter", None)
        if isinstance(parameter, dict) and parameter:
            total += len(str(parameter))
    return total


@dataclass
class CliState:  # pylint: disable=too-many-instance-attributes
    """Hold the runtime objects and counters for one interactive CLI session.

    Attributes:
        args: Parsed command-line arguments.
        workspace: Workspace the agent operates in.
        tool_manager: Registry of available tools.
        provider: Chat provider and its active default model.
        orchestrator: Agent registry and session tree.
        main_id: Agent id of the interactive main session.
        session_manager: Owner of the session's on-disk identity, if any.
        pump: Process-wide event pump, if wired.
        ui: Terminal surface, if wired.
        approver: Approval policy/cache, if interactive.
        verbose: Whether full tool output is shown.
    """

    args: "CliArgs"
    workspace: "Workspace"
    tool_manager: "ToolManager"
    provider: "ChatProviderOpenAI"
    orchestrator: "AgentOrchestrator"
    mcp_manager: Optional["McpManager"] = None
    tool_context: Optional["ToolContext"] = None
    skills_manager: Optional["SkillsManager"] = None
    ui: Optional["CliUI"] = None
    approver: Optional["CliApprover"] = None
    log_path: Path = field(default_factory=lambda: Path("cli.log"))
    main_id: int = 0
    turn_count: int = 0
    tool_call_count: int = 0
    total_chars: int = 0
    agents: List[dict] = field(default_factory=list)
    mcp_error: str = ""
    verbose: bool = False
    user_involved: str = DEFAULT_USER_INVOLVED
    session_manager: Optional["SessionManager"] = None
    pump: Optional["EventPump"] = None

    def main_session(self) -> "AgentSession":
        """Return the interactive main agent's session.

        Returns:
            The session registered under :attr:`main_id`.

        Raises:
            RuntimeError: When the orchestrator has no session under
                :attr:`main_id`, for example after a failed ``/clear``.
        """
        session = self.orchestrator.get_session(self.main_id)
        if session is None:
            raise RuntimeError(f"Main agent #{self.main_id} does not exist")
        return session

    def estimate_tokens(self) -> int:
        """Estimate the main session's token count from its history.

        Providers stream no usage figures, so the CLI uses the usual rough
        approximation of four characters per token.  The value is recomputed
        from the message blocks each time and never cached, which keeps it
        consistent with the conversation the provider will actually receive.

        Returns:
            Whole estimated tokens, ``0`` when the main session is missing.
        """
        session = self.orchestrator.get_session(self.main_id)
        if session is None:
            return 0
        messages = getattr(session, "messages", None) or []
        characters = sum(_block_char_count(block) for block in messages)
        return characters // 4


@dataclass(frozen=True)
class CommandContext:
    """Everything one slash-command handler may touch.

    Attributes:
        state: Mutable process-wide state.
        ui: Terminal surface the command prints through.
        approver: Approval object for ``/permissions``, or ``None``.
    """

    state: CliState
    ui: "CliUI"
    approver: Optional["CliApprover"] = None


__all__ = ["CliState", "CommandContext"]
