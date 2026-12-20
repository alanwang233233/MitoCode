"""Public surface for MitoCode's built-in tools.

Re-exports the approval, context, error, and registration APIs used by the
rest of MitoCode. Tool coroutines are registered via
`register_builtin_tools`.
"""

from mitocode.core.tool.builtin.approval import (
    AlwaysAllow,
    ApprovalDecision,
    ApprovalRequest,
    Approver,
    DenyAll,
)
from mitocode.core.tool.builtin.context import (
    ToolContext,
    current,
    current_agent_context,
    current_agent_id,
    set_current,
)
from mitocode.core.tool.builtin.errors import (
    MitoCodeBuiltinToolError,
    tool_boundary,
)
from mitocode.core.tool.builtin.register import register_builtin_tools

__all__ = [
    "AlwaysAllow",
    "ApprovalDecision",
    "ApprovalRequest",
    "Approver",
    "DenyAll",
    "MitoCodeBuiltinToolError",
    "ToolContext",
    "current",
    "current_agent_context",
    "current_agent_id",
    "register_builtin_tools",
    "set_current",
    "tool_boundary",
]
