"""Register the thirteen built-in tools on a `ToolManager`.

`register_builtin_tools` publishes each tool with its model-facing name,
descriptions, and display metadata, skipping names already registered, and
resolves string annotations so schemas derive from function signatures.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable, Optional, Tuple, get_type_hints

from loguru import logger as loguru_logger

from mitocode.core.tool.builtin.agent_tools import (
    list_agents,
    query_agent,
    spawn_agent,
)
from mitocode.core.tool.builtin.background_tools import (
    background,
    background_result,
)
from mitocode.core.tool.builtin.context import ToolContext, set_current
from mitocode.core.tool.builtin.fs_tools import (
    edit,
    glob_files,
    grep_files,
    read,
    write,
)
from mitocode.core.tool.builtin.question_tools import ask_user_question
from mitocode.core.tool.builtin.shell_tools import bash
from mitocode.core.tool.builtin.skill_tools import use_skill
from mitocode.core.tool.tool_manager import ToolManager

logger = loguru_logger.bind(name=__name__)

#: The thirteen built-in tools in registration order, each as ``(registered
#: name, function, human doc, agent doc, display action, display param)``.
#: The order is the order the registry publishes them in.  The agent docs are
#: written for a model that has never seen the workspace: each states what
#: its tool does, what its arguments mean, and what it returns, assuming
#: nothing about the caller's surroundings.  ``display_param`` is empty for
#: the tools whose invocation has no single argument worth highlighting.
_BUILTIN_TOOLS: Tuple[Tuple[str, Callable[..., Any], str, str, str, str], ...] = (
    (
        "Read",
        read,
        "Read a text file from the workspace and return its lines numbered " "from 1.",
        "Read a text file and return its lines numbered from 1, each "
        'rendered as "{number}\\t{line}" with absolute 1-indexed numbers, so '
        "paging through a large file shows the same line with the same "
        "number every time. offset is the 1-indexed line to start from (0 "
        "and 1 both start at the first line) and limit caps how many lines "
        "come back. A missing file, an empty file, an offset past the end, "
        "a target that is not a regular file, and a file above the 10 MiB "
        'read cap each return a distinct "Error: ..." message instead of '
        "raising. file_path is relative to the workspace root or absolute; "
        "a path whose target leaves the workspace is decided by the "
        "approval policy.",
        "file.read",
        "file_path",
    ),
    (
        "Write",
        write,
        "Create a new file in the workspace; never overwrites an existing one.",
        "Create a file with the exact content given and report how many "
        "characters were written. Parent directories are created as needed, "
        "and empty content creates an empty file. Write never overwrites: "
        "when the file already exists the call is refused with advice to "
        "read the file and use Edit, because replacing a whole file to make "
        "one change destroys the rest without a trace. file_path is "
        "relative to the workspace root or absolute; a path whose target "
        "leaves the workspace is decided by the approval policy.",
        "file.write",
        "file_path",
    ),
    (
        "Edit",
        edit,
        "Replace exact text in an existing file, uniquely unless replace_all is set.",
        "Replace exact occurrences of old_string with new_string in an "
        "existing text file. The match is literal text rather than a "
        "pattern, so copy it exactly including indentation: one occurrence "
        "is replaced; a match found in more than one place is refused with "
        "the count unless replace_all is true; a match found nowhere "
        "returns the most similar existing lines to retry from. An empty "
        "old_string, and old_string identical to new_string, are both "
        "refused. file_path is relative to the workspace root or absolute; "
        "a path whose target leaves the workspace is decided by the "
        "approval policy.",
        "file.edit",
        "file_path",
    ),
    (
        "Glob",
        glob_files,
        "List workspace files matching an fnmatch pattern, sorted, one per line.",
        "List files matching an fnmatch pattern such as '*.py' or "
        "'src/*.py', sorted, one path per line, relative to the workspace "
        "root. A pattern without '/' matches basenames at any depth; a "
        "pattern containing '/' matches the path relative to the searched "
        "directory. The walk skips version-control and cache directories "
        "and dot-directories -- a pattern that itself starts with a dot "
        "unlocks hidden directories -- honours a minimal .gitignore at the "
        "search root, and lists files only, never directories. path is the "
        "directory to search and defaults to the whole workspace; a path "
        "whose target leaves the workspace is decided by the approval "
        "policy. When nothing matches, the reply says so.",
        "file.glob",
        "pattern",
    ),
    (
        "Grep",
        grep_files,
        "Search workspace files for a regular expression, one output line per result.",
        "Search the files under path for a regular expression and return "
        "one output line per result. output_mode selects the shape: "
        "'files_with_matches' (the default) lists each matching path once, "
        "'content' emits 'path:lineno:line' for every matching line, and "
        "'count' emits 'path:n' per matching file. glob restricts which "
        "files are read by basename pattern such as '*.py'; head_limit caps "
        "the number of output lines; case_insensitive ignores case. An "
        "invalid regex falls back to a literal substring match. "
        "Dot-directories are searched only when the pattern itself starts "
        "with a dot; binary files are skipped, noted with a '[binary]' "
        "marker in content mode. When nothing matches the result is an "
        'explicit "Error: no matches" message, never empty output.',
        "file.grep",
        "pattern",
    ),
    (
        "Bash",
        bash,
        "Run a shell command in the workspace root and return its merged output.",
        "Run a shell command under /bin/sh with its working directory at "
        "the workspace root and return its merged stdout and stderr in "
        "order. timeout is the ceiling in milliseconds (default 120000); "
        "when it fires the whole process group is killed, so children the "
        "command spawned die with it. Before anything runs, the command is "
        "scanned for tokens reaching outside the workspace, and a flagged "
        "command is submitted to the approval policy: allowed, it runs with "
        'no second check; denied, it is refused with an "Error: ..." '
        "message. A non-zero exit code is appended as '[exit code: N]' "
        "rather than reported as an error, so the command's own failure is "
        "data for you, not a tool failure.",
        "bash",
        "command",
    ),
    (
        "AskUserQuestion",
        ask_user_question,
        "Ask the user 1-4 multiple-choice questions and collect the answers.",
        "Ask the user up to four multiple-choice questions and return the "
        "answers in this same turn. Use it when a decision is genuinely the "
        "user's -- a choice between two reasonable designs, a fact only they "
        "know, an irreversible action worth confirming -- and guessing wrong "
        "would waste the work. Each question needs 2-4 options, each a short "
        "label plus an optional one-line description of what that choice "
        "means; the interface always adds a free-text 'Other' row, so an open "
        "question can offer a catch-all option. Set multi_select when more "
        "than one option may hold. Prefer one batch of up to four questions "
        "over several calls. Returns one line per question; a question the "
        "user left alone is marked (skipped). If the user declines, or no "
        "interactive user is attached, the reply says so -- proceed with your "
        "best judgement and state the assumption you made instead of asking "
        "again.",
        "question.ask",
        "",
    ),
    (
        "Skill",
        use_skill,
        "Load an installed skill's full instructions by name.",
        "Return the full instruction body of one installed skill, chosen by "
        "name from the skills section of your instructions. A skill is a "
        "packaged instruction set for a specific kind of task; when the "
        "user's request matches a skill's description, load it with this "
        "call and follow the returned instructions before acting. An "
        "unknown name returns an error listing the skills that do exist, so "
        "a misread name can be retried immediately, and a skill whose file "
        "can no longer be read returns an explicit error rather than "
        "raising. name is the bare skill name, without a path or extension.",
        "skill",
        "name",
    ),
    (
        "Agent",
        spawn_agent,
        "Spawn a sub-agent with a task and return its id without waiting.",
        "Create a sub-agent, send it the prompt as its first message, and "
        "return its new id immediately. This call does NOT wait for the "
        "answer: the sub-agent runs in the background on its own, so check "
        "on it later with QueryAgent rather than re-sending the task. The "
        "first line of description becomes the agent's label in the agent "
        "tree, and the whole description is kept for QueryAgent to report. "
        "parent_id defaults to the agent whose turn is making this call; an "
        "explicit parent_id must be you yourself or inside your subtree, and "
        "anything else is refused. "
        "template names a template from the templates section of your "
        "instructions: that template's messages are replayed into the new "
        "agent's history before the prompt, so it starts with that context "
        "instead of only your instructions. An unknown name is refused with "
        "the available template names listed; omit template to start the agent "
        "with the default persona and no seeded context. "
        "Nesting is capped at a fixed depth, and a spawn past the cap is "
        "refused with the depth named.",
        "agent.create",
        "description",
    ),
    (
        "ListAgent",
        list_agents,
        "List every agent with its id, name, state, parent and child count.",
        "List every agent that currently exists: one line per agent with "
        "its id, name, state, parent and number of children. Takes no "
        "arguments. Use it to find the ids QueryAgent needs, to see the "
        "agent tree before spawning more agents, or to check whether any "
        "work is still running.",
        "agent.list",
        "",
    ),
    (
        "QueryAgent",
        query_agent,
        "Report one agent's state and last assistant message.",
        "Report one agent's id, name, description, state and last assistant "
        "message -- the usual check on whether a delegated task finished "
        "and what it produced. This call does not wait: a still-running "
        "agent is reported as running, so ask again later. agent_id is the "
        "id returned by Agent or shown by ListAgent. An unknown id returns "
        "an explicit error naming that the agent is gone, never an "
        "exception.",
        "agent.query",
        "agent_id",
    ),
    (
        "Background",
        background,
        "Detach a tool call written in the mini-DSL and return a background handle.",
        'Detach one tool call as a background task and return a "bg_<n>" '
        "handle immediately, without waiting for the call to run. The call "
        'is written in the mini-DSL as ToolName("argument") with literal '
        'arguments, e.g. Bash("python -m pytest test/") or '
        'Read("notes.md", offset=100): the tool name must match a '
        "registered tool exactly. Background and BackgroundResult themselves "
        "cannot be detached -- the management tools run only in the "
        "foreground, so Background nesting is refused and at most one layer "
        "exists. timeout is the ceiling in milliseconds "
        "the detached call is held to -- never a wait this call performs; "
        "state a concrete value such as 300000, since zero or less means "
        "the default ceiling and anything above one hour is clamped down "
        "to it. When the detached call finishes, its result is delivered to "
        "you automatically as a System Event prompt: wait for that event. "
        "BackgroundResult is only a fallback for checking a handle or "
        "collecting a result that has not arrived by event; once a result "
        "has been delivered through a System Event it can no longer be "
        "claimed with BackgroundResult.",
        "background",
        "call",
    ),
    (
        "BackgroundResult",
        background_result,
        "Redeem a background handle and report the task's outcome.",
        "Redeem one background handle returned by Background and report "
        "what is known about that task. This tool is only a fallback: a "
        "normal Background completion arrives automatically as a System "
        "Event prompt, so prefer waiting for that event instead of polling. "
        "This call does not wait: a task still in flight is reported as "
        "running, so ask again later. A finished task returns its output and "
        "a failed one returns its error; timed-out, cancelled, "
        "already-collected, already-delivered-via-System-Event and unknown "
        "handles each return a distinct message -- 'already collected' "
        "means the output was handed over once through this tool and then "
        "dropped, 'delivered through a System Event' means the event prompt "
        "already carried the result and it can no longer be claimed here "
        "(both are spent), while 'unknown' means no task with that handle "
        "was ever issued. handle may be the bare bg token or the whole "
        "reply sentence that carried it.",
        "background.result",
        "handle",
    ),
)


def _resolve_string_annotations(func: Callable[..., Any]) -> None:
    """Resolve PEP 563 string annotations on *func*'s underlying tool function.

    Evaluates string annotations in the tool module's namespace and rebinds the
    result on the tool and any wrapper. Idempotent; does not change the
    signature or runtime behaviour.

    Args:
        func: Registered callable, possibly a `tool_boundary` wrapper whose
            `__wrapped__` chain leads to the raw tool coroutine.
    """
    raw = inspect.unwrap(func)
    annotations = getattr(raw, "__annotations__", None)
    if not annotations or not any(
        isinstance(value, str) for value in annotations.values()
    ):
        return
    resolved = get_type_hints(raw)
    raw.__annotations__ = resolved
    if func is not raw:
        func.__annotations__ = resolved


def register_builtin_tools(
    tool_manager: ToolManager, context: Optional[ToolContext] = None
) -> list[str]:
    """Register all thirteen built-in tools on *tool_manager* in order.

    Existing registrations under a built-in name are skipped with a warning and
    left untouched. Each tool's JSON Schema is derived from its function
    signature after resolving any string annotations.

    Args:
        tool_manager: Registry to publish the tools onto.
        context: Optional `ToolContext` to install with `set_current`. When
            given and its `tool_manager` is unset, sets it to *tool_manager*.
            When `None`, nothing is installed and `current` creates a default
            lazily.

    Returns:
        The thirteen attempted names in registration order, including names
        skipped because they were already taken.
    """
    if context is not None:
        if context.tool_manager is None:
            context.tool_manager = tool_manager
        set_current(context)

    attempted: list[str] = []
    for entry in _BUILTIN_TOOLS:
        name, func, human_doc, agent_doc, display_action, display_param = entry
        # Resolved for every tool, skipped or not: the annotation fixup is
        # idempotent and global to the function object, and leaving it
        # dependent on the registration outcome would make the schema
        # readability of a tool depend on which manager it met first.
        _resolve_string_annotations(func)
        if tool_manager.get_spec(name) is not None:
            logger.warning(
                "Skipping built-in tool '{}': a tool is already registered "
                "under that name and built-ins never overwrite; the "
                "existing registration is left in place.",
                name,
            )
        else:
            tool_manager.register(
                func,
                name=name,
                human_doc=human_doc,
                agent_doc=agent_doc,
                display_action=display_action,
                display_param=display_param,
            )
        attempted.append(name)
    return attempted
