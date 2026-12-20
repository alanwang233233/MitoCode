"""The ``Bash`` built-in tool for running shell commands in the workspace.

Commands run in the workspace root with stdout/stderr merged; a best-effort
escape scan sends out-of-root commands to the context approver. The scan is a
guardrail against accidents, not a security boundary or sandbox.
"""

import asyncio
import math
import os
import re
import signal
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Optional, Tuple

from mitocode.core.tool.builtin.approval import ApprovalDecision, ApprovalRequest
from mitocode.core.tool.builtin.context import clamp, current
from mitocode.core.tool.builtin.errors import MitoCodeBuiltinToolError, tool_boundary

#: Separator run that ends one shell token and starts the next: whitespace
#: (which includes newlines), ``;``, ``&`` and ``|``.  Splitting on the
#: individual characters subsumes the two-character operators -- ``&&`` is a
#: run of ``&``, ``||`` a run of ``|`` -- and also splits on a single ``&``
#: (a backgrounded job).  Redirections are where the split is only half
#: right.  ``2>&1`` is broken into ``2>`` and ``1``, and no misjudgment
#: follows -- neither fragment is path-shaped, so neither is judged as if it
#: were a path.  The reverse case is a blind spot: a redirection operator
#: *glued* to its target survives the split as one token -- ``echo hi
#: >/etc/passwd`` tokenises to ``>/etc/passwd`` and ``sort 2>/tmp/x`` to
#: ``2>/tmp/x`` -- and a leading ``>`` or digit defeats the absolute-path
#: rule in :func:`scan_for_escape`, so the target is never flagged.  That is
#: not because splitting makes redirections harmless; it is one more shape
#: the scan does not see, same class as a flag with an attached path, and it
#: is listed in the bypass documentation rather than claimed away.
_TOKEN_SEPARATORS = re.compile(r"[;&|\s]+")

#: Seconds to wait for a killed process group to release its output pipes
#: before giving up on collecting its final output.  Generous, because the
#: group has just been SIGKILLed and pipes close the moment every holder
#: dies -- but bounded, so a grandchild that escaped into a session of its
#: own and inherited the pipe cannot hold the timeout path open forever.
#: The kill itself has already happened either way; this bounds only the
#: collection of the dead command's last words.
_REAP_WAIT_SECONDS = 5.0


def _kill_group(pid: int) -> None:
    """Kill the process group led by *pid*, best effort.

    On POSIX signals the whole group with ``SIGKILL``; on Windows terminates
    the process tree via `_kill_tree_windows`. ``OSError`` is ignored.

    Args:
        pid: Pid of the shell whose group should die.
    """
    if sys.platform == "win32":
        _kill_tree_windows(pid)
        return
    try:
        os.killpg(os.getpgid(pid), signal.SIGKILL)
    except OSError:
        pass


def _kill_tree_windows(pid: int) -> None:
    """Terminate the process tree rooted at *pid* on Windows, best effort.

    Args:
        pid: Pid of the process whose tree should die.
    """
    try:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            check=False,
            capture_output=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        os.kill(pid, signal.SIGTERM)
    except OSError:
        pass


def _first_separator(token: str) -> int:
    """Index of the first path separator in *token*, or ``-1`` if it has none.

    Both separators count.  A Windows command line uses ``\\``, and a token
    carrying one is path-shaped there, so the option/env exemption has to
    recognise it too -- otherwise ``--file=C:\\x`` reads as a path on
    Windows and as an option on POSIX, and the two platforms disagree.

    Args:
        token: The token to inspect.

    Returns:
        The index of the earliest ``/`` or ``\\``, or ``-1`` when it has
        neither.
    """
    slash = token.find("/")
    backslash = token.find("\\")
    if slash == -1:
        return backslash
    if backslash == -1:
        return slash
    return min(slash, backslash)


def _is_absolute_path(token: str) -> bool:
    """Return whether *token* is an absolute path on POSIX or Windows.

    Args:
        token: Token to inspect.

    Returns:
        True when absolute under either path spelling.
    """
    windows = PureWindowsPath(token)
    return (
        PurePosixPath(token).is_absolute()
        or windows.is_absolute()
        # A rooted-but-driveless Windows path ("\\x") is absolute against
        # whatever drive happens to be current.
        or bool(windows.root)
    )


def scan_for_escape(command: str, root: Path) -> Optional[str]:
    """Return the first token in *command* that appears to escape *root*.

    This is a guardrail against accidental escapes, not a security boundary or
    sandbox. Tokens are split on whitespace and shell separators; returns the
    first token that starts with ``~``, is ``..`` or starts with ``../`` or
    ``..\\``, or names an absolute path resolving outside *root*. Option and
    environment assignments (``key=value``) are skipped. An unresolvable
    absolute path is flagged.

    Args:
        command: Shell command line as written.
        root: Workspace root; resolved before comparison.

    Returns:
        The flagged token, or ``None`` when nothing was flagged.
    """
    try:
        resolved_root = root.resolve()
    except (OSError, RuntimeError, ValueError):
        # Same fallibility as paths._resolve_best_effort: resolve() raises on
        # a symlink loop (before 3.13), an untraversable component, or an
        # embedded NUL.  Comparing against the un-normalised root is then the
        # honest option; it can only make the scan *more* likely to flag,
        # never less.
        resolved_root = root
    for token in _TOKEN_SEPARATORS.split(command):
        if not token:
            # Adjacent separators produce empty tokens; they name nothing.
            continue
        if token.startswith("~"):
            return token
        if token == ".." or token.startswith("../") or token.startswith("..\\"):
            return token
        equals = token.find("=")
        separator = _first_separator(token)
        if equals != -1 and (separator == -1 or equals < separator):
            # `--file=/tmp/x` or `FOO=/tmp/x`: an option or an environment
            # assignment, not a path.  The path rules do not apply to it.
            continue
        if _is_absolute_path(token):
            try:
                candidate = Path(token).resolve()
            except (OSError, RuntimeError, ValueError):
                # Unresolvable absolute path: flag it and let the approver
                # decide, rather than silently passing the odd case through.
                return token
            if not candidate.is_relative_to(resolved_root):
                return token
    return None


#: Largest ceiling :func:`bash` will hand to the subprocess, in
#: milliseconds.  One hour: longer than any single command this harness
#: expects to host, short enough that a wedged call cannot pin an agent
#: session open past the working day.
MAX_TIMEOUT_MS = 3_600_000


def _resolve_timeout(timeout: Any) -> Tuple[int, Optional[str]]:
    """Normalise and bound the model-supplied timeout in milliseconds.

    ``None`` or a non-positive value uses the default (120 000 ms); values
    above `MAX_TIMEOUT_MS` are clamped with a note; booleans, non-numbers,
    and non-finite floats are refused.

    Args:
        timeout: Requested ceiling in milliseconds.

    Returns:
        ``(timeout_ms, note)`` where *note* is a prose sentence when clamped,
        otherwise ``None``.

    Raises:
        MitoCodeBuiltinToolError: If *timeout* is not a usable finite number.
    """
    if timeout is None:
        return 120_000, None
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
                "timeout must be a finite number of milliseconds; got "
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
        # Zero or negative means "no explicit ceiling" -- fall back to the
        # default so the model doesn't have to specify a timeout for quick
        # commands.  This matches the signature default.
        return 120_000, None
    if value > MAX_TIMEOUT_MS:
        return (
            MAX_TIMEOUT_MS,
            (
                f"The requested ceiling of {value} ms was clamped to "
                f"{MAX_TIMEOUT_MS} ms (one hour), the largest ceiling Bash "
                "grants."
            ),
        )
    return value, None


def _with_note(text: str, note: Optional[str]) -> str:
    """Append *note* to a reply on its own paragraph, when there is one.

    Args:
        text: The reply the tool is about to return.
        note: The clamp note from :func:`_resolve_timeout`, or ``None`` when
            the ceiling the model asked for is the ceiling in force.

    Returns:
        *text* unchanged when *note* is ``None``; otherwise *text* followed
        by a blank line and *note*.
    """
    return f"{text}\n\n{note}" if note is not None else text


@tool_boundary
async def bash(command: str, timeout: int = 120_000) -> str:
    """Run *command* in the workspace root and return its combined output.

    Runs under the system shell with stdin attached to ``DEVNULL`` and
    stdout/stderr merged. When the context has a workspace, `scan_for_escape`
    runs first; a flagged command is sent to the context approver once and its
    verdict is authoritative. On timeout or cancellation the whole process
    group is killed.

    Args:
        command: Shell command line to run.
        timeout: Timeout in milliseconds. Non-positive values use the default
            (120 000 ms); values above `MAX_TIMEOUT_MS` are clamped and a
            note is appended to the reply.

    Returns:
        Merged stdout and stderr decoded with ``errors="replace"``, clamped
        to `ToolContext.max_output_chars`. Non-zero exits append
        ``"[exit code: N]"`` without an ``"Error: "`` prefix. A refused
        escape or timeout returns an ``"Error: ..."`` string; a clamped
        timeout adds a note to either reply. Cancellation is re-raised after
        killing the process group.
    """
    ctx = current()
    root = ctx.root()

    # Normalise and clamp the timeout before anything else; this prevents
    # infinite or absurd ceilings from reaching wait_for and hanging the turn.
    try:
        timeout_ms, timeout_note = _resolve_timeout(timeout)
    except MitoCodeBuiltinToolError as exc:
        return f"Error: {exc}"

    if ctx.workspace is not None:
        flagged = scan_for_escape(command, root)
        if flagged is not None:
            decision = await ctx.approver.request(
                ApprovalRequest(
                    action="bash",
                    detail=command,
                    reason=(
                        f"the command reaches outside the workspace root "
                        f"{root} (flagged token: {flagged})"
                    ),
                )
            )
            if decision is not ApprovalDecision.ALLOW:
                # The approver's DENY is the refusal: one sentence naming the
                # command, the root it was supposed to stay inside, and the
                # token that tripped the scan -- the three things the model
                # needs to route around it.
                return (
                    f"Error: bash on {command} was declined: it reaches "
                    f"outside the workspace root {root} "
                    f"(flagged token: {flagged})."
                )

    proc = await asyncio.create_subprocess_shell(
        command,
        cwd=str(root),
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        start_new_session=True,
    )
    # The reader is a task created exactly once, and the first timeout is
    # aimed at a shield around it: on expiry the shield is cancelled while
    # the reader keeps running, the group is killed, and the SAME reader is
    # awaited once more to collect whatever the command printed before it
    # died.  Re-entering communicate() after a cancelled first attempt is
    # not something the asyncio contract promises, so it is never done.
    communicate = asyncio.create_task(proc.communicate())
    try:
        stdout_bytes, _ = await asyncio.wait_for(
            asyncio.shield(communicate), timeout_ms / 1000
        )
    except asyncio.CancelledError:
        # The tool's own task was cancelled -- how AgentRuntime interrupts a
        # running command -- and wait_for cancelled the shield wrapper, not
        # the reader behind it.  Without this handler the cancellation would
        # propagate with nothing signalling the group: the shell and every
        # child it spawned would keep running detached from the tool, the
        # exact stray-leaking failure the timeout path exists to prevent.
        # Kill first, consume the orphaned reader, then re-raise; swallowing
        # the cancellation instead would make a cancelled turn uncancellable,
        # the same bug class errors.py exists to prevent.
        _kill_group(proc.pid)
        # The reader survived the shield's cancellation and is still running;
        # cancel it so no task lingers pending on a loop that may be shutting
        # down.  Its partial output is deliberately dropped -- a cancellation
        # carries no result to attach it to -- and whatever ends the reader
        # (its own cancellation, an unexpected error, even a second
        # cancellation of this task arriving mid-await) must not replace the
        # cancellation about to be re-raised: cleanup never outranks the
        # signal.
        communicate.cancel()
        try:
            await communicate
        except BaseException:  # pylint: disable=broad-exception-caught
            pass
        raise
    except asyncio.TimeoutError:
        _kill_group(proc.pid)
        partial = b""
        try:
            partial, _ = await asyncio.wait_for(communicate, _REAP_WAIT_SECONDS)
        except asyncio.TimeoutError:
            # wait_for has cancelled the reader: something outside the group
            # still holds the pipes.  The kill has already happened, the
            # asyncio child watcher reaps the process on its own, and waiting
            # behind a stranger would hang the tool a second time.
            pass
        text = partial.decode("utf-8", errors="replace")
        if text.strip():
            return _with_note(
                f"Error: bash timed out after {timeout_ms} ms: {command}. "
                "The process group was killed; its output up to then:\n\n"
                + clamp(text, ctx.max_output_chars),
                timeout_note,
            )
        return _with_note(
            f"Error: bash timed out after {timeout_ms} ms: {command}. "
            "The process group was killed.",
            timeout_note,
        )

    text = stdout_bytes.decode("utf-8", errors="replace")
    returncode = proc.returncode
    if returncode is not None and returncode != 0:
        # Appended before clamping, and clamp keeps both ends, so the marker
        # survives even a full output budget -- a model must never have to
        # guess whether a command it cannot see the end of failed.  The
        # child's own trailing newline is dropped so the marker sits one
        # blank line under the last line of output, not two.
        text = text.rstrip("\n") + f"\n\n[exit code: {returncode}]"
    return _with_note(clamp(text, ctx.max_output_chars), timeout_note)
