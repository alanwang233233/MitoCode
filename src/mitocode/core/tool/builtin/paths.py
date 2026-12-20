"""Resolve built-in file paths and enforce the workspace approval gate.

`resolve` is the single containment chokepoint for file tools and returns
`(path, None)` for allowed paths or `(None, error)` for refusals, consulting
the approver only on escapes. With no workspace there is no boundary and the
approver is never consulted.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

from mitocode.core.tool.builtin.approval import ApprovalDecision, ApprovalRequest
from mitocode.core.tool.builtin.context import ToolContext


def _resolve_best_effort(candidate: Path) -> Path:
    """Return *candidate* with `..` and symlinks collapsed, or *candidate*.

    Args:
        candidate: An absolute path already joined to the root; not validated.

    Returns:
        The fully resolved path, or `candidate` unchanged if resolution fails
        with `OSError`, `RuntimeError`, or `ValueError`. Never raises.
    """
    try:
        return candidate.resolve()
    except (OSError, RuntimeError, ValueError):
        return candidate


async def resolve(
    ctx: ToolContext, target: Union[str, Path], action: str
) -> Tuple[Optional[Path], Optional[str]]:
    """Resolve *target* and return it only if it may be operated on.

    The single approval chokepoint for file operations. Returns `(path, None)` if
    allowed or `(None, error)` if refused. An in-root path never consults the
    approver; only an escape is submitted as an `ApprovalRequest`.

    Args:
        ctx: Tool context supplying the workspace root and approver.
        target: Path as written by the model. Absolute paths are used as given;
            relative paths are joined to `ctx.root()`.
        action: Operation verb such as `"read"`, `"write"`, `"edit"`, `"glob"`,
            or `"grep"`. Passed to the approver and quoted in the refusal; not
            validated.

    Returns:
        `(path, None)` when the target may be operated on. The path is fully
        resolved except on the no-workspace and approved-escape branches, where
        an unresolvable target is returned un-normalised.

        `(None, error)` when the target may not be operated on. `error` begins
        with `"Error: "`; on denial it names the action, path, and reason, e.g.
        `"Error: read on /etc/hostname was declined: it resolves outside the
        workspace root /proj."`

    Raises:
        TypeError: If `target` is not accepted by `pathlib.Path`.
        MitoCodeWorkspacePathError: If the workspace accepts the target on
            containment but rejects it when resolving.
        FileNotFoundError: From `ctx.root()` when there is no workspace and the
            working directory has been deleted.
        RuntimeError: Propagated if the approver raises.
    """
    root = ctx.root()
    candidate = Path(target)
    if not candidate.is_absolute():
        candidate = root / candidate

    workspace = ctx.workspace
    if workspace is None:
        # No workspace, no boundary, nothing to escape from.  See the module
        # docstring: this is the documented no-workspace behaviour, and it is
        # why the approver below is not reached.
        return _resolve_best_effort(candidate), None

    if workspace.is_within(candidate):
        # The fast path, and the one that carries the ordinary traffic.  No
        # await, no approver, no allocation beyond this tuple.  `is_within` has
        # already answered "inside the root and fully resolvable", so the
        # `resolve_within` below is being asked only for the path itself; its
        # exception carries no information that has not already been used.
        return workspace.resolve_within(candidate), None

    # `is_within` is False: the target escaped the root, or sits inside it yet
    # cannot be used (a symlink loop, an untraversable component).  The single
    # predicate covers both, and collapsing them here is the point: a loop is
    # inside the root, so nothing outside it can be reached through it either
    # way, and an approved loop path fails later at `open()` with a precise
    # `OSError` instead of a refusal that would misreport an in-root path as
    # an escape.
    path = _resolve_best_effort(candidate)
    detail = str(path)
    decision = await ctx.approver.request(
        ApprovalRequest(
            action=action,
            detail=detail,
            reason=f"resolves outside the workspace root {root}",
        )
    )
    if decision is ApprovalDecision.ALLOW:
        return path, None
    # Named on all three axes the model needs: the action, so it knows what was
    # refused, the path, so it knows what to try instead, and the reason, so it
    # knows that "declined" means "outside the workspace" and not "the file is
    # gone" or "the arguments were wrong" — the two other failures a file tool
    # reports in the same shape.
    return None, (
        f"Error: {action} on {detail} was declined: "
        f"it resolves outside the workspace root {root}."
    )
