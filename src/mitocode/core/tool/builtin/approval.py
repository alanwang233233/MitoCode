"""Approval protocol for built-in tool operations outside the workspace root.

An `Approver` decides whether an out-of-root operation may proceed. Denials are
returned to the model as refusal strings rather than raised as exceptions.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable


class ApprovalDecision(Enum):
    """Decision returned by an `Approver` for an `ApprovalRequest`.

    The string values are the wire/log form. ``str(ApprovalDecision.DENY)`` is
    ``"ApprovalDecision.DENY"``; interpolate ``.value`` for the plain word.
    """

    ALLOW = "allow"
    DENY = "deny"


@dataclass
class ApprovalRequest:
    """A single operation outside the workspace root needing an approval verdict.

    Attributes:
        action: Operation kind: ``"bash"``, ``"read"``, ``"write"``, or
            ``"edit"``.
        detail: The command line or resolved absolute path being attempted.
        reason: Human-readable reason approval is required.
    """

    action: str
    detail: str
    reason: str


@runtime_checkable
class Approver(Protocol):  # pylint: disable=too-few-public-methods
    """Protocol for objects that decide whether an out-of-root operation proceeds.

    Any object with an async ``request`` method qualifies. ``isinstance``
    checks only for attribute presence, not signature or awaitability.
    """

    async def request(  # pylint: disable=unnecessary-ellipsis
        self, req: ApprovalRequest
    ) -> ApprovalDecision:
        """Return the verdict for ``req``.

        Args:
            req: The operation awaiting a verdict.

        Returns:
            ``ApprovalDecision.ALLOW`` to let the operation proceed, or
            ``ApprovalDecision.DENY`` to refuse it.  Implementations return the
            decision itself and do not raise; turning a ``DENY`` into the refusal
            string the model reads is the call site's job.
        """
        # `...` is required by pyright and flagged by pylint above; keep both.
        ...


class AlwaysAllow:  # pylint: disable=too-few-public-methods
    """Default approver that allows every request.

    Only consulted when an operation escapes the workspace root.
    """

    async def request(  # pylint: disable=unused-argument
        self, req: ApprovalRequest
    ) -> ApprovalDecision:
        """Return ``ApprovalDecision.ALLOW`` without inspecting ``req``.

        Args:
            req: The operation awaiting a verdict.  Ignored: the point of this
                implementation is that the verdict does not depend on it.

        Returns:
            Always ``ApprovalDecision.ALLOW``.
        """
        return ApprovalDecision.ALLOW


class DenyAll:  # pylint: disable=too-few-public-methods
    """An approver that refuses every request.

    The test double.  Refusing everything makes the denial branch of every
    call site reachable in one line — a test can prove that a ``Bash`` escaping
    the root is actually blocked, and that the model receives a refusal string
    naming the request, without needing to mock an interactive dialog or stub a
    prompt that the shipped default never shows.  It is also the safe value to
    fall back to when an approver is missing or misconfigured.
    """

    async def request(  # pylint: disable=unused-argument
        self, req: ApprovalRequest
    ) -> ApprovalDecision:
        """Return ``ApprovalDecision.DENY`` without inspecting ``req``.

        Args:
            req: The operation awaiting a verdict.  Ignored: every request is
                refused.

        Returns:
            Always ``ApprovalDecision.DENY``.
        """
        return ApprovalDecision.DENY
