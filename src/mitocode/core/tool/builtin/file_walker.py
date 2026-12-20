"""Shared file-walking utilities for the Glob and Grep tools.

Provides the minimal `.gitignore` matcher `_Ignore`, the sorted walker
`_iter_files`, and binary-detection and path-rendering helpers.
"""

import os
from fnmatch import fnmatch
from pathlib import Path
from typing import Iterator, List, Sequence, Tuple

#: Directories never entered, whatever the pattern or the ``.gitignore`` says.
#: These are version-control internals and bytecode caches: nothing an agent
#: reads there is useful, and walking them is pure cost.
ALWAYS_SKIP_DIRECTORIES = frozenset({".git", ".hg", ".svn", "__pycache__"})

#: How many leading bytes :func:`_is_binary` inspects for a NUL byte.  Eight
#: kilobytes is enough for the magic numbers of every common binary format
#: while keeping the sniff cheap on a large tree.
BINARY_SNIFF_BYTES = 8192

#: One parsed line of a ``.gitignore``: the fnmatch pattern, and whether the
#: line was negated with a leading ``!``.
IgnoreRule = Tuple[str, bool]


class _Ignore:  # pylint: disable=too-few-public-methods
    """Minimal `.gitignore` matcher shared by Glob and Grep.

    Holds `(pattern, negated)` pairs from a single `.gitignore` at a walk root.
    Bare patterns match basenames; patterns containing `/` match the relative
    posix path. Supports no nested files, `**`, directory-only rules, or
    anchoring.

    Attributes:
        prune_hidden_dirs: Whether dot-directories are pruned during the walk.
    """

    def __init__(
        self, patterns: Sequence[IgnoreRule] = (), prune_hidden_dirs: bool = True
    ) -> None:
        """Store the rules and the hidden-directory policy.

        Args:
            patterns: The ``(pattern, negated)`` pairs, in file order; later
                pairs override earlier ones.
            prune_hidden_dirs: Whether dot-directories are pruned.  See the
                class docstring.
        """
        self._patterns: List[IgnoreRule] = list(patterns)
        self.prune_hidden_dirs = prune_hidden_dirs

    def with_hidden_directories(self) -> "_Ignore":
        """Return a copy that walks dot-directories instead of pruning them.

        Returns:
            A new :class:`_Ignore` carrying the same rules with
            ``prune_hidden_dirs`` cleared.  A copy, not a mutation, because
            whether hidden directories are walked is a per-request decision
            and must not leak into a matcher another request reuses.
        """
        return _Ignore(self._patterns, prune_hidden_dirs=False)

    def excludes(self, rel_path: str, name: str) -> bool:
        """Return whether a path is excluded, with the last matching rule winning.

        A pattern containing `/` is matched against `rel_path`; a bare pattern is
        matched against `name`.

        Args:
            rel_path: Candidate path relative to the walk root, in posix form.
            name: Candidate basename.

        Returns:
            True when the last matching rule excludes the candidate, False when no
            rule matches or the last match is negated.
        """
        excluded = False
        for pattern, negated in self._patterns:
            if "/" in pattern:
                hit = fnmatch(rel_path, pattern)
            else:
                hit = fnmatch(name, pattern)
            if hit:
                excluded = not negated
        return excluded


def _load_ignore(root: Path) -> _Ignore:
    """Parse the `.gitignore` at *root*, or return an empty matcher.

    Only the root `.gitignore` is read. Blank lines and `#` comments are skipped;
    a leading `!` marks a negation. Read failures yield an empty matcher.

    Args:
        root: Walk root whose `.gitignore` should be loaded.

    Returns:
        An `_Ignore` with one rule per meaningful line, in file order.
    """
    rules: List[IgnoreRule] = []
    try:
        raw = (root / ".gitignore").read_text(encoding="utf-8", errors="replace")
    except (OSError, ValueError):
        # No file, unreadable file, or a path that cannot even be opened:
        # the minimal matcher answers "nothing is excluded" rather than
        # failing the whole walk over an optional hint file.
        return _Ignore(rules)
    for raw_line in raw.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        if negated:
            line = line[1:].strip()
        if not line:
            continue
        rules.append((line, negated))
    return _Ignore(rules)


def _is_binary(data: bytes) -> bool:
    """Report whether *data* is binary, detected by a NUL byte.

    Args:
        data: Bytes to sniff, normally the first `BINARY_SNIFF_BYTES` bytes of a
            file.

    Returns:
        True when `b"\\x00"` appears within the first `BINARY_SNIFF_BYTES` bytes,
        False otherwise.
    """
    return b"\x00" in data[:BINARY_SNIFF_BYTES]


def _rel_posix(path: Path, root: Path) -> str:
    """Return *path* relative to *root* as a posix-style string.

    Used both for gitignore matching inside the walk and for rendering
    paths in output and error messages, so a model always sees the same
    shape it used to ask for the file.

    Args:
        path: The path to render, normally resolved and absolute.
        root: The root to render against -- the walk root for matching, the
            workspace root for display.

    Returns:
        ``src/a.py``-style text when *path* is inside *root*.  Falls back to
        the absolute path when it is not -- possible only if the tree changed
        mid-walk, or when *path* is an approved escape and genuinely lives
        outside the root -- so no caller ever sees a wrong relative form.
    """
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _iter_files(root: Path, ignore: _Ignore) -> Iterator[Path]:
    """Yield every regular file under *root* allowed by *ignore*, sorted.

    Skips `.git`, `.hg`, `.svn`, and `__pycache__`; prunes dot-directories unless
    *ignore* says otherwise; never follows directory symlinks. Files whose
    resolved path escapes *root* and non-regular files are skipped. The walk
    completes before the iterator is returned.

    Args:
        root: Directory to walk, normally a resolved absolute path.
        ignore: Matcher from `_load_ignore`, optionally adjusted for hidden
            directories.

    Returns:
        An iterator over matching files, sorted by path.
    """
    try:
        boundary = root.resolve()
    except (OSError, RuntimeError, ValueError):
        boundary = root
    found: List[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        here = Path(dirpath)
        kept: List[str] = []
        for name in dirnames:
            if name in ALWAYS_SKIP_DIRECTORIES:
                continue
            if ignore.prune_hidden_dirs and name.startswith("."):
                continue
            child = here / name
            if ignore.excludes(_rel_posix(child, root), name):
                continue
            kept.append(name)
        # Pruning in place is what stops os.walk from descending; a plain
        # `dirnames = kept` would leave the walk oblivious.
        dirnames[:] = kept
        for name in filenames:
            candidate = here / name
            if ignore.excludes(_rel_posix(candidate, root), name):
                continue
            if not candidate.is_file():
                # Broken symlink, fifo, device: nothing a tool can read.
                continue
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if not resolved.is_relative_to(boundary):
                continue
            found.append(candidate)
    found.sort()
    return iter(found)
