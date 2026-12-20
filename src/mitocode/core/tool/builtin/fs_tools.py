"""File tools: Read, Write, Edit, Glob, and Grep.

Each tool resolves paths through `paths.resolve`, runs blocking I/O in
`asyncio.to_thread`, clamps output with `clamp`, and returns prose errors
beginning with `"Error: "` rather than raising. Single-file tools refuse
non-regular files before reading or writing.
"""

import asyncio
import difflib
import os
import re
import stat
from fnmatch import fnmatch
from pathlib import Path
from typing import List, Literal, Optional, Tuple

from mitocode.core.tool.builtin.context import clamp, current
from mitocode.core.tool.builtin.errors import tool_boundary
from mitocode.core.tool.builtin.file_walker import (
    BINARY_SNIFF_BYTES,
    _is_binary,
    _iter_files,
    _load_ignore,
    _rel_posix,
)
from mitocode.core.tool.builtin.paths import resolve

#: The byte cap on a whole-file Read.  ``read``'s ``limit`` caps *lines* and
#: is applied only after the file is in memory, so on its own a read of a
#: multi-gigabyte file would be loaded whole and then sliced down to a few
#: thousand lines.  A regular file whose size exceeds this cap is refused
#: from its ``st_size`` alone, before anything is read.  Ten mebibytes is
#: comfortably above any legitimate window -- 2000 lines of even 5 KiB each
#: is 10 MiB -- and bounds a single read's worst case to a fraction of the
#: spike the cap exists to prevent.
MAX_READ_BYTES = 10 * 1024 * 1024


def _kind_noun(mode: int) -> str:
    """Name the filesystem object a ``st_mode`` describes, for refusal prose.

    The tools refuse non-regular files with a sentence that names the object
    rather than the abstraction: "is a named pipe (fifo)" tells the model
    what it hit and implies there is nothing to read, where a bare "not a
    regular file" leaves it guessing between a directory (Glob lists that),
    a fifo (nothing can) and a device.

    Args:
        mode: A ``st_mode`` value from :meth:`pathlib.Path.stat` or
            :meth:`pathlib.Path.lstat`.

    Returns:
        One of ``"a directory"``, ``"a named pipe (fifo)"``, ``"a socket"``,
        ``"a character device"``, ``"a block device"``, ``"a symlink"`` or
        ``"a non-regular file"``.
    """
    if stat.S_ISDIR(mode):
        noun = "a directory"
    elif stat.S_ISFIFO(mode):
        noun = "a named pipe (fifo)"
    elif stat.S_ISSOCK(mode):
        noun = "a socket"
    elif stat.S_ISCHR(mode):
        noun = "a character device"
    elif stat.S_ISBLK(mode):
        noun = "a block device"
    elif stat.S_ISLNK(mode):
        # Reachable only from an lstat: a stat follows links, so a mode from
        # stat() is never S_IFLNK.  Kept for completeness of the noun table.
        noun = "a symlink"
    else:
        noun = "a non-regular file"
    return noun


def _read_sync(  # pylint: disable=too-many-return-statements
    path: Path, display: str, offset: int, limit: int
) -> str:
    """Read *path* and return its lines numbered from 1, or an error string.

    Runs inside `asyncio.to_thread`. Line numbers are absolute and 1-indexed.
    `offset=0` and `offset=1` both start at the first line.

    Args:
        path: Resolved file to read.
        display: Model-spelled path for error messages.
        offset: 1-indexed line to start from; values below 1 start at line 1.
        limit: Maximum number of lines to return; must be at least 1.

    Returns:
        Numbered lines joined with newlines and no trailing newline, or an error
        string beginning `"Error: "`. Refuses non-regular files and files larger
        than `MAX_READ_BYTES`. Never raises.
    """
    if limit <= 0:
        return f"Error: read of {display}: limit must be at least 1, got {limit}."
    try:
        info = path.stat()
    except FileNotFoundError:
        return f"Error: read failed: {display} does not exist."
    except OSError as exc:
        return f"Error: read failed on {display}: {exc}"
    if not stat.S_ISREG(info.st_mode):
        return (
            f"Error: read refused: {display} is {_kind_noun(info.st_mode)}, "
            f"not a regular file; only regular files can be read as text."
        )
    if info.st_size > MAX_READ_BYTES:
        return (
            f"Error: read refused: {display} is {info.st_size} bytes, above "
            f"the {MAX_READ_BYTES}-byte read cap; a file this large is never "
            f"loaded whole."
        )
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        # The stat above saw the file; a deletion in between is the same
        # documented race every other check here shares.
        return f"Error: read failed: {display} does not exist."
    except OSError as exc:
        return f"Error: read failed on {display}: {exc}"
    lines = text.splitlines()
    if not lines:
        return f"Error: {display} is empty; there is nothing to read."
    start = max(offset - 1, 0)
    if start >= len(lines):
        plural = "" if len(lines) == 1 else "s"
        return (
            f"Error: offset {offset} is past the end of {display}: it has "
            f"{len(lines)} line{plural}. Offsets count from 1; use offset 1 "
            f"to start from the first line."
        )
    window = lines[start : start + limit]
    numbered = [
        f"{number}\t{line}" for number, line in enumerate(window, start=start + 1)
    ]
    return "\n".join(numbered)


def _write_sync(path: Path, display: str, content: str) -> str:
    """Create *path* with *content*, refusing to overwrite anything.

    Runs inside `asyncio.to_thread`. Parent directories are created as needed.

    Args:
        path: Resolved file to create.
        display: Model-spelled path for messages.
        content: Exact text to write; empty content creates an empty file.

    Returns:
        A sentence reporting the character count on success, or an error string
        beginning `"Error: "`. Refuses existing paths, including broken
        symlinks, and non-regular files. Never raises.
    """
    if path.is_dir():
        return f"Error: write refused: {display} is a directory."
    if path.exists() and not path.is_file():
        # The stat names the object for the message; if it vanishes between
        # the exists() above and here -- the same race every check in this
        # module shares -- the refusal still fires with a generic noun.
        try:
            kind = _kind_noun(path.stat().st_mode)
        except OSError:
            kind = "a non-regular file"
        return (
            f"Error: write refused: {display} is {kind}, not a regular "
            f"file; Write only creates regular files."
        )
    if path.exists() or path.is_symlink():
        # `is_symlink` too: a broken link reports exists() == False, but
        # writing through it would create the link's target elsewhere --
        # exactly the surprise this tool exists to prevent.
        return (
            f"Error: write refused: {display} already exists. Write never "
            f"overwrites: read the file and use Edit to change it, because "
            f"replacing a whole file to make one change destroys the rest "
            f"without a trace."
        )
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "x", encoding="utf-8") as handle:
            handle.write(content)
    except FileExistsError:
        # The pre-checks above passed an instant ago; a concurrent writer
        # created the target in between.  The exclusive create is the real
        # no-overwrite guarantee -- refuse with the same sentence the
        # pre-check would have produced, never a truncated file.
        return (
            f"Error: write refused: {display} already exists. Write never "
            f"overwrites: read the file and use Edit to change it, because "
            f"replacing a whole file to make one change destroys the rest "
            f"without a trace."
        )
    except OSError as exc:
        return f"Error: write failed on {display}: {exc}"
    return f"Wrote {len(content)} characters to {display}."


def _edit_sync(  # pylint: disable=too-many-return-statements
    path: Path, display: str, old_string: str, new_string: str, replace_all: bool
) -> str:
    """Replace exact occurrences of *old_string* in *path* with *new_string*.

    Runs inside `asyncio.to_thread`. Line endings are preserved.

    Args:
        path: Resolved file to edit.
        display: Model-spelled path for messages.
        old_string: Exact text to find; must be non-empty and differ from
            `new_string`.
        new_string: Replacement text.
        replace_all: Replace every occurrence instead of refusing when the
            match is not unique.

    Returns:
        A sentence describing the replacement, or an error string beginning
        `"Error: "`. On no match, suggests the most similar lines; on multiple
        matches without `replace_all`, reports the count. Never raises.
    """
    if not old_string:
        return f"Error: edit on {display}: old_string must not be empty."
    if old_string == new_string:
        return (
            f"Error: edit on {display}: new_string is identical to "
            f"old_string; nothing would change."
        )
    try:
        info = path.stat()
    except FileNotFoundError:
        return f"Error: edit failed: {display} does not exist."
    except OSError as exc:
        return f"Error: edit failed on {display}: {exc}"
    if not stat.S_ISREG(info.st_mode):
        return (
            f"Error: edit on {display} refused: it is "
            f"{_kind_noun(info.st_mode)}, not a regular file; Edit only "
            f"rewrites regular files."
        )
    try:
        with open(path, encoding="utf-8", newline="") as handle:
            text = handle.read()
    except FileNotFoundError:
        return f"Error: edit failed: {display} does not exist."
    except UnicodeDecodeError:
        return (
            f"Error: edit on {display} failed: the file is not valid UTF-8 "
            f"text; Edit refuses to rewrite a file it cannot decode."
        )
    except OSError as exc:
        return f"Error: edit failed on {display}: {exc}"
    count = text.count(old_string)
    if count == 0:
        lines = text.splitlines()
        if not lines:
            return (
                f"Error: edit on {display}: old_string was not found and "
                f"the file is empty."
            )
        # cutoff=0.0 so the closest lines are always suggested rather than
        # the suggestion vanishing whenever the file is dissimilar; three
        # is enough for the model to recognise the neighbourhood.
        closest = difflib.get_close_matches(old_string, lines, n=3, cutoff=0.0)
        suggestions = ", ".join(f"'{line}'" for line in dict.fromkeys(closest))
        return (
            f"Error: edit on {display}: old_string was not found. The most "
            f"similar existing lines are: {suggestions}. Read the file and "
            f"retry with an exact copy of the text to replace."
        )
    if count > 1 and not replace_all:
        return (
            f"Error: edit on {display}: old_string matches {count} places. "
            f"Include more surrounding text to make it unique, or pass "
            f"replace_all to replace every occurrence."
        )
    # The one replacement.  str.replace, never a scan loop -- see the
    # docstring for why the loop is the bug this line prevents.
    new_text = text.replace(old_string, new_string)
    try:
        with open(path, "w", encoding="utf-8", newline="") as handle:
            handle.write(new_text)
    except OSError as exc:
        return f"Error: edit failed on {display}: {exc}"
    plural = "" if count == 1 else "s"
    return (
        f"Replaced {count} occurrence{plural} in {display}: the file went "
        f"from {len(text.splitlines())} to {len(new_text.splitlines())} lines."
    )


def _glob_sync(
    walk_root: Path, display_root: str, pattern: str, base: Path, include_hidden: bool
) -> str:
    """Walk *walk_root* and list every file matching *pattern*, sorted.

    Runs inside :func:`asyncio.to_thread`; matching follows the rules
    documented on :func:`glob_files`.

    Args:
        walk_root: The resolved directory to walk.
        display_root: The root as the model spelled it, for messages.
        pattern: The fnmatch pattern.  Must be non-empty; the caller checks.
        base: The workspace root, for rendering results the way the model
            spelled them.
        include_hidden: Whether dot-directories are walked -- True when the
            pattern itself starts with a dot.

    Returns:
        The matching paths, one per line, sorted, workspace-relative; or a
        sentence beginning "No files matched" when there are none.  Never
        raises.
    """
    if not walk_root.is_dir():
        if not walk_root.exists():
            return (
                f"Error: glob failed: {display_root} does not exist, so "
                f"there is nothing to walk."
            )
        return (
            f"Error: glob on {display_root} failed: it is not a directory. "
            "Pass the directory to walk as path; to inspect one known file, "
            "Read it instead."
        )
    ignore = _load_ignore(walk_root)
    if include_hidden:
        ignore = ignore.with_hidden_directories()
    matches: List[str] = []
    for candidate in _iter_files(walk_root, ignore):
        if "/" in pattern:
            hit = fnmatch(_rel_posix(candidate, walk_root), pattern)
        else:
            hit = fnmatch(candidate.name, pattern)
        if hit:
            matches.append(_rel_posix(candidate, base))
    if not matches:
        return f"No files matched '{pattern}' under {display_root}."
    matches.sort()
    return "\n".join(matches)


def _line_matches(
    line: str, compiled: Optional[re.Pattern[str]], needle: str, case_insensitive: bool
) -> bool:
    """Report whether one line matches, by regex or by substring fallback.

    Args:
        line: The line to test, without its terminator.
        compiled: The compiled regex, or None when the model's pattern was
            not a valid regex and the caller fell back to a substring match.
        needle: The literal pattern text, lowercased when the search is
            case-insensitive.
        case_insensitive: Whether matching ignores case; only consulted on
            the substring path, because the regex already carries
            ``re.IGNORECASE``.

    Returns:
        True when the line matches.  An invalid regex never raises here:
        the caller compiled it once, failed, and passed None.
    """
    if compiled is not None:
        return compiled.search(line) is not None
    if case_insensitive:
        return needle in line.lower()
    return needle in line


def _mode_entries(
    shown: str, matched: List[Tuple[int, str]], output_mode: str
) -> List[str]:
    """Render one file's matches in the requested output mode.

    Args:
        shown: The file's path as the model spelled it.
        matched: The ``(lineno, line)`` pairs that matched, in file order.
        output_mode: One of the three validated modes; anything else is
            treated as ``count`` -- the caller has rejected unknown modes.

    Returns:
        The output lines contributed by this file: the path once for
        ``files_with_matches``, one ``path:lineno:line`` per match for
        ``content``, or a single ``path:count`` for ``count``.
    """
    if output_mode == "files_with_matches":
        return [shown]
    if output_mode == "content":
        return [f"{shown}:{lineno}:{line}" for lineno, line in matched]
    return [f"{shown}:{len(matched)}"]


def _grep_one_file(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    candidate: Path,
    base: Path,
    glob_filter: str,
    compiled: Optional[re.Pattern[str]],
    needle: str,
    case_insensitive: bool,
    output_mode: str,
) -> List[str]:
    """Match one file and return the output lines it contributes.

    Args:
        candidate: File to examine.
        base: Workspace root for rendering the path.
        glob_filter: Basename fnmatch pattern, or empty for no filtering.
        compiled: Compiled regex, or `None` for substring fallback.
        needle: Literal pattern, lowercased for case-insensitive search.
        case_insensitive: Whether matching ignores case.
        output_mode: One of `"files_with_matches"`, `"content"`, or `"count"`.

    Returns:
        Output lines contributed by this file, or an empty list when skipped or
        unmatched. Binary files are skipped and noted as `[binary]` in content
        mode; files above `MAX_READ_BYTES` are skipped. Never raises.
    """
    if glob_filter and not fnmatch(candidate.name, glob_filter):
        return []
    shown = _rel_posix(candidate, base)
    try:
        with open(candidate, "rb") as handle:
            head = handle.read(BINARY_SNIFF_BYTES)
            if _is_binary(head):
                if output_mode == "content":
                    return [f"{shown}: [binary]"]
                return []
            # Byte cap: refuse files larger than MAX_READ_BYTES before reading
            # the rest, to avoid memory spikes on huge files.  This mirrors the
            # cap in Read.
            if handle.tell() == BINARY_SNIFF_BYTES:
                # We only read the sniff bytes so far; check file size via stat
                stat_result = os.fstat(handle.fileno())
                if stat_result.st_size > MAX_READ_BYTES:
                    if output_mode == "content":
                        return [f"{shown}: [file too large, skipped]"]
                    return []
            data = head + handle.read()
    except OSError:
        return []
    text = data.decode("utf-8", errors="replace")
    matched = [
        (lineno, line)
        for lineno, line in enumerate(text.splitlines(), start=1)
        if _line_matches(line, compiled, needle, case_insensitive)
    ]
    if not matched:
        return []
    return _mode_entries(shown, matched, output_mode)


def _grep_sync(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    walk_root: Path,
    display_root: str,
    pattern: str,
    glob_filter: str,
    output_mode: str,
    head_limit: int,
    case_insensitive: bool,
    base: Path,
    include_hidden: bool,
) -> str:
    """Search files under *walk_root* for *pattern*.

    Runs inside `asyncio.to_thread`. Compiles *pattern* once, falling back to a
    substring match on `re.error`. Stops walking once `head_limit` output lines
    are collected, keeping a sorted prefix.

    Args:
        walk_root: Resolved directory to search.
        display_root: Model-spelled root for messages.
        pattern: Regex, or literal text after fallback.
        glob_filter: Basename fnmatch pattern restricting files, or empty.
        output_mode: One of `"files_with_matches"`, `"content"`, or `"count"`.
        head_limit: Maximum output lines; non-positive yields none.
        case_insensitive: Whether matching ignores case.
        base: Workspace root for rendering paths.
        include_hidden: Whether dot-directories are searched.

    Returns:
        Output lines joined with newlines, or an error string beginning
        `"Error: "` when nothing matches or the directory is invalid. Never
        raises.
    """
    if not walk_root.is_dir():
        if not walk_root.exists():
            return (
                f"Error: grep failed: {display_root} does not exist, so "
                f"there is nothing to search."
            )
        return (
            f"Error: grep on {display_root} failed: it is not a directory. "
            "grep searches the files inside a directory, not one file's "
            "contents; to search a single file, Read it instead, or pass a "
            "directory as path."
        )
    ignore = _load_ignore(walk_root)
    if include_hidden:
        ignore = ignore.with_hidden_directories()
    try:
        compiled: Optional[re.Pattern[str]] = re.compile(
            pattern, re.IGNORECASE if case_insensitive else 0
        )
    except re.error:
        compiled = None
    needle = pattern.lower() if case_insensitive else pattern
    ceiling = max(head_limit, 0)
    entries: List[str] = []
    for candidate in _iter_files(walk_root, ignore):
        entries.extend(
            _grep_one_file(
                candidate,
                base,
                glob_filter,
                compiled,
                needle,
                case_insensitive,
                output_mode,
            )
        )
        if len(entries) >= ceiling:
            # Files arrive in sorted order and each file's output only
            # appends, so once the budget is full no later file can change
            # the kept prefix -- in any mode.  Stop walking instead of
            # scanning the rest of the tree and holding every match in
            # memory only to drop it at the truncation below.
            break
    entries = entries[:ceiling]
    if not entries:
        return f"Error: no matches for '{pattern}' under {display_root}."
    return "\n".join(entries)


@tool_boundary
async def read(file_path: str, offset: int = 0, limit: int = 2000) -> str:
    """Read a text file and return its lines numbered from 1.

    Each line is returned as `"{number}\\t{line}"` with absolute 1-indexed
    numbers. `limit` caps the returned lines, and `MAX_READ_BYTES` caps the file
    size. Non-regular files and files above the byte cap are refused before
    reading.

    Args:
        file_path: File to read, relative to the workspace root or absolute.
            Paths escaping the workspace are decided by the approver once.
        offset: 1-indexed line to start from; values below 1 start at line 1.
            An offset past the end is an error.
        limit: Maximum number of lines to return; must be at least 1.

    Returns:
        Numbered lines joined with newlines, or an error string beginning
        `"Error: "` for a missing file, empty file, offset past the end,
        non-regular-file target, file above the byte cap, or refused path.
        Never raises.
    """
    ctx = current()
    path, error = await resolve(ctx, file_path, "read")
    if path is None:
        return (
            error
            if error is not None
            else "Error: read failed: the path could not be resolved."
        )
    text = await asyncio.to_thread(
        _read_sync, path, _rel_posix(path, ctx.root()), offset, limit
    )
    return clamp(text, ctx.max_output_chars)


@tool_boundary
async def write(file_path: str, content: str) -> str:
    """Create a new file with *content*, refusing to overwrite an existing one.

    Parent directories are created as needed.

    Args:
        file_path: File to create, relative to the workspace root or absolute.
            Paths escaping the workspace are decided by the approver once.
        content: Exact text to write; empty content creates an empty file.

    Returns:
        A sentence reporting the character count on success, or an error string
        beginning `"Error: "` when the file already exists (naming Edit),
        the target is not a regular file, the path is refused, or the write
        fails. Never raises.
    """
    ctx = current()
    path, error = await resolve(ctx, file_path, "write")
    if path is None:
        return (
            error
            if error is not None
            else "Error: write failed: the path could not be resolved."
        )
    text = await asyncio.to_thread(
        _write_sync, path, _rel_posix(path, ctx.root()), content
    )
    return clamp(text, ctx.max_output_chars)


@tool_boundary
async def edit(
    file_path: str, old_string: str, new_string: str, replace_all: bool = False
) -> str:
    """Replace exact text in a file, uniquely unless *replace_all* is set.

    Args:
        file_path: File to edit, relative to the workspace root or absolute.
            Paths escaping the workspace are decided by the approver once.
        old_string: Exact text to find, including indentation; empty strings
            are refused.
        new_string: Replacement text.
        replace_all: Replace every occurrence instead of refusing when the
            match is ambiguous.

    Returns:
        A sentence describing the replacement and line-count change, or an error
        string beginning `"Error: "` when `old_string` is empty or identical to
        `new_string`, no match is found (suggesting similar lines), multiple
        matches exist without `replace_all`, the target is not a regular file,
        or the file is not valid UTF-8. Never raises.
    """
    ctx = current()
    path, error = await resolve(ctx, file_path, "edit")
    if path is None:
        return (
            error
            if error is not None
            else "Error: edit failed: the path could not be resolved."
        )
    text = await asyncio.to_thread(
        _edit_sync,
        path,
        _rel_posix(path, ctx.root()),
        old_string,
        new_string,
        replace_all,
    )
    return clamp(text, ctx.max_output_chars)


@tool_boundary
async def glob_files(pattern: str, path: str = ".") -> str:
    """List files matching an fnmatch pattern, sorted, one per line.

    Walks *path* recursively, skipping version-control and cache directories,
    dot-directories (unless *pattern* starts with a dot), and entries excluded by
    a minimal `.gitignore` at the search root. Patterns without `/` match
    basenames; patterns with `/` match paths relative to the search root. Only
    files are listed.

    Args:
        pattern: fnmatch pattern such as `*.py` or `src/*.py`; must be non-empty.
        path: Directory to search, relative to the workspace root or absolute.
            Defaults to the workspace root. Paths escaping the workspace are
            decided by the approver once.

    Returns:
        Matching paths, sorted and rendered relative to the workspace root, or a
        sentence beginning `"No files matched"` when none match, or an error
        string beginning `"Error: "` for a refused path. Never raises.
    """
    ctx = current()
    search_root, error = await resolve(ctx, path, "glob")
    if search_root is None:
        return (
            error
            if error is not None
            else "Error: glob failed: the path could not be resolved."
        )
    if not pattern:
        return "Error: glob: pattern must not be empty."
    text = await asyncio.to_thread(
        _glob_sync,
        search_root,
        _rel_posix(search_root, ctx.root()),
        pattern,
        ctx.root(),
        pattern.startswith("."),
    )
    return clamp(text, ctx.max_output_chars)


@tool_boundary
async def grep_files(  # pylint: disable=too-many-arguments,too-many-positional-arguments
    pattern: str,
    path: str = ".",
    glob: str = "",
    output_mode: Literal[
        "files_with_matches", "content", "count"
    ] = "files_with_matches",
    head_limit: int = 100,
    case_insensitive: bool = False,
) -> str:
    """Search files under *path* for a regex, one output line per result.

    Walks like Glob, with the same skips, minimal `.gitignore`, and binary and
    symlink guards. Dot-directories are searched only when *pattern* starts with
    a dot. An invalid regex falls back to a literal substring match. When
    nothing matches, returns an error string.

    Files larger than `MAX_READ_BYTES` and non-regular files are skipped.

    Args:
        pattern: Regular expression, or literal text when the regex is invalid;
            must be non-empty.
        path: Directory to search, relative to the workspace root or absolute.
            Defaults to the workspace root. Paths escaping the workspace are
            decided by the approver once.
        glob: Basename fnmatch pattern restricting files read, such as `*.py`;
            empty means no restriction.
        output_mode: `"files_with_matches"` lists each matching path once,
            `"content"` emits `path:lineno:line` per matching line, and `"count"`
            emits `path:n` per matching file.
        head_limit: Maximum number of output lines; non-positive yields none.
            The walk stops early once the budget is full, yielding a sorted
            prefix.
        case_insensitive: Whether matching ignores case.

    Returns:
        Output lines joined with newlines and clamped to the output budget, or
        an error string beginning `"Error: "` when nothing matched, the path was
        refused, `pattern` is empty, or `output_mode` is invalid. Binary files
        are skipped and noted with `[binary]` in content mode.
    """
    ctx = current()
    if output_mode not in ("files_with_matches", "content", "count"):
        # `Literal` keeps the model from ever sending anything else, but a
        # direct call can, and the defence costs one line.
        return (
            f"Error: grep: unknown output_mode {output_mode!r}; use "
            f"'files_with_matches', 'content' or 'count'."
        )
    search_root, error = await resolve(ctx, path, "grep")
    if search_root is None:
        return (
            error
            if error is not None
            else "Error: grep failed: the path could not be resolved."
        )
    if not pattern:
        return "Error: grep: pattern must not be empty."
    text = await asyncio.to_thread(
        _grep_sync,
        search_root,
        _rel_posix(search_root, ctx.root()),
        pattern,
        glob,
        output_mode,
        head_limit,
        case_insensitive,
        ctx.root(),
        pattern.startswith("."),
    )
    return clamp(text, ctx.max_output_chars)
