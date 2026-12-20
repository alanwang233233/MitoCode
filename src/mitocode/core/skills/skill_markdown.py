"""Parsing and validation of SKILL.md frontmatter and instruction body.

`split_frontmatter` separates raw frontmatter from the body without
validation; `parse_skill_markdown` validates all documented fields according
to the open Agent Skills convention.
"""

import re
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

from mitocode.core.exception.mitocode_exception import MitoCodeSkillDefinitionError

#: Skill names are lowercase alphanumeric words joined by single hyphens.
#: Matched with :func:`re.fullmatch` — an ``$``-anchored :meth:`re.Pattern.match`
#: would admit a single trailing newline, which ``$`` accepts.
_NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

#: Longest accepted ``name`` value, in characters.
_MAX_NAME_LENGTH = 64

#: Longest accepted ``description`` value, in characters after stripping.
_MAX_DESCRIPTION_LENGTH = 1024


@dataclass(frozen=True)
class SkillFrontmatter:
    """Validated frontmatter of one SKILL.md plus its instruction body.

    Attributes:
        name: ``name`` field; matches ``^[a-z0-9]+(-[a-z0-9]+)*$``, is at most
            64 characters, and equals ``expected_name`` when one was given.
        description: ``description`` field collapsed to one whitespace-normalised
            line; 1..1024 characters after collapsing.
        license: ``license`` field; ``""`` when absent.
        allowed_tools: ``allowed-tools`` field split on commas, tokens
            stripped and empty tokens dropped; empty when absent.
        metadata: ``metadata`` field as a string-to-string mapping; empty when
            absent.
        body: Text below the frontmatter block with leading and trailing
            empty lines stripped.  May be empty.
    """

    name: str
    description: str
    license: str
    allowed_tools: Tuple[str, ...]
    metadata: Mapping[str, str]
    body: str


def split_frontmatter(text: str) -> Tuple[Optional[str], str]:
    """Split raw SKILL.md text into frontmatter and body without validation.

    The frontmatter block must open on the first line with a line rstripping to
    ``---`` and close with the next such line; an unclosed block counts as no
    frontmatter. CRLF is accepted, and returned frontmatter is joined with
    ``\\n``.

    Args:
        text: Full contents of a SKILL.md file.

    Returns:
        ``(raw_frontmatter, body)``. ``raw_frontmatter`` is the unparsed text
        between the delimiters, or ``None`` when no block exists (with ``body``
        being ``text`` verbatim). ``body`` has leading and trailing empty lines
        stripped.
    """
    # A leading UTF-8 BOM (common from Windows editors) would otherwise make
    # the opening fence invisible and a valid skill read as frontmatter-less.
    lines = text.removeprefix("\ufeff").splitlines()
    if not lines or lines[0].rstrip() != "---":
        return (None, text)

    closing = None
    for index in range(1, len(lines)):
        if lines[index].rstrip() == "---":
            closing = index
            break
    if closing is None:
        return (None, text)

    raw = "\n".join(lines[1:closing])
    body = "\n".join(lines[closing + 1 :]).strip("\n")
    return (raw, body)


def parse_skill_markdown(
    text: str, expected_name: Optional[str] = None
) -> SkillFrontmatter:
    """Parse and validate one SKILL.md file's contents.

    Unknown keys are ignored. Empty optional fields (``license:``,
    ``allowed-tools:``, ``metadata:``) are treated as absent. ``description`` is
    collapsed to one whitespace-normalised line; ``name`` is validated as-is.

    Args:
        text: Full contents of a SKILL.md file.
        expected_name: When given, the frontmatter ``name`` must equal it.

    Returns:
        The validated frontmatter and body.

    Raises:
        MitoCodeSkillDefinitionError: If `text` is not a string, frontmatter is
            missing or invalid YAML, the YAML is not a mapping, ``name``
            (1..64 chars matching ``^[a-z0-9]+(-[a-z0-9]+)*$``) or
            ``description`` (1..1024 chars after whitespace collapsing) is
            missing or invalid, ``name`` differs from `expected_name`, or an
            optional field has the wrong type. Messages name the field and rule
            but never quote values.
    """
    if not isinstance(text, str):
        raise MitoCodeSkillDefinitionError(
            "SKILL.md contents must be a string, got " + type(text).__name__
        )

    raw, body = split_frontmatter(text)
    if raw is None:
        raise MitoCodeSkillDefinitionError(
            "no frontmatter block: the file must open with a '---' line and "
            "close with a second '---' line"
        )

    try:
        parsed = yaml.safe_load(raw)
    except yaml.YAMLError:
        # The dropped cause's own text quotes raw frontmatter lines, and the
        # never-quote promise covers tracebacks too; the field-plus-rule
        # message carries the diagnosis.
        raise MitoCodeSkillDefinitionError("frontmatter is not valid YAML") from None
    if not isinstance(parsed, dict):
        raise MitoCodeSkillDefinitionError(
            "frontmatter must be a YAML mapping, got " + type(parsed).__name__
        )

    name = _require_name(parsed, expected_name)
    description = _require_description(parsed)

    return SkillFrontmatter(
        name=name,
        description=description,
        license=_optional_license(parsed),
        allowed_tools=_optional_allowed_tools(parsed),
        metadata=_optional_metadata(parsed),
        body=body,
    )


def _require_name(parsed: Mapping[str, Any], expected_name: Optional[str]) -> str:
    """Extract and validate the required ``name`` field.

    Args:
        parsed: The frontmatter mapping.
        expected_name: The directory name the field must equal, when known.

    Returns:
        The validated name.

    Raises:
        MitoCodeSkillDefinitionError: If the field is missing, ill-typed,
            outside 1..64 characters, violates the name pattern, or differs
            from *expected_name*.
    """
    if "name" not in parsed:
        raise MitoCodeSkillDefinitionError(
            "frontmatter is missing the required 'name' field"
        )
    name = parsed["name"]
    if not isinstance(name, str):
        raise MitoCodeSkillDefinitionError("frontmatter field 'name' must be a string")
    if not name or len(name) > _MAX_NAME_LENGTH or not _NAME_PATTERN.fullmatch(name):
        raise MitoCodeSkillDefinitionError(
            f"frontmatter field 'name' must be 1..{_MAX_NAME_LENGTH} characters "
            "of lowercase letters, digits and single hyphens, with no leading, "
            "trailing or doubled hyphen"
        )
    if expected_name is not None and name != expected_name:
        raise MitoCodeSkillDefinitionError(
            "frontmatter field 'name' must match the skill directory name "
            f"{expected_name!r}"
        )
    return name


def _require_description(parsed: Mapping[str, Any]) -> str:
    """Extract and validate the required ``description`` field.

    Args:
        parsed: The frontmatter mapping.

    Returns:
        The description, collapsed to one whitespace-normalised line.

    Raises:
        MitoCodeSkillDefinitionError: If the field is missing, ill-typed,
        blank after stripping, or longer than the cap.
    """
    if "description" not in parsed:
        raise MitoCodeSkillDefinitionError(
            "frontmatter is missing the required 'description' field"
        )
    description = parsed["description"]
    if not isinstance(description, str):
        raise MitoCodeSkillDefinitionError(
            "frontmatter field 'description' must be a string"
        )
    # Collapse internal whitespace runs (a YAML ``|`` block is ordinary
    # frontmatter): a description is one catalogue line everywhere it is
    # rendered, most critically in the system prompt's skills section.
    collapsed = " ".join(description.split())
    if not collapsed:
        raise MitoCodeSkillDefinitionError(
            "frontmatter field 'description' must not be empty"
        )
    if len(collapsed) > _MAX_DESCRIPTION_LENGTH:
        raise MitoCodeSkillDefinitionError(
            "frontmatter field 'description' must be at most "
            f"{_MAX_DESCRIPTION_LENGTH} characters"
        )
    return collapsed


def _optional_license(parsed: Mapping[str, Any]) -> str:
    """Extract the optional ``license`` field, treating an empty value as absent.

    Args:
        parsed: The frontmatter mapping.

    Returns:
        The license, or ``""`` when absent.

    Raises:
        MitoCodeSkillDefinitionError: If the field is present with a
            non-string value.
    """
    raw = parsed.get("license")
    if raw is None:
        return ""
    if not isinstance(raw, str):
        raise MitoCodeSkillDefinitionError(
            "frontmatter field 'license' must be a string"
        )
    return raw


def _optional_allowed_tools(parsed: Mapping[str, Any]) -> Tuple[str, ...]:
    """Extract the optional ``allowed-tools`` field.

    Args:
        parsed: The frontmatter mapping.

    Returns:
        One token per tool, with surrounding whitespace stripped and empty
        tokens dropped; empty when the field is absent.

    Raises:
        MitoCodeSkillDefinitionError: If the field is neither a
            comma-separated string nor a list of strings.
    """
    raw = parsed.get("allowed-tools")
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(token.strip() for token in raw.split(",") if token.strip())
    if isinstance(raw, list):
        if not all(isinstance(item, str) for item in raw):
            raise MitoCodeSkillDefinitionError(
                "frontmatter field 'allowed-tools' must be a comma-separated "
                "string or a list of strings"
            )
        return tuple(item.strip() for item in raw if item.strip())
    raise MitoCodeSkillDefinitionError(
        "frontmatter field 'allowed-tools' must be a comma-separated string "
        "or a list of strings"
    )


def _optional_metadata(parsed: Mapping[str, Any]) -> Dict[str, str]:
    """Extract the optional ``metadata`` field as an owned string-to-string dict.

    Args:
        parsed: The frontmatter mapping.

    Returns:
        A fresh mapping of the metadata entries; empty when the field is
        absent.

    Raises:
        MitoCodeSkillDefinitionError: If the field is present but is not a
            mapping, or holds a key or value that is not a string.
    """
    raw = parsed.get("metadata")
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise MitoCodeSkillDefinitionError(
            "frontmatter field 'metadata' must be a mapping of string to string"
        )
    metadata: Dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise MitoCodeSkillDefinitionError(
                "frontmatter field 'metadata' must map strings to strings"
            )
        metadata[key] = value
    return metadata
