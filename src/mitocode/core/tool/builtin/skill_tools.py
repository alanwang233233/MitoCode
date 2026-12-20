"""The built-in ``Skill`` tool for loading Agent Skill instructions by name.

Serves a skill's instruction body from the discovered catalogue, returning
``"Error: ..."`` prose for a missing manager, unknown name, or unreadable
skill.
"""

from __future__ import annotations

from mitocode.core.exception.mitocode_exception import MitoCodeSkillError
from mitocode.core.tool.builtin.context import clamp, current
from mitocode.core.tool.builtin.errors import tool_boundary


@tool_boundary
async def use_skill(name: str) -> str:
    """Return the instruction body of the named skill.

    Args:
        name: A skill name as listed in the system prompt's skills section
            (or shown by ``/skills``).

    Returns:
        The skill's instruction body, clamped to the context's output
        budget, or an ``"Error: ..."`` message: no skills manager is wired,
        the name is unknown (with the available names listed, or an explicit
        "none installed" when the catalogue is empty), or the skill's file
        could no longer be read.
    """
    manager = current().skills_manager
    if manager is None:
        return "Error: no skills are installed."

    if manager.get(name) is None:
        available = [skill.name for skill in manager.list_skills()]
        if not available:
            return f"Error: unknown skill '{name}'. No skills are installed."
        return (
            f"Error: unknown skill '{name}'. Available skills: "
            f"{', '.join(available)}."
        )

    try:
        body = await manager.read_skill(name)
    except MitoCodeSkillError as exc:
        return f"Error: could not load skill '{name}': {exc}"
    return clamp(body, current().max_output_chars)
