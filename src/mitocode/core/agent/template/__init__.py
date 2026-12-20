"""Declarative agent template parsing, discovery, and application."""

from mitocode.core.agent.template.template import (
    WORKSPACE_PLACEHOLDER,
    AgentTemplate,
    TemplateDocument,
    TemplateIssue,
    TemplateRoot,
    builtin_templates_dir,
    render_text,
)
from mitocode.core.agent.template.template_json import (
    MAX_TEMPLATE_FILE_BYTES,
    parse_template_json,
)
from mitocode.core.agent.template.template_manager import AgentTemplateManager

__all__ = [
    "MAX_TEMPLATE_FILE_BYTES",
    "WORKSPACE_PLACEHOLDER",
    "AgentTemplate",
    "AgentTemplateManager",
    "TemplateDocument",
    "TemplateIssue",
    "TemplateRoot",
    "builtin_templates_dir",
    "parse_template_json",
    "render_text",
]
