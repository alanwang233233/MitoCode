"""Tests for the CLI runtime state and the slash-command registry.

Every test drives the real :class:`CliUI` with a ``StringIO`` console and a
scripted prompt session, so nothing here needs a terminal. Orchestrators,
providers, MCP managers and approvers are small fakes defined in this file;
tool registration uses the real :class:`ToolManager`.
"""

import json
import os
import sys
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from rich.console import Console

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from mitocode.cli.args import CliArgs
from mitocode.cli.commands import COMMANDS, Command, CommandResult, dispatch
from mitocode.cli.state import CliState, CommandContext
from mitocode.cli.theme import MITOCODE_THEME
from mitocode.cli.ui import CliUI
from mitocode.core.skills.skill import SkillRoot
from mitocode.core.skills.skills_manager import SkillsManager
from mitocode.core.tool.tool_manager import ToolManager
from mitocode.core.workspace.workspace import Workspace

EXPECTED_COMMANDS = {
    "help",
    "status",
    "model",
    "effort",
    "involved",
    "clear",
    "save",
    "sessions",
    "demo",
    "agents",
    "tools",
    "skills",
    "mcp",
    "permissions",
    "verbose",
    "cost",
    "log",
    "exit",
    "quit",
}


class _FakePromptSession:
    """Replay scripted answers through the ``CliUI.ask`` seam."""

    def __init__(self, answers):
        """Store the answers to return in order.

        Args:
            answers: Answers returned by successive ``prompt_async`` calls.
        """
        self.answers = list(answers)
        self.messages = []

    async def prompt_async(self, message="", **kwargs):
        """Record the prompt and return the next scripted answer.

        Args:
            message: Prompt text shown to the user.
            **kwargs: Ignored prompt options.

        Returns:
            The next scripted answer.
        """
        self.messages.append(message)
        return self.answers.pop(0)


class _FakeOrchestrator:
    """Track session creation and destruction without running agents."""

    def __init__(self, sessions=None, snapshot=None, next_id=7):
        """Build the fake with an optional session map.

        Args:
            sessions: Agent id to session mapping. Defaults to a bare ``Main``.
            snapshot: Tree snapshot returned by ``get_tree_snapshot``.
            next_id: Id returned by ``create_agent``.
        """
        self.sessions = sessions or {0: SimpleNamespace(agent_id=0)}
        self.snapshot = snapshot or [
            {
                "id": 0,
                "name": "Main",
                "state": "idle",
                "parent_id": None,
                "sub_agent_ids": [],
            }
        ]
        self.next_id = next_id
        self.destroyed = []
        self.created = 0
        self.created_kwargs = []

    def get_tree_snapshot(self):
        """Return the configured tree snapshot.

        Returns:
            The list of agent dictionaries.
        """
        return self.snapshot

    def get_session(self, agent_id):
        """Return the session registered under *agent_id*.

        Args:
            agent_id: Numeric agent id.

        Returns:
            The session or ``None``.
        """
        return self.sessions.get(agent_id)

    async def destroy_agent(self, agent_id):
        """Record and forget one session.

        Args:
            agent_id: Session being destroyed.
        """
        self.destroyed.append(agent_id)
        self.sessions.pop(agent_id, None)

    async def create_agent(self, **kwargs):
        """Record a creation request and return the next id.

        The bare session is registered so ``state.main_session()`` resolves
        right after a ``/clear``, exactly as the real orchestrator does.

        Args:
            **kwargs: Session options such as ``name`` and ``description``.

        Returns:
            The configured next agent id.
        """
        self.created += 1
        self.created_kwargs.append(kwargs)
        self.sessions[self.next_id] = SimpleNamespace(agent_id=self.next_id)
        return self.next_id


class _FakeSession:
    """A session exposing just the attributes the commands read."""

    def __init__(self, messages=None, name="Main"):
        """Store the message history and display name.

        Args:
            messages: Internal message blocks to expose.
            name: Session display name.
        """
        self.messages = list(messages or [])
        self.name = name
        self.refresh_calls = 0

    def refresh_tools(self):
        """Count one tool-registry refresh."""
        self.refresh_calls += 1


class _FakeMcp:
    """Record refreshes and expose a fixed status mapping."""

    def __init__(self, statuses=None):
        """Store the status snapshot.

        Args:
            statuses: Server name to status object mapping.
        """
        self.refreshed = []
        self._statuses = statuses or {}

    async def refresh(self, name=None):
        """Record a refresh request.

        Args:
            name: Server to refresh, or ``None`` for all.
        """
        self.refreshed.append(name)

    def status(self):
        """Return the configured status mapping.

        Returns:
            Mapping of server name to status object.
        """
        return self._statuses


class _FakeApprover:
    """Stand-in approver exposing the cache controls commands use."""

    policy = SimpleNamespace(value="ask")

    def __init__(self):
        """Start with one cached always-allow entry."""
        self.cached = [("Bash", "ls")]
        self.reset_calls = 0

    def cached_requests(self):
        """Return the cached requests.

        Returns:
            A set of ``(action, detail)`` pairs.
        """
        return set(self.cached)

    def reset_cache(self):
        """Clear the cache and count the call."""
        self.reset_calls += 1
        self.cached.clear()


class _AsyncWorkspace:
    """In-memory workspace whose dump is a coroutine."""

    def __init__(self, path):
        """Store the paths.

        Args:
            path: Workspace root.
        """
        self.path = Path(path)
        self.config_path = self.path / ".mitocode"
        self.dump_calls = 0
        self.reload_calls = 0
        self.dump_result = True

    async def dump(self):
        """Record and report a successful dump.

        Returns:
            The configured result.
        """
        self.dump_calls += 1
        return self.dump_result

    async def reload(self):
        """Record a reload.

        Returns:
            ``True``.
        """
        self.reload_calls += 1
        return True


def _read_tool(file_path: str) -> str:
    """Representative built-in file-reading tool.

    Args:
        file_path: Path requested by the model.

    Returns:
        An empty file body.
    """
    return ""


def _ctx(  # pylint: disable=too-many-arguments
    tmp_path,
    *,
    answers=None,
    orchestrator=None,
    workspace=None,
    mcp_manager=None,
    approver=None,
    skills_manager=None,
):
    """Build a command context over an in-memory console.

    Args:
        tmp_path: Temporary workspace root from pytest.
        answers: Scripted answers for ``CliUI.ask``.
        orchestrator: Orchestrator fake; a default one is built when omitted.
        workspace: Workspace fake or a real in-memory ``Workspace``.
        mcp_manager: MCP fake, or ``None`` when MCP is disabled.
        approver: Approver fake, or ``None``.
        skills_manager: Skills manager fake or real, or ``None`` when the
            skills feature is absent.

    Returns:
        ``(CommandContext, StringIO)`` where the buffer holds printed output.
    """
    buffer = StringIO()
    console = Console(
        file=buffer, width=200, force_terminal=False, theme=MITOCODE_THEME
    )
    prompt = _FakePromptSession(answers or [])
    ui = CliUI(console, prompt_session=prompt, history_path=tmp_path / "h")
    provider = SimpleNamespace(
        default_model="model-x", model_list=["model-x", "model-y"]
    )
    tool_manager = ToolManager()
    tool_manager.register(
        _read_tool, name="Read", human_doc="Read a file from the workspace"
    )
    active_orchestrator = orchestrator or _FakeOrchestrator()
    active_workspace = workspace or _AsyncWorkspace(tmp_path)
    state = CliState(
        args=CliArgs(workspace=tmp_path),
        workspace=active_workspace,
        tool_manager=tool_manager,
        provider=provider,
        orchestrator=active_orchestrator,
        mcp_manager=mcp_manager,
        skills_manager=skills_manager,
        ui=ui,
        approver=approver,
        log_path=tmp_path / "cli.log",
        main_id=0,
    )
    return CommandContext(state=state, ui=ui, approver=approver), buffer


def test_command_registry_is_complete():
    assert set(COMMANDS) == EXPECTED_COMMANDS
    for name, entry in COMMANDS.items():
        assert entry.name == name
        assert entry.usage.startswith("/")
        assert entry.description
        assert callable(entry.handler)


@pytest.mark.asyncio
async def test_non_slash_returns_none_and_unknown_does_not_exit(tmp_path):
    ctx, buffer = _ctx(tmp_path)

    assert (await dispatch("hello", ctx)) is None

    result = await dispatch("/nope", ctx)
    assert isinstance(result, CommandResult)
    assert result.exit_requested is False
    assert "Unknown command" in buffer.getvalue()
    assert "nope" in buffer.getvalue()


@pytest.mark.asyncio
async def test_exit_and_quit_request_exit(tmp_path):
    ctx, _ = _ctx(tmp_path)

    assert (await dispatch("/exit", ctx)).exit_requested is True
    assert (await dispatch("/quit", ctx)).exit_requested is True


@pytest.mark.asyncio
async def test_handler_failure_is_contained_by_dispatch(tmp_path, monkeypatch):
    ctx, buffer = _ctx(tmp_path)

    async def _boom(context, args):
        raise RuntimeError("boom")

    monkeypatch.setitem(COMMANDS, "boom", Command("boom", "/boom", "Explode.", _boom))

    result = await dispatch("/boom", ctx)

    assert isinstance(result, CommandResult)
    assert result.exit_requested is False
    assert "Command failed: boom" in buffer.getvalue()


@pytest.mark.asyncio
async def test_clear_destroys_and_recreates(tmp_path):
    ctx, buffer = _ctx(tmp_path)
    ctx.state.turn_count = 4
    ctx.state.tool_call_count = 3
    ctx.state.total_chars = 100

    await dispatch("/clear", ctx)

    assert ctx.state.orchestrator.destroyed == [0]
    assert ctx.state.main_id == 7
    assert ctx.state.turn_count == 0
    assert ctx.state.tool_call_count == 0
    assert ctx.state.total_chars == 0
    assert "New session #7" in buffer.getvalue()


@pytest.mark.asyncio
async def test_tools_and_status_include_registry_and_model(tmp_path):
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/tools", ctx)
    await dispatch("/status", ctx)

    text = buffer.getvalue()
    assert "Read" in text and "model-x" in text and "Main" in text
    assert "Read a file" in text


def _write_skill(root, name, description="A test skill."):
    """Create one skill directory under *root* with minimal valid frontmatter."""
    entry = root / name
    entry.mkdir(parents=True)
    (entry / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\n---\nBody.\n",
        encoding="utf-8",
    )
    return entry


async def _discovered_manager(root):
    """Build a real manager over *root* and run one discovery."""
    manager = SkillsManager([SkillRoot("workspace", root)])
    await manager.discover()
    return manager


@pytest.mark.asyncio
async def test_skills_command_lists_the_catalogue(tmp_path):
    """Each discovered skill appears with its name, source and description."""
    root = tmp_path / "skills"
    _write_skill(root, "alpha", "Do alpha things.")
    ctx, buffer = _ctx(tmp_path, skills_manager=await _discovered_manager(root))

    await dispatch("/skills", ctx)

    text = buffer.getvalue()
    assert "alpha" in text
    assert "Do alpha things." in text
    assert "workspace" in text


@pytest.mark.asyncio
async def test_skills_command_without_manager_says_unavailable(tmp_path):
    """No wired skills manager is reported in prose, not an exception."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/skills", ctx)

    assert "not available" in buffer.getvalue()


@pytest.mark.asyncio
async def test_skills_command_refresh_rescans_before_listing(tmp_path):
    """``/skills refresh`` re-scans, so skills added after startup appear."""
    root = tmp_path / "skills"
    root.mkdir(parents=True)
    manager = SkillsManager([SkillRoot("workspace", root)])
    await manager.discover()
    ctx, buffer = _ctx(tmp_path, skills_manager=manager)

    await dispatch("/skills", ctx)
    assert "alpha" not in buffer.getvalue()

    _write_skill(root, "alpha", "Arrived late.")
    await dispatch("/skills refresh", ctx)
    assert "alpha" in buffer.getvalue()
    assert "Arrived late." in buffer.getvalue()


@pytest.mark.asyncio
async def test_skills_command_rejects_unknown_argument(tmp_path):
    """An unrecognised argument gets the usage line."""
    ctx, buffer = _ctx(tmp_path, skills_manager=SkillsManager([]))

    await dispatch("/skills bogus", ctx)

    assert "Usage: /skills [refresh]" in buffer.getvalue()


@pytest.mark.asyncio
async def test_skills_command_refresh_rejects_extra_arguments(tmp_path):
    """Arguments after ``refresh`` get the usage line, not silent ignoring."""
    ctx, buffer = _ctx(tmp_path, skills_manager=SkillsManager([]))

    await dispatch("/skills refresh extra", ctx)

    assert "Usage: /skills [refresh]" in buffer.getvalue()


@pytest.mark.asyncio
async def test_skills_command_warns_about_skipped_entries(tmp_path):
    """Discovery issues surface as a warning next to the table."""
    root = tmp_path / "skills"
    (root / "not-a-skill").mkdir(parents=True)
    _write_skill(root, "alpha")
    ctx, buffer = _ctx(tmp_path, skills_manager=await _discovered_manager(root))

    await dispatch("/skills", ctx)

    text = buffer.getvalue()
    assert "skipped" in text
    assert "alpha" in text


@pytest.mark.asyncio
async def test_skills_command_refresh_failure_is_reported_not_raised(tmp_path):
    """A failing re-scan is reported through the UI and the REPL survives."""

    class _ExplodingManager:
        """Skills-manager stand-in whose discover() always raises."""

        async def discover(self):
            """Raise the scripted failure."""
            raise RuntimeError("scan exploded")

        def list_skills(self):
            """Report an empty catalogue."""
            return ()

        def issues(self):
            """Report no issues."""
            return ()

    ctx, buffer = _ctx(tmp_path, skills_manager=_ExplodingManager())

    await dispatch("/skills refresh", ctx)

    assert "Skills refresh failed" in buffer.getvalue()


@pytest.mark.asyncio
async def test_agents_render_tree_and_last_assistant_message(tmp_path):
    messages = [
        SimpleNamespace(role="assistant", message="first answer"),
        SimpleNamespace(role="user", message="question"),
        SimpleNamespace(role="assistant", message="second answer"),
        SimpleNamespace(role="tool", message="tool output"),
    ]
    session = _FakeSession(messages=messages)
    orchestrator = _FakeOrchestrator(sessions={0: session})
    ctx, buffer = _ctx(tmp_path, orchestrator=orchestrator)

    await dispatch("/agents", ctx)
    await dispatch("/agents 0", ctx)

    text = buffer.getvalue()
    assert "#0" in text and "Main" in text and "idle" in text
    assert "second answer" in text
    assert "first answer" not in text.split("second answer")[0]


@pytest.mark.asyncio
async def test_agents_unknown_id_warns_without_crashing(tmp_path):
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/agents 99", ctx)
    await dispatch("/agents not-a-number", ctx)

    text = buffer.getvalue()
    assert "99" in text
    assert "not-a-number" in text


@pytest.mark.asyncio
async def test_model_switches_from_argument_and_from_prompt(tmp_path):
    ctx, buffer = _ctx(tmp_path, answers=["2"])

    await dispatch("/model model-y", ctx)
    assert ctx.state.provider.default_model == "model-y"

    ctx.state.provider.default_model = "model-x"
    await dispatch("/model", ctx)
    assert ctx.state.provider.default_model == "model-y"

    text = buffer.getvalue()
    assert "1. model-x" in text and "2. model-y" in text
    prompt = getattr(ctx.ui, "_prompt_session")
    assert prompt.messages[-1] == "  Model number or name: "


@pytest.mark.asyncio
async def test_model_rejects_bad_number_and_empty_answer(tmp_path):
    ctx, buffer = _ctx(tmp_path, answers=["9", ""])

    await dispatch("/model", ctx)
    await dispatch("/model", ctx)

    assert ctx.state.provider.default_model == "model-x"
    text = buffer.getvalue()
    assert "out of range" in text.lower()


@pytest.mark.asyncio
async def test_model_switch_registers_unlisted_model(tmp_path):
    """An unlisted name is added to ``model_list`` so ``chat()`` accepts it."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/model model-z", ctx)
    await dispatch("/model model-z", ctx)

    provider = ctx.state.provider
    assert provider.default_model == "model-z"
    assert provider.model_list == ["model-x", "model-y", "model-z"]
    assert buffer.getvalue().count("not in the provider's model list") == 1
    assert "Model set to model-z." in buffer.getvalue()


@pytest.mark.asyncio
async def test_model_switch_from_empty_or_missing_list_registers_choice(tmp_path):
    """A choice against an empty or missing list becomes the whole list."""
    for starting_list in ([], None):
        ctx, buffer = _ctx(tmp_path)
        ctx.state.provider.model_list = starting_list

        await dispatch("/model foo", ctx)

        assert ctx.state.provider.default_model == "foo"
        assert ctx.state.provider.model_list == ["foo"]
        assert "not in the provider's model list" in buffer.getvalue()


@pytest.mark.asyncio
async def test_model_number_pick_leaves_listed_models_unchanged(tmp_path):
    """Picking a listed number never rewrites ``model_list``."""
    ctx, _ = _ctx(tmp_path, answers=["2"])

    await dispatch("/model", ctx)

    assert ctx.state.provider.default_model == "model-y"
    assert ctx.state.provider.model_list == ["model-x", "model-y"]


@pytest.mark.asyncio
async def test_mcp_refresh_calls_manager_and_every_session(tmp_path):
    session = _FakeSession()
    orchestrator = _FakeOrchestrator(sessions={0: session})
    manager = _FakeMcp()
    ctx, buffer = _ctx(tmp_path, orchestrator=orchestrator, mcp_manager=manager)

    await dispatch("/mcp refresh fs", ctx)

    assert manager.refreshed == ["fs"]
    assert session.refresh_calls == 1
    assert "refreshed" in buffer.getvalue().lower()


@pytest.mark.asyncio
async def test_mcp_status_and_disabled_are_not_fatal(tmp_path):
    status = SimpleNamespace(state="connected", error="", tool_count=3)
    ctx, buffer = _ctx(tmp_path, mcp_manager=_FakeMcp({"fs": status}))
    await dispatch("/mcp", ctx)
    assert "fs" in buffer.getvalue() and "connected" in buffer.getvalue()

    disabled, disabled_buffer = _ctx(tmp_path)
    await dispatch("/mcp", disabled)
    await dispatch("/mcp refresh", disabled)
    assert "No MCP" in disabled_buffer.getvalue()


@pytest.mark.asyncio
async def test_permissions_show_policy_and_reset_cache(tmp_path):
    approver = _FakeApprover()
    ctx, buffer = _ctx(tmp_path, approver=approver)

    await dispatch("/permissions", ctx)
    assert "ask" in buffer.getvalue()
    assert "Bash" in buffer.getvalue()

    await dispatch("/permissions reset", ctx)
    assert approver.reset_calls == 1
    assert approver.cached == []


@pytest.mark.asyncio
async def test_verbose_toggles_state_and_ui(tmp_path):
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/verbose", ctx)
    assert ctx.state.verbose is True and ctx.ui.verbose is True

    await dispatch("/verbose", ctx)
    assert ctx.state.verbose is False and ctx.ui.verbose is False
    assert "Verbose" in buffer.getvalue()


@pytest.mark.asyncio
async def test_help_shows_usage_brackets_verbatim(tmp_path):
    """Table cells render usage brackets instead of parsing them as markup."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/help", ctx)

    text = buffer.getvalue()
    assert "/model [name]" in text
    assert "/mcp [refresh [name]]" in text
    assert "/permissions [reset]" in text
    assert "Command failed" not in text


@pytest.mark.asyncio
async def test_status_renders_bracketed_model_verbatim(tmp_path):
    """A model name holding a closing bracket is not parsed as markup."""
    ctx, buffer = _ctx(tmp_path)
    ctx.state.provider.default_model = "model[/x]"

    await dispatch("/status", ctx)

    text = buffer.getvalue()
    assert "model[/x]" in text
    assert "Command failed" not in text


@pytest.mark.asyncio
async def test_permissions_renders_bracketed_cache_entries_verbatim(tmp_path):
    """A cached command containing ``[/tmp/x]`` shows verbatim, without raising."""
    approver = _FakeApprover()
    approver.cached = [("Bash", 'echo "[/tmp/x]"')]
    ctx, buffer = _ctx(tmp_path, approver=approver)

    await dispatch("/permissions", ctx)

    text = buffer.getvalue()
    assert "[/tmp/x]" in text
    assert "Command failed" not in text


@pytest.mark.asyncio
async def test_cost_and_log_report_session_facts(tmp_path):
    session = _FakeSession(
        messages=[SimpleNamespace(message="abcdefgh", content="", parameter={})]
    )
    ctx, buffer = _ctx(tmp_path, orchestrator=_FakeOrchestrator(sessions={0: session}))

    await dispatch("/cost", ctx)
    await dispatch("/log", ctx)

    text = buffer.getvalue()
    assert "Approximate tokens: ~2" in text
    assert str(tmp_path / "cli.log") in text


@pytest.mark.asyncio
async def test_estimate_tokens_counts_message_and_tool_text(tmp_path):
    messages = [
        SimpleNamespace(message="abcdefgh", content="", parameter={}),
        SimpleNamespace(message="", content="1234", parameter={}),
        SimpleNamespace(message="", content="", parameter={"path": "ab"}),
        SimpleNamespace(
            message="", content="", parameter={}, reasoning_content="12345678"
        ),
    ]
    session = _FakeSession(messages=messages)
    ctx = _ctx(tmp_path, orchestrator=_FakeOrchestrator(sessions={0: session}))[0]

    assert ctx.state.estimate_tokens() == 8


@pytest.mark.asyncio
async def test_skills_command_warns_on_issues_even_with_empty_catalogue(tmp_path):
    """A root holding only broken entries still shows the skipped warning."""
    root = tmp_path / "skills"
    (root / "broken").mkdir(parents=True)
    ctx, buffer = _ctx(tmp_path, skills_manager=await _discovered_manager(root))

    await dispatch("/skills", ctx)

    text = buffer.getvalue()
    assert "No skills installed" in text
    assert "skipped" in text


# ---------------------------------------------------------------------------
# /effort and the /status effort row
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_effort_show_set_warn_and_clear(tmp_path):
    """/effort 显示当前值、设置档位、警告放行未知档位、default 清除."""
    ctx, buffer = _ctx(tmp_path, answers=[])
    ctx.state.provider.reasoning_effort = "high"

    await dispatch("/effort", ctx)
    assert "high" in buffer.getvalue()

    await dispatch("/effort low", ctx)
    assert ctx.state.provider.reasoning_effort == "low"

    await dispatch("/effort ultra", ctx)
    assert ctx.state.provider.reasoning_effort == "ultra"
    assert "not a known tier" in buffer.getvalue()

    await dispatch("/effort default", ctx)
    assert ctx.state.provider.reasoning_effort is None


@pytest.mark.asyncio
async def test_status_shows_effort_row(tmp_path):
    """/status 表格包含 effort 行；未设置时按规格显示 default (not sent)."""
    ctx, buffer = _ctx(tmp_path, answers=[])
    ctx.state.provider.reasoning_effort = "high"
    await dispatch("/status", ctx)
    assert "effort" in buffer.getvalue()
    assert "high" in buffer.getvalue()

    ctx2, buffer2 = _ctx(tmp_path, answers=[])
    await dispatch("/status", ctx2)
    assert "not sent" in buffer2.getvalue()


# ---------------------------------------------------------------------------
# /save, /sessions, /demo and the session-aware /clear, /status
# ---------------------------------------------------------------------------


class _FakeManager:
    """Recording stand-in for :class:`~mitocode.cli.sessions.SessionManager`."""

    def __init__(
        self,
        *,
        current_id="20261107T100000Z-aaaaaaaa",
        title="Saved one",
        save_result=None,
        switch_to_result=True,
    ):
        """Configure the scripted identity and outcomes.

        Args:
            current_id: Disk id reported as the current session.
            title: Current title.
            save_result: Path ``save_current`` returns, or ``None``.
            switch_to_result: Whether ``switch_to`` succeeds.
        """
        self.current_id_value = current_id
        self.title_value = title
        self.save_result = save_result
        self.switch_to_result = switch_to_result
        self.saved_calls = []
        self.started_new = []
        self.attached = None
        self.switched_to = []
        self.switch_new_calls = 0
        self.title_calls = 0

    @property
    def current_session_id(self):
        """Return the scripted current disk id."""
        return self.current_id_value

    @property
    def current_title(self):
        """Return the scripted current title."""
        return self.title_value

    async def save_current(self, *, force=False, report_failure=False):
        """Record one save request.

        Args:
            force: Whether the caller forced the write.
            report_failure: Whether failures warn every time.

        Returns:
            The scripted save result path.
        """
        self.saved_calls.append((force, report_failure))
        return self.save_result

    async def start_new_session(self, session):
        """Record a new-session registration."""
        self.started_new.append(session)

    def attach_record(self, record):
        """Record the adopted record."""
        self.attached = record

    def maybe_generate_title(self):
        """Count one title trigger."""
        self.title_calls += 1

    async def shutdown(self):
        """Satisfy the exit path without doing anything."""

    async def switch_to(self, record):
        """Record a switch request and report the scripted outcome.

        Args:
            record: The loaded session document.

        Returns:
            The scripted success flag.
        """
        self.switched_to.append(record)
        if self.switch_to_result:
            self.title_value = str(record.get("title", "") or "")
            return True
        return False

    async def switch_new(self):
        """Record a switch-to-new request and adopt a fresh identity."""
        self.switch_new_calls += 1
        self.current_id_value = "20261107T110000Z-newnew01"
        self.title_value = "New Session"


def _write_session_file(tmp_path, record):
    """Write one session record into *tmp_path*'s sessions directory.

    Args:
        tmp_path: Workspace root.
        record: The schema document to store.

    Returns:
        The written path.
    """
    sessions_dir = tmp_path / ".mitocode" / "sessions"
    sessions_dir.mkdir(parents=True, exist_ok=True)
    path = sessions_dir / f"{record['session_id']}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def _record_for(session_id, *, title="Saved one", updated_at="2026-11-07T10:00:00Z"):
    """Build a minimal valid session record.

    Args:
        session_id: Disk id of the record.
        title: Record title.
        updated_at: ISO timestamp controlling the panel sort order.

    Returns:
        The schema-shaped dict.
    """
    return {
        "schema_version": 1,
        "session_id": session_id,
        "title": title,
        "created_at": "2026-11-07T09:00:00Z",
        "updated_at": updated_at,
        "workspace": "/tmp/w",
        "model": "model-x",
        "main_agent_id": 0,
        "agents": [
            {
                "agent_id": 0,
                "name": "Main",
                "description": "Interactive session",
                "parent_id": None,
                "system_prompt": "",
                "messages": [],
            }
        ],
    }


@pytest.mark.asyncio
async def test_save_notes_id_and_path(tmp_path):
    """/save reports the session id and the written path."""
    manager = _FakeManager(save_result=tmp_path / "s.json")
    ctx, buffer = _ctx(tmp_path)
    ctx.state.session_manager = manager

    await dispatch("/save", ctx)

    assert manager.saved_calls == [(True, True)]
    assert "20261107T100000Z-aaaaaaaa" in buffer.getvalue()
    assert str(tmp_path / "s.json") in buffer.getvalue()


@pytest.mark.asyncio
async def test_save_without_manager_warns(tmp_path):
    """/save without persistence support warns instead of raising."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/save", ctx)

    assert "not available" in buffer.getvalue()


@pytest.mark.asyncio
async def test_save_without_a_session_warns(tmp_path):
    """A ``None`` save result is reported as no session."""
    manager = _FakeManager(save_result=None)
    ctx, buffer = _ctx(tmp_path)
    ctx.state.session_manager = manager

    await dispatch("/save", ctx)

    assert "No session to save." in buffer.getvalue()


@pytest.mark.asyncio
async def test_sessions_without_manager_warns(tmp_path):
    """/sessions without persistence support warns instead of raising."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/sessions", ctx)

    assert "not available" in buffer.getvalue()


@pytest.mark.asyncio
async def test_sessions_busy_refusal_cancels_the_switch(tmp_path):
    """A busy session with a ``n`` answer never leaves the current session."""
    manager = _FakeManager()
    ctx, buffer = _ctx(tmp_path, answers=["n"])
    ctx.state.session_manager = manager
    ctx.state.orchestrator = SimpleNamespace(
        get_tree_snapshot=lambda: [],
        get_session=lambda agent_id: None,
        has_active_tasks=lambda: True,
    )

    await dispatch("/sessions", ctx)

    assert "Switch cancelled." in buffer.getvalue()
    assert manager.switched_to == [] and manager.switch_new_calls == 0
    prompt = getattr(ctx.ui, "_prompt_session")
    assert any("Force stop and switch" in message for message in prompt.messages)


@pytest.mark.asyncio
async def test_sessions_busy_confirmation_accepts_yes(tmp_path):
    """A ``y`` answer on a busy session proceeds to the new-session branch."""
    manager = _FakeManager()
    ctx, buffer = _ctx(tmp_path, answers=["y"])
    ctx.state.session_manager = manager
    ctx.state.orchestrator = SimpleNamespace(
        get_tree_snapshot=lambda: [],
        get_session=lambda agent_id: None,
        has_active_tasks=lambda: True,
    )

    await dispatch("/sessions", ctx)

    assert manager.switch_new_calls == 1
    assert 'Switched to "New Session".' in buffer.getvalue()


@pytest.mark.asyncio
async def test_sessions_running_main_session_counts_as_busy(tmp_path):
    """A RUNNING main session triggers the confirmation too."""
    from mitocode.core.agent.agent_state import AgentState

    manager = _FakeManager()
    ctx, buffer = _ctx(tmp_path, answers=["n"])
    ctx.state.session_manager = manager
    session = SimpleNamespace(agent_id=0, state=AgentState.RUNNING, messages=[])
    ctx.state.orchestrator = _FakeOrchestrator(sessions={0: session})

    await dispatch("/sessions", ctx)

    assert "Switch cancelled." in buffer.getvalue()
    assert manager.switch_new_calls == 0


@pytest.mark.asyncio
async def test_sessions_picking_current_session_notes_already_current(tmp_path):
    """Selecting the id that is already current does not reload anything."""
    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    # The panel is shown even for a single session, so the new-session row
    # is reachable; "1" picks the only session.
    ctx, buffer = _ctx(tmp_path, answers=["1"])
    ctx.state.session_manager = manager

    await dispatch("/sessions", ctx)

    assert "Already current." in buffer.getvalue()
    assert manager.switched_to == [] and manager.switch_new_calls == 0


@pytest.mark.asyncio
async def test_sessions_switches_to_the_chosen_record(tmp_path):
    """Choosing another session loads it and hands it to ``switch_to``."""
    manager = _FakeManager()
    other = _record_for(
        "20261107T090000Z-bbbbbbbb", title="Other", updated_at="2026-11-07T11:00:00Z"
    )
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    _write_session_file(tmp_path, other)
    ctx, buffer = _ctx(tmp_path, answers=["1"])
    ctx.state.session_manager = manager

    await dispatch("/sessions", ctx)

    assert manager.switched_to == [other]
    assert ctx.state.session_manager.current_title == "Other"
    assert 'Switched to "Other".' in buffer.getvalue()


@pytest.mark.asyncio
async def test_sessions_new_choice_calls_switch_new(tmp_path):
    """Choosing ``n`` starts a brand-new session under the manager."""
    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    _write_session_file(tmp_path, _record_for("20261107T090000Z-bbbbbbbb"))
    ctx, buffer = _ctx(tmp_path, answers=["n"])
    ctx.state.session_manager = manager

    await dispatch("/sessions", ctx)

    assert manager.switch_new_calls == 1
    assert 'Switched to "New Session".' in buffer.getvalue()


@pytest.mark.asyncio
async def test_sessions_load_failure_keeps_the_current_session(tmp_path, monkeypatch):
    """A load failure warns and leaves the manager untouched."""
    import mitocode.cli.commands as commands_module

    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    _write_session_file(tmp_path, _record_for("20261107T090000Z-bbbbbbbb"))
    ctx, buffer = _ctx(tmp_path, answers=["2"])
    ctx.state.session_manager = manager

    async def fake_select(ui, summaries, *, allow_new=True):
        return "20261107T100000Z-deadbeef"

    monkeypatch.setattr(commands_module, "select_session", fake_select)

    await dispatch("/sessions", ctx)

    assert "could not be loaded" in buffer.getvalue()
    assert manager.switched_to == [] and manager.switch_new_calls == 0


class _FakePlayer:
    """Recording stand-in for :class:`~mitocode.cli.demo.DemoPlayer`."""

    instances = []

    def __init__(
        self,
        ui,
        session,
        *,
        title,
        key_source,
        tool_manager=None,
        root=None,
        controls=None,
        sleeper=None,
    ):
        """Record the constructor arguments.

        Args:
            ui: Terminal surface.
            session: Session to replay.
            title: Demo headline title.
            key_source: Key source instance.
            tool_manager: Tool registry for display names.
            root: Workspace root for path display.
            controls: Optional injected controls.
            sleeper: Optional injected sleeper.
        """
        self.ui = ui
        self.session = session
        self.title = title
        self.key_source = key_source
        self.tool_manager = tool_manager
        self.root = root
        self.run_calls = 0
        _FakePlayer.instances.append(self)

    async def run(self):
        """Count one playback."""
        self.run_calls += 1


@pytest.mark.asyncio
async def test_demo_without_manager_warns(tmp_path):
    """/demo without persistence support warns instead of raising."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/demo", ctx)

    assert "not available" in buffer.getvalue()


@pytest.mark.asyncio
async def test_demo_without_saved_sessions_warns(tmp_path):
    """/demo with an empty sessions directory warns and returns."""
    manager = _FakeManager()
    ctx, buffer = _ctx(tmp_path)
    ctx.state.session_manager = manager

    await dispatch("/demo", ctx)

    assert "No saved sessions to replay." in buffer.getvalue()


@pytest.mark.asyncio
async def test_demo_replays_the_current_session_in_place(tmp_path, monkeypatch):
    """Choosing the current session replays it without switching."""
    import mitocode.cli.commands as commands_module

    monkeypatch.setattr(commands_module, "DemoPlayer", _FakePlayer)
    monkeypatch.setattr(commands_module, "TerminalKeySource", lambda: object())
    _FakePlayer.instances.clear()

    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    ctx, buffer = _ctx(tmp_path)
    ctx.state.session_manager = manager
    wait_idle_calls = []

    async def fake_wait_idle():
        wait_idle_calls.append(True)

    ctx.state.pump = SimpleNamespace(wait_idle=fake_wait_idle)

    await dispatch("/demo", ctx)

    assert len(_FakePlayer.instances) == 1
    player = _FakePlayer.instances[0]
    assert player.run_calls == 1
    # The replay reads the stored record, not the live session: the pump may
    # append to the live one while the replay walks the list.
    assert player.session is not ctx.state.main_session()
    assert player.title == "Saved one"
    assert wait_idle_calls == [True]
    assert manager.switched_to == [] and manager.switch_new_calls == 0


@pytest.mark.asyncio
async def test_demo_replays_another_session_without_switching(tmp_path, monkeypatch):
    """Choosing another session replays it read-only and stays on the current one."""
    import mitocode.cli.commands as commands_module

    monkeypatch.setattr(commands_module, "DemoPlayer", _FakePlayer)
    monkeypatch.setattr(commands_module, "TerminalKeySource", lambda: object())
    _FakePlayer.instances.clear()

    manager = _FakeManager()
    other = _record_for(
        "20261107T090000Z-bbbbbbbb",
        title="Other",
        updated_at="2026-11-07T11:00:00Z",
    )
    other["agents"][0]["messages"] = [
        {
            "kind": "text",
            "role": "user",
            "message": "recorded question",
            "reasoning_content": "",
        }
    ]
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    _write_session_file(tmp_path, other)
    main_id_before = ctx_main_id = None
    ctx, buffer = _ctx(tmp_path, answers=["1"])
    ctx.state.session_manager = manager
    main_id_before = ctx.state.main_id

    await dispatch("/demo", ctx)

    # The current session is untouched: no switch, no restore, no reset.
    assert manager.switched_to == []
    assert manager.switch_new_calls == 0
    assert ctx.state.main_id == main_id_before
    assert len(_FakePlayer.instances) == 1
    player = _FakePlayer.instances[0]
    assert player.run_calls == 1
    assert player.title == "Other"
    # The replayed session is a display object built from the record, not the
    # live main session.
    assert player.session is not ctx.state.main_session()
    assert len(player.session.messages) == 1
    assert getattr(player.session.messages[0], "message", "") == "recorded question"


@pytest.mark.asyncio
async def test_clear_saves_the_old_session_and_registers_the_new(tmp_path):
    """/clear with a manager force-saves before destroying and starts a new one."""
    manager = _FakeManager()
    ctx, buffer = _ctx(tmp_path)
    ctx.state.session_manager = manager

    await dispatch("/clear", ctx)

    assert manager.saved_calls == [(True, False)]
    assert len(manager.started_new) == 1
    assert manager.started_new[0] is ctx.state.main_session()
    assert "New session #7" in buffer.getvalue()


@pytest.mark.asyncio
async def test_status_shows_the_session_title(tmp_path):
    """/status renders the current title when a manager exists."""
    manager = _FakeManager(title="Fix the parser bug")
    ctx, buffer = _ctx(tmp_path)
    ctx.state.session_manager = manager

    await dispatch("/status", ctx)

    assert "title" in buffer.getvalue()
    assert "Fix the parser bug" in buffer.getvalue()


@pytest.mark.asyncio
async def test_demo_saves_the_session_before_replaying(tmp_path, monkeypatch):
    """回放前必须把当前会话落盘，回放的是磁盘上已保存的内容."""
    import mitocode.cli.commands as commands_module

    monkeypatch.setattr(commands_module, "DemoPlayer", _FakePlayer)
    monkeypatch.setattr(commands_module, "TerminalKeySource", lambda: object())
    _FakePlayer.instances.clear()

    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    ctx, buffer = _ctx(tmp_path, answers=["y"])
    ctx.state.session_manager = manager

    await dispatch("/demo", ctx)

    assert manager.saved_calls, "the session must be written to disk before the replay"
    assert manager.saved_calls[0][0] is True, (
        "the save must be forced: an unchanged fingerprint would skip the "
        "write and the replay would show a stale conversation"
    )


@pytest.mark.asyncio
async def test_demo_stops_active_work_before_replaying(tmp_path, monkeypatch):
    """确认强制停止后必须真正停止活跃工作，再开始回放."""
    import mitocode.cli.commands as commands_module

    monkeypatch.setattr(commands_module, "DemoPlayer", _FakePlayer)
    monkeypatch.setattr(commands_module, "TerminalKeySource", lambda: object())
    _FakePlayer.instances.clear()

    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    ctx, buffer = _ctx(tmp_path, answers=["y"])
    ctx.state.session_manager = manager

    stopped = []

    async def fake_stop_all():
        stopped.append(True)

    ctx.state.tool_context = SimpleNamespace(
        background=SimpleNamespace(stop_all=fake_stop_all)
    )

    await dispatch("/demo", ctx)

    assert stopped, (
        "the demo must actually stop the running work; answering 'yes' to the "
        "force-stop prompt only acknowledges it"
    )


@pytest.mark.asyncio
async def test_demo_replays_a_snapshot_not_the_live_session(tmp_path, monkeypatch):
    """回放必须基于快照，而不是与 pump 共读同一个 live session 对象."""
    import mitocode.cli.commands as commands_module

    monkeypatch.setattr(commands_module, "DemoPlayer", _FakePlayer)
    monkeypatch.setattr(commands_module, "TerminalKeySource", lambda: object())
    _FakePlayer.instances.clear()

    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    ctx, buffer = _ctx(tmp_path, answers=["y"])
    ctx.state.session_manager = manager

    await dispatch("/demo", ctx)

    player = _FakePlayer.instances[0]
    assert player.session is not ctx.state.main_session(), (
        "the replay must not read the live session: the pump may append to it "
        "while the replay walks the same list"
    )


@pytest.mark.asyncio
async def test_demo_refuses_to_start_while_work_is_active(tmp_path, monkeypatch):
    """工作仍在运行时不得开始回放：先真正停止，停不掉就拒绝."""
    import mitocode.cli.commands as commands_module

    monkeypatch.setattr(commands_module, "DemoPlayer", _FakePlayer)
    monkeypatch.setattr(commands_module, "TerminalKeySource", lambda: object())
    _FakePlayer.instances.clear()

    manager = _FakeManager()
    _write_session_file(tmp_path, _record_for(manager.current_session_id))
    ctx, buffer = _ctx(tmp_path, answers=["y"])
    ctx.state.session_manager = manager

    class _BusyBackground:
        """Background registry that refuses to stop."""

        def has_active_tasks(self):
            """Report work in flight."""
            return True

        async def stop_all(self):
            """Fail to stop the work."""
            raise RuntimeError("cannot stop")

    ctx.state.tool_context = SimpleNamespace(background=_BusyBackground())

    await dispatch("/demo", ctx)

    assert not _FakePlayer.instances, (
        "the replay must not start while work that could not be stopped is "
        "still running"
    )
    assert "could not be stopped" in buffer.getvalue().lower()


# ---------------------------------------------------------------------------
# /involved and the /status involved row
# ---------------------------------------------------------------------------


def _prompt_session(prompt, blocks=None):
    """Build a fake session carrying a prompt and optional message blocks."""
    session = SimpleNamespace(
        system_prompt=prompt,
        messages=(
            list(blocks)
            if blocks is not None
            else [SimpleNamespace(role="system", message=prompt)]
        ),
    )
    return session


@pytest.mark.asyncio
async def test_involved_shows_default_sets_prompt_and_warns_on_bad_level(tmp_path):
    """无参显示档位与可选值；设置时大小写不敏感并同步提示词；非法值不修改."""
    prompt = "You are MitoCode.\n\nUser-Involved: Low\n"
    session = _prompt_session(prompt)
    orchestrator = _FakeOrchestrator(sessions={0: session})
    orchestrator._system_prompt = prompt
    ctx, buffer = _ctx(tmp_path, orchestrator=orchestrator)

    assert ctx.state.user_involved == "Low"
    await dispatch("/involved", ctx)
    shown = buffer.getvalue()
    assert "involved: Low" in shown
    assert "Sleep" in shown and "All" in shown

    await dispatch("/involved hIgH", ctx)
    assert ctx.state.user_involved == "High"
    assert "User-Involved: High" in session.system_prompt
    assert session.messages[0].message == session.system_prompt
    assert "User-Involved: High" in orchestrator._system_prompt
    assert "User-Involved set to High" in buffer.getvalue()

    before = (
        ctx.state.user_involved,
        session.system_prompt,
        orchestrator._system_prompt,
    )
    await dispatch("/involved bogus", ctx)
    after = (
        ctx.state.user_involved,
        session.system_prompt,
        orchestrator._system_prompt,
    )
    assert after == before
    assert "not a User-Involved level" in buffer.getvalue()


@pytest.mark.asyncio
async def test_involved_syncs_every_live_session_and_inserts_missing_block(tmp_path):
    """所有存活会话（对象/字典 system 块、缺失块）都同步为新档位."""
    main = _prompt_session("Main prompt.\n", blocks=[])
    child = _prompt_session(
        "Child prompt.\n",
        blocks=[{"role": "system", "message": "Child prompt.\n"}],
    )
    orchestrator = _FakeOrchestrator(
        sessions={0: main, 1: child},
        snapshot=[
            {"id": 0, "name": "Main", "state": "idle", "parent_id": None},
            {"id": 1, "name": "Child", "state": "idle", "parent_id": 0},
        ],
    )
    ctx, _ = _ctx(tmp_path, orchestrator=orchestrator)

    await dispatch("/involved medium", ctx)

    assert "User-Involved: Medium" in main.system_prompt
    assert main.messages and main.messages[0].role == "system"
    assert "User-Involved: Medium" in main.messages[0].message
    assert "User-Involved: Medium" in child.system_prompt
    assert "User-Involved: Medium" in child.messages[0]["message"]


@pytest.mark.asyncio
async def test_status_shows_involved_row(tmp_path):
    """/status 表格包含 involved 行."""
    ctx, buffer = _ctx(tmp_path)

    await dispatch("/status", ctx)

    text = buffer.getvalue()
    involved_lines = [
        line for line in text.splitlines() if line.strip().startswith("involved")
    ]
    assert involved_lines
    assert "Low" in involved_lines[0]


@pytest.mark.asyncio
async def test_involved_handles_empty_prompt_and_block_only_sessions(tmp_path):
    """system_prompt 为空时也要落块；仅有 system 块时回写 system_prompt."""
    empty_prompt = SimpleNamespace(system_prompt="", messages=[])
    block_only = SimpleNamespace(
        messages=[{"role": "system", "message": "Block prompt.\n"}]
    )
    orchestrator = _FakeOrchestrator(
        sessions={0: empty_prompt, 1: block_only},
        snapshot=[
            {"id": 0, "name": "Main", "state": "idle", "parent_id": None},
            {"id": 1, "name": "Child", "state": "idle", "parent_id": 0},
        ],
    )
    ctx, _ = _ctx(tmp_path, orchestrator=orchestrator)

    await dispatch("/involved Sleep", ctx)

    assert "User-Involved: Sleep" in empty_prompt.system_prompt
    assert empty_prompt.messages[0].role == "system"
    assert empty_prompt.messages[0].message == empty_prompt.system_prompt
    assert "User-Involved: Sleep" in block_only.system_prompt
    assert "User-Involved: Sleep" in block_only.messages[0]["message"]


@pytest.mark.asyncio
async def test_involved_end_to_end_with_real_orchestrator_and_session(tmp_path):
    """端到端：真实编排器/会话下 /involved 更新提示词，/clear 新会话继承新档位."""
    from mitocode.cli.bootstrap import build_system_prompt
    from mitocode.core.agent.agent_orchestrator import AgentOrchestrator
    from mitocode.core.chat_provider.scenario_provider import ScenarioProvider

    orchestrator = AgentOrchestrator(
        default_provider=ScenarioProvider(),
        system_prompt=build_system_prompt(tmp_path),
        workspace=tmp_path,
    )
    main = await orchestrator.create_session(
        name="Main", description="Interactive session"
    )
    ctx, buffer = _ctx(tmp_path, orchestrator=orchestrator)
    ctx.state.main_id = main.agent_id
    assert "User-Involved: Low" in main.system_prompt

    await dispatch("/involved high", ctx)

    assert ctx.state.user_involved == "High"
    assert "User-Involved: High" in main.system_prompt
    assert "User-Involved: High" in main.messages[0].message
    assert "User-Involved: High" in orchestrator.system_prompt

    await dispatch("/clear", ctx)
    replaced = ctx.state.main_session()
    assert replaced.agent_id != main.agent_id
    assert "User-Involved: High" in replaced.system_prompt
    assert "User-Involved: High" in replaced.messages[0].message

    await dispatch("/status", ctx)
    involved_lines = [
        line
        for line in buffer.getvalue().splitlines()
        if line.strip().startswith("involved")
    ]
    assert involved_lines and "High" in involved_lines[0]
