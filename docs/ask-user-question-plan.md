# AskUserQuestion 实施计划

设计：`docs/ask-user-question.md`（已按「方向键选择列表」更新）。

基线：`2008 passed, 3 skipped`（本分支实测）。解释器
`/home/error404/.venvs/mitocode/bin/python`（Python 3.13.12，prompt_toolkit 3.0.53）。
下文 `pytest ...` 均指该解释器的 `-m pytest`。

执行纪律：

- 每个任务先写会失败的用例（RED）→ 跑一遍看红 → 最小实现（GREEN）→ 再跑绿；
- 只写本计划列出的用例，不顺手加特性；只改本任务列出的文件；
- 任务之间只跑对应测试文件，最后一个任务跑全量。

---

## 任务 1：`TypedDict` 派生 schema

文件：`src/mitocode/core/tool/tool_manager.py`、`test/test_tool_manager.py`

`git diff` 里已经有本任务加的两行 import（`TypedDict`、`_annotation_to_schema`），
直接在上面继续。

先在 `test/test_tool_manager.py` 顶部定义用例类型：

```python
class _Simple(TypedDict):
    """A simple payload."""

    name: str


class _RequiredPart(TypedDict):
    name: str


class _Partial(_RequiredPart, total=False):
    note: str


class _HoldsList(TypedDict):
    items: List[_Simple]
```

用例：

| 用例 | 断言 |
| --- | --- |
| `test_typeddict_becomes_an_object_schema` | `_annotation_to_schema(_Simple) == {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"], "additionalProperties": False}` |
| `test_typeddict_optional_keys_are_not_required` | `_annotation_to_schema(_Partial)["required"] == ["name"]`，且 `properties` 同时有 `name` 与 `note` |
| `test_typeddict_nested_list_of_objects` | `_annotation_to_schema(_HoldsList)["properties"]["items"]` 是 `{"type": "array", "items": {…object…}}` |
| `test_typeddict_docstring_becomes_description` | `_annotation_to_schema(_Simple)["description"] == "A simple payload."` |
| `test_tool_schema_carries_the_nested_object` | 注册 `def tool(questions: List[_Simple])`，`tool_schemas()[0]["function"]["parameters"]["properties"]["questions"]["items"]["required"] == ["name"]` |

实现要点（`tool_manager.py`）：

- `from typing import ... get_type_hints, is_typeddict`；
- 在 `_annotation_to_schema` 的 `origin = get_origin(annotation)` **之前**插入：

```python
    if is_typeddict(annotation):
        properties = {
            name: _annotation_to_schema(field)
            for name, field in get_type_hints(annotation).items()
        }
        schema: Dict[str, Any] = {
            "type": "object",
            "properties": properties,
            "additionalProperties": False,
        }
        required = sorted(getattr(annotation, "__required_keys__", ()))
        if required:
            schema["required"] = required
        doc = inspect.getdoc(annotation)
        if doc:
            schema["description"] = doc
        return schema
```

- 不引入 `typing_extensions`：`__required_keys__` 在 3.10+ 都有，「部分必填」用
  `class _Partial(_Base, total=False)` 表达；
- 同步 `_annotation_to_schema` 的 docstring：注解现在可以是 TypedDict，嵌套对象
  会递归展开。

验证：`pytest test/test_tool_manager.py -q`

---

## 任务 2：`core/tool/builtin/question.py`

新增文件：常量 + 两个冻结 dataclass + 单方法 Protocol。

```python
MAX_QUESTIONS = 4
MIN_OPTIONS = 2
MAX_OPTIONS = 4
MAX_HEADER_CHARS = 12

@dataclass(frozen=True)
class Option:
    label: str
    description: str = ""

@dataclass(frozen=True)
class Question:
    question: str
    options: Tuple[Option, ...]
    header: str = ""
    multi_select: bool = False

@runtime_checkable
class QuestionAsker(Protocol):
    async def ask(self, questions: Sequence[Question]) -> Optional[Sequence[str]]:
        ...
```

用例（新增 `test/test_builtin_question.py`）：

| 用例 | 断言 |
| --- | --- |
| `test_option_defaults_to_an_empty_description` | `Option("A").description == ""` |
| `test_question_is_frozen` | `q.header = "x"` 抛 `FrozenInstanceError` |
| `test_asker_protocol_accepts_a_structural_implementation` | 手写类（不继承）`isinstance(Stub(), QuestionAsker)` 为真 |

实现要点：

- 文件头**不要**写 `from __future__ import annotations`（任务 3 同理）；
- `options` 用 `Tuple` 而不是 `List`：`frozen=True` 只防字段重绑，列表内容仍可变，
  而工具层拿它当不可变值往下传；
- docstring 说明 `ask` 的返回语义：`None` = 取消整批，短于问题数 = 缺的算跳过，
  空串 = 该题跳过。

验证：`pytest test/test_builtin_question.py -q`

---

## 任务 3：`question_tools.py`

新增文件：输入 `TypedDict` + `ask_user_question` 工具协程。

```python
class _OptionInputRequired(TypedDict):
    label: str

class OptionInput(_OptionInputRequired, total=False):
    description: str

class _QuestionInputRequired(TypedDict):
    question: str
    options: List[OptionInput]

class QuestionInput(_QuestionInputRequired, total=False):
    header: str
    multi_select: bool
```

用例（新增 `test/test_builtin_question_tools.py`，用假 `ToolContext(asker=…)`）：

| 用例 | 断言 |
| --- | --- |
| `test_formats_a_single_answer` | 含 `User answered 1 of 1 question:`、问题原文、答案 |
| `test_formats_multiple_answers_in_submission_order` | 两题两行，顺序与提交一致 |
| `test_skipped_question_is_marked` | answers `[""]` → 行尾 `(skipped)`，分子为 0 |
| `test_declined_batch_returns_the_decline_sentence` | asker 返回 `None` → 含 `declined` 与 `best judgement` |
| `test_all_skipped_returns_the_skip_sentence` | 全空 → 含 `skipped every question` |
| `test_missing_asker_returns_an_error_sentence` | `ctx.asker is None` → 以 `Error: AskUserQuestion is unavailable` 开头 |
| `test_more_than_four_questions_is_refused` | 5 题 → `Error:`，含 `between 1 and 4` 与 `5` |
| `test_empty_question_text_is_refused` | `question=" "` → `Error:`，含 `question 1` |
| `test_options_must_be_between_two_and_four` | 1 个、5 个各一条 → 含 `between 2 and 4` |
| `test_duplicate_labels_are_refused` | 同题两个 `A` → 含 `duplicate` |
| `test_header_is_truncated_not_refused` | 20 字符 header → 传给 asker 的 `Question.header` 长 12 |
| `test_asker_receives_the_parsed_questions` | 捕获 `Question`/`Option`，字段逐一比对（含 `multi_select=True`） |
| `test_missing_description_becomes_empty` | 不给 `description` → `Option.description == ""` |

错误文案（全部以 `Error: AskUserQuestion: ` 开头）：

- 数量：`'questions' must contain between 1 and 4 questions, got {n}.`
- 结构：`question {i} must be an object with 'question' and 'options'.`
- 空问题：`question {i} is missing a non-empty 'question'.`
- 选项数量：`question {i} must offer between 2 and 4 options, got {n}.`
- 选项结构：`question {i} option {j} is missing a non-empty 'label'.`
- 重复：`question {i} has duplicate option label '{label}'.`

可选字段防御性纠正、不报错：`header` 非 `str` → `""`（是 `str` 则截到 12）、
`multi_select` 非 `bool` → `False`、`description` 非 `str` → `""`。
理由写在模块文档里：这类字段报错模型也无从改起，结构性错误它一改就对。

降级文案三条常量：

```python
UNAVAILABLE = (
    "Error: AskUserQuestion is unavailable in this session: no interactive "
    "user can be asked. Proceed with your best judgement and state the "
    "assumption you made."
)
DECLINED = (
    "User declined to answer. Proceed with your best judgement and state the "
    "assumption you made."
)
ALL_SKIPPED = (
    "User skipped every question. Proceed with your best judgement and state "
    "the assumption you made."
)
```

成功文案：`User answered {n} of {total} question{s}:`（`total != 1` 才加 `s`），
每题一行 `- "{question}" → {answer}`，跳过的是 `(skipped)`。

实现要点：

- 装饰 `@tool_boundary`；`current().asker` 取提问器；
- `answers = list(result)`；比问题短时缺的按 `""` 处理（第三方提问器不该能让回合炸掉）；
- `asker is None` 返回 `UNAVAILABLE`，**不要**抛 `MitoCodeBuiltinToolError`：
  这不是接线错误，是「这个会话没有交互用户」，属于正常形态；
- 注释里写明为什么选项必填（有候选才能一键作答；开放式问题用 Other 兜住）。

验证：`pytest test/test_builtin_question_tools.py -q`

---

## 任务 4：`ToolContext.asker`

文件：`src/mitocode/core/tool/builtin/context.py`、`test/test_builtin_context.py`

- 字段插在 `approver` 之后：`asker: Optional[QuestionAsker] = None`；
- 模块级 import：`from mitocode.core.tool.builtin.question import QuestionAsker`
  （运行时导入；`question.py` 不反向依赖 `context.py`，不成环）；
- `ToolContext` 的 Attributes docstring 增加一条，写清 `None` 的语义：
  不是「一个总说不知道的提问器」，而是「没有交互用户」，工具用散文报告；
- 模块文档第 13 行 `the twelve tools in this package` → `thirteen`。

用例：`test_context_defaults_to_no_asker` → `ToolContext().asker is None`。

验证：`pytest test/test_builtin_context.py -q`

---

## 任务 5：注册第 13 个工具

文件：`src/mitocode/core/tool/builtin/register.py`、`test/test_builtin_register.py`

在 `_BUILTIN_TOOLS` 的 `"Bash"` 之后、`"Skill"` 之前插入：

```python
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
```

`display_param` 留空：`questions` 是列表，压成一行会把整批问题塞进工具调用行，
而面板紧接着就会完整显示（与本来就没有参数可显示的 `ListAgent` 一致）。

同步模块文档与注释里所有「十二 / 十一」→「十三 / 十二」（模块 docstring 3 处、
`_BUILTIN_TOOLS` 注释 1 处、`register_builtin_tools` docstring 3 处）。

用例：

- `EXPECTED` 增加 `"AskUserQuestion"`；`test_registers_all_twelve_tools` 改名
  `test_registers_all_thirteen_tools`，断言 `len(names) == 13 and set(names) == EXPECTED`；
- `test_second_call_still_reports_all_twelve_attempted` → `…thirteen_attempted`；
- 新增 `test_ask_user_question_schema_describes_nested_questions`：
  `props["questions"]["type"] == "array"`、
  `props["questions"]["items"]["required"] == ["options", "question"]`、
  `props["questions"]["items"]["properties"]["options"]["items"]["required"] == ["label"]`。

验证：`pytest test/test_builtin_register.py -q`

---

## 任务 6：`panel_lines`

文件：新增 `src/mitocode/cli/question.py`（本任务只放常量、`Draft`、`panel_lines`）、
`test/test_cli_question.py`

```python
CURSOR_MARK = "❯"
OTHER_LABEL = "Other"
OTHER_DESCRIPTION = "type your own answer"

@dataclass(frozen=True)
class Draft:
    labels: Tuple[str, ...] = ()
    other: bool = False

def panel_lines(
    question: Question,
    *,
    index: int,
    total: int,
    cursor: int = 0,
    chosen: Sequence[int] = (),
) -> List[Tuple[str, str]]:
```

单选渲染（拼接后）：

```
Question 1/2 · 数据库
迁移用哪个数据库？

  ❯ 1. PostgreSQL — 沿用生产引擎
    2. SQLite — 只在测试里用
  3. Other — type your own answer

  ↑/↓ move · Enter select · 1-9 pick · Esc cancel
```

多选：前缀多一个 `◉`（已勾）/ `○`（未勾），提示行为
`↑/↓ move · Space toggle · Enter confirm · 1-9 toggle · Esc cancel`。

用例：

| 用例 | 断言 |
| --- | --- |
| `test_panel_lists_numbered_options` | 含 `Question 1/2 · 数据库`、`  ❯ 1. PostgreSQL — 沿用生产引擎`、`    2. SQLite — 只在测试里用` |
| `test_header_is_omitted_when_empty` | 标题行恰为 `Question 1/2` |
| `test_other_row_is_always_last` | 两个选项时最后一行选项是 `  3. Other — type your own answer` |
| `test_multi_select_marks_chosen_rows` | `chosen=(1,)` → `    ◉ 2.` 与 `    ○ 1.`，提示行含 `Space toggle` |
| `test_single_select_has_no_marks` | 全文不含 `◉` / `○`，提示行含 `Enter select` |
| `test_empty_description_leaves_no_dangling_dash` | 无描述选项的行不含 ` —` |

实现要点：

- 片段是 `(style, text)`；样式用裸串 `"bold"` / `"fg:ansibrightblack"` /
  `"fg:ansicyan bold"`，不建 `Style` 对象（主题化不属于本任务）；
- 描述用 ` — ` 连接，为空时整段省略；
- 每行（含最后一行）以 `\n` 结尾：`FormattedTextControl` 是拼接片段，末尾换行不影响布局。

验证：`pytest test/test_cli_question.py -q`

---

## 任务 7：`QuestionDialog`

文件：`src/mitocode/cli/question.py`、`test/test_cli_question.py`

```python
class QuestionDialog:
    def __init__(self, question, index, total, *, input=None, output=None): ...
    async def run(self) -> Optional[Draft]: ...
```

状态：`_cursor: int`、`_chosen: List[int]`、`_draft: Optional[Draft]`。
`Other` 行的下标恒为 `len(question.options)`。

按键：

| 键 | 行为 |
| --- | --- |
| `up` / `down` | 光标夹在 `0 .. len(options)`（含 Other），到边界即停，不环绕 |
| ` `（空格） | 多选：切换光标项；单选：空操作 |
| `enter` | 单选：确认光标项；多选：确认已勾项（一项未勾＝跳过） |
| `escape` / `c-c` / `c-d` | `_draft = None` 后退出 |
| `1`–`9` | 越界忽略；单选＝移动并确认；多选＝移动并切换 |

```python
async def run(self) -> Optional[Draft]:
    app = Application(
        layout=Layout(
            Window(
                FormattedTextControl(self._fragments, show_cursor=False),
                wrap_lines=True,
            )
        ),
        key_bindings=self._bindings,
        input=self._input,
        output=self._output,
        full_screen=False,
        mouse_support=False,
    )
    await app.run_async()
    return self._draft
```

用例（`create_app_session(input=create_pipe_input(), output=DummyOutput())`
包住；键**全部预先 `send_text`**，管道会缓冲，已实测无需 sleep；
`await asyncio.wait_for(dialog.run(), timeout=5)`）：

| 用例 | 输入 | 断言 |
| --- | --- | --- |
| `test_down_then_enter_picks_the_second_option` | 3 选项，`"\x1b[B\r"` | `Draft(labels=("B",))` |
| `test_number_key_picks_that_option` | `"2"` | `Draft(labels=("B",))` |
| `test_other_row_reports_other` | `"\x1b[B\x1b[B\x1b[B\r"`（3 选项 + Other） | `Draft(other=True)`，`labels == ()` |
| `test_space_toggles_two_options_in_multi_select` | 多选，`" \x1b[B \r"` | `labels == ("A", "B")` |
| `test_enter_with_nothing_chosen_skips` | 多选，`"\r"` | `Draft()`（labels 空、other False） |
| `test_escape_declines` | `"\x1b"` | `None` |
| `test_ctrl_c_declines` | `"\x03"` | `None` |
| `test_up_at_the_top_stays_put` | `"\x1b[A\r"` | `Draft(labels=("A",))` |

实现要点：

- 绑定在 `_build_bindings()` 里建：循环注册数字键要带默认参数（`_digit=digit`），
  否则闭包共享最后一个值——这是这段代码唯一容易写错的地方；
- 确认时**先写 `_draft` 再 `event.app.exit()`**，`run()` 靠 `_draft` 回值；
- 多选确认时 `Other` 只置 `other=True`，不混进 `labels`；
- `fragments` 每次都重新调 `panel_lines`，光标/勾选是属性不是缓存。

验证：`pytest test/test_cli_question.py -q`

---

## 任务 8：`CliQuestionAsker`

文件：`src/mitocode/cli/question.py`、`test/test_cli_question.py`

```python
class QuestionUI(Protocol):
    prompt_active: bool
    async def ask(self, message: str) -> str: ...
    def pause_live(self) -> None: ...
    def resume_live(self) -> None: ...
    def note(self, text: str) -> None: ...

class CliQuestionAsker:
    def __init__(self, ui, *, dialog_factory=QuestionDialog): ...
    async def ask(self, questions) -> Optional[Sequence[str]]: ...
```

流程：

1. `ui.prompt_active` 为真 → `ui.note(...)` + 返回 `None`；
2. `async with self._lock:` 之后再查一次（拿到锁时标志可能刚被置真）；
3. `ui.pause_live()`，`try: … finally: ui.resume_live()`；
4. 逐题 `dialog_factory(question, index, total).run()`：
   - `None` → `note("Question cancelled")` → 返回 `None`（整批取消，后续题不再问）；
   - `draft.other` → `ui.ask(format_other_prompt(q))`，`strip()` 后空 → `""`，否则**原文**；
   - `draft.labels` 空 → `""`；
   - 否则 `", ".join(draft.labels)`。

```python
def format_other_prompt(question: Question) -> str:
    return f'{question.question}\n  Your answer (empty to skip): '
```

用例（假 UI 照 `test_cli_approval.py` 的 `_FakeUI` 写；假 dialog 记录入参并返回脚本化 `Draft`）：

| 用例 | 断言 |
| --- | --- |
| `test_answers_are_joined_for_multi_select` | `Draft(labels=("A","B"))` → `"A, B"` |
| `test_other_prompts_for_text` | `Draft(other=True)` + `ui.ask` 返回 `"随便"` → `"随便"` |
| `test_empty_other_skips` | `ui.ask` 返回 `"  "` → `""` |
| `test_cancelled_dialog_cancels_the_batch` | 第一题 `None` → 返回 `None`，第二题没被问 |
| `test_typing_does_not_steal_the_input_line` | `prompt_active=True` → `None`，dialog 未构造，`note` 被调用 |
| `test_each_question_gets_its_own_panel` | 两题 → `index/total` 为 `(1,2)` `(2,2)` |
| `test_spinner_is_paused_and_always_resumed` | `live` 平衡；dialog 抛 `KeyboardInterrupt` 时仍平衡 |
| `test_keyboard_interrupt_declines` | dialog 抛 `KeyboardInterrupt` → `None` |
| `test_two_batches_do_not_overlap` | 并发两批 → `max_active == 1` |
| `test_lock_is_released_after_a_cancel` | 第一批取消后，第二批仍能提问 |

实现要点：

- `dialog_factory` 是测试缝，默认值就是 `QuestionDialog`，生产路径不需要传；
- 锁在 `__init__` 里建（`asyncio.Lock()` 在 3.10+ 惰性绑定 loop）；
- `KeyboardInterrupt` / `EOFError` 只在整批外层兜，转成 note + `None`——
  提问不该能中止回合；`ui.ask()` 那边的打断也走这一条。

验证：`pytest test/test_cli_question.py -q`

---

## 任务 9：接线

文件：`src/mitocode/cli/bootstrap.py`、`test/test_cli_bootstrap.py`

- `from mitocode.cli.question import CliQuestionAsker`；
- `ToolContext(workspace=resolution.workspace, approver=approver, asker=CliQuestionAsker(ui))`。

用例：`test_bootstrap_installs_the_question_asker` →
`isinstance(result.tool_context.asker, CliQuestionAsker)`。

验证：`pytest test/test_cli_bootstrap.py -q`

---

## 任务 10：回合级集成

文件：新增 `test/test_ask_user_question_turn.py`

脚本化 provider（照 `test_agent_runtime.py` 的 `_ScriptedProvider`/`_Chunk`/
`_ToolCallChunk` 写本文件内的最小副本）：

- 第 1 轮：一个 `AskUserQuestion` 的 tool_call chunk，arguments 为
  `{"questions": [{"question": "DB?", "header": "db", "options": [{"label": "PostgreSQL"}, {"label": "SQLite"}]}]}`，
  `finish_reason="tool_calls"`；
- 第 2 轮：`_Chunk(content="using postgres", finish_reason="stop")`。

装配：真 `ToolManager` + `register_builtin_tools(manager, ToolContext(asker=_StubAsker(["PostgreSQL"])))`
+ `AgentSession(provider=…, tool_manager=manager, system_prompt="test")`。

用例 `test_the_tool_runs_inside_a_turn_and_the_model_continues`：

- 收集 `async for event in AgentRuntime.run(session)`；
- 断言 `_StubAsker` 收到的 `Question.question == "DB?"`、`header == "db"`、
  两个 `Option.label`；
- 断言存在 `event["event"] == "agent.tool_call.result"` 且
  `event["result"]` 含 `User answered 1 of 1 question:` 与 `PostgreSQL`；
- 断言第二次 `chat()` 的 `messages` 里带着这条 tool result（模型在同一回合里看到了答案）；
- 断言事件流末尾的文本为 `using postgres`。

这条用例证明的是接线真的通了，而不只是各零件分别正确。

验证：`pytest test/test_ask_user_question_turn.py -q`

---

## 任务 11：README 与收尾

文件：`README.md`、`src/mitocode/core/tool/builtin/__init__.py`、
`errors.py`、`paths.py`、`approval.py`（各一处计数）

README 的「Interactive CLI」一节，在 `/exit` 那段之后插入：

```markdown
While a turn runs the agent can ask you up to four multiple-choice questions at
once (`AskUserQuestion`) instead of guessing. Arrow keys move, `Enter` picks,
`Space` toggles in a multi-select question, `1`-`9` jump straight to an option
and `Esc` cancels the batch; every question also offers `Other`, which asks for
a line of your own text. The answers go back to the model inside the same turn,
and skipping a question tells it to decide for itself.
```

其余文件只改计数词：`__init__.py` 的「five tool modules / twelve tool
coroutines」、`errors.py` 注释里的「twelve tools」、`paths.py` 的「twelve tool
definitions」、`approval.py` 的「couple twelve tools」。

收尾验证：

```
pytest -q
python -m black --check src test
python -m pylint src/mitocode
```

判据说明（本机实测的基线，避免把既有问题算到这次改动头上）：

- `black --check`：基线 121 个文件全部通过，是硬判据；
- `isort --check-only`：基线就有 80 个文件不过（仓库没有 isort 配置，默认 profile
  与本仓库"先 `sys.path.insert` 再 import"的写法冲突），**不作为判据**；
- `pylint`：基线 **9.89/10**（本机实测），改动后不得低于基线。

工具没装就如实记录，不要伪造通过。

---

## 执行记录（2026-12-04）

11 个任务全部按 RED → GREEN 完成，每个任务由独立子代理执行、主代理逐任务评审。

### 与计划的偏离（均已确认合理，记录备查）

1. **`inspect.getdoc` 对无 docstring 的 TypedDict 会沿 MRO 取到 `dict` 的文档。**
   计划里直接写 `inspect.getdoc(annotation)` 会把 `dict()` 的说明发给模型。实现改为
   `inspect.getdoc(annotation) if annotation.__doc__ else ""`，并在代码里注释了原因。
2. **任务 1 的期望值自相矛盾。** 计划表格第 1 条要求整字典相等且不含 `description`，
   第 4 条又要求 `_Simple` 的 docstring 进 description。按第 4 条的真实意图补齐。
3. **单题被跳过时的归属。** `[""]` 同时满足「标记 (skipped)」和「跳过了全部问题」。
   按设计 §3.2 取后者：单题跳空 = `ALL_SKIPPED`；`test_skipped_question_is_marked`
   改为两题只跳一题。
4. **`Other` 行的前缀。** 未聚焦时是 4 个空格（`    3. Other …`），计划示例写成 2 个空格；
   用例按真实渲染断言。
5. **新增两个提示常量** `TYPING_NOTICE` / `CANCELLED_NOTICE`，计划只给了取消文案
   `Question cancelled`；「用户正在输入」的提示照 `CliApprover` 的 `TYPING_NOTICE_TEMPLATE`
   语义补的。
6. **两处 `# pylint: disable`**：`QuestionDialog`（实例属性是整块交互状态 + 只有 `run`
   一个公开方法）、`CliQuestionAsker`（协议只要求 `ask`）。与 `CliUI` / `AlwaysAllow`
   的既有写法一致。
7. **`_parse_questions` 拆出 `_parse_options`、`panel_lines` 拆出 `_option_rows`。**
   评审阶段的重构，目的是消掉 `too-many-locals` / `too-many-return-statements`，
   而不是加 disable；测试保护下完成，行为不变。

### 最终验证（本机实测）

| 项 | 结果 |
| --- | --- |
| `pytest -q` | **2057 passed, 3 skipped**（基线 2008 + 49 条新增） |
| `black --check src test` | **128 files unchanged** |
| `pylint src/mitocode` | **9.89/10**，与基线持平 |
| `isort --check-only` | 基线 80 文件即不过（仓库无 isort 配置），不作判据 |
