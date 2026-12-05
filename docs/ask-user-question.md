# AskUserQuestion 设计文档

> 状态：已确认（Claude Code 风格的多题批量形态；交互形态选定为方向键选择列表）

## 1. 背景与目标

MitoCode 的模型只能在一个回合里一直往下走：遇到歧义时，它要么猜，要么把
问题写在正文里等用户下一轮再回答。两种都不好——猜错会让一整轮工具调用白做，
写在正文里则要用户重新组织一遍上下文。

本特性给模型一个**在回合内主动向用户提问**的工具 `AskUserQuestion`：

1. 一次调用提交 1–4 个问题，每个问题带 `header`（短标签）、`question`（正文）、
   2–4 个 `options`（每个 `label` + 可选 `description`）和 `multi_select`；
2. 工具在 CLI 上逐个渲染成方向键选择列表，用户在**当前回合内**作答，
   工具把答案作为字符串返回给模型，模型带着答案继续同一个回合；
3. 答案是选项标签、或多个标签、或用户自己敲的一段文本；
4. 用户拒绝回答（Ctrl+C / Ctrl+D）、批次被取消、或根本没有可交互的人时，
   工具返回**明确的降级文案**，让模型带着假设继续，而不是让回合失败。

它和 `Approver` 是同一类东西：都是「回合内需要人回答」的缝，
只是 `Approver` 回答的是允许/拒绝，`AskUserQuestion` 回答的是内容。

## 2. 非目标

- **不接 TUI**：`tui/ui_main.py` 目前根本不构造 `ToolContext`，也不注册内置工具
  （它走自己的演示路径）。本特性只在 CLI 一侧接线，TUI 接线属于 TUI 自己的
  重构，见 `todo.md` 中 TUI 相关条目。
- **不做超时**：等多久是调用点的属性，不是提问器的属性——和 `ApprovalRequest`
  的取舍一致。
- **不做答案缓存**：每个问题都是新问题，重复提问得到不同答案是合理的。
- **不把答案单独存进会话记录**：工具调用与结果本来就会作为
  `tool_call` / `tool_result` 落盘，不需要第二份数据。
- **不新增斜杠命令**（如 `/questions`）：答案只对当前回合有意义。

## 3. 工具契约

注册名 `AskUserQuestion`，是第 13 个内置工具，注册顺序排在 `Bash` 之后、
`Skill` 之前——通用交互工具在前，只有前一类工具凑齐之后技能加载才有意义。

### 3.1 参数

```jsonc
{
  "questions": [
    {
      "question": "迁移用哪个数据库？",      // 必填
      "header": "数据库",                    // 可选，面板上的短标签
      "options": [                           // 必填，2–4 个
        {"label": "PostgreSQL", "description": "沿用生产引擎"},
        {"label": "SQLite", "description": "只在测试里用"}
      ],
      "multi_select": false                  // 可选，默认 false
    }
  ]
}
```

字段规则：

| 字段 | 必填 | 规则 |
| --- | --- | --- |
| `questions` | 是 | 1–4 个；空数组、超过 4 个都返回错误文案 |
| `question` | 是 | 非空；超过 4 个问题、空问题都拒绝 |
| `header` | 否 | 最长 12 字符，超出截断而不是拒绝——标签只是装饰 |
| `options` | 是 | 2–4 个；每个 `label` 非空且互不重复（大小写敏感） |
| `options[].description` | 否 | 一句话解释，允许空串 |
| `multi_select` | 否 | 为 true 时用户可一次选多个选项 |

**为什么选项是必填而不是自由文本**：有候选答案的提问才能一键作答；
真正开放的问题（"分支叫什么名字"）可以用一个"由你决定"的选项兜住，
而用户在面板里本来就可以直接敲自定义文本（见 §6.2）。强制给选项，
换来的是「模型必须先想清楚有哪些可能」，这正是提问的价值。

### 3.2 返回

工具永远返回字符串，成功时是逐题答案：

```
User answered 2 of 2 questions:
- "迁移用哪个数据库？" → PostgreSQL
- "认证方式？" → JWT, OAuth
```

单题时同样格式（`User answered 1 of 1 question:`）。每题一行，
用户跳过的题记为 `(skipped)`，不计入分子。

三种降级文案，彼此可区分：

| 情况 | 返回值 |
| --- | --- |
| 本会话没有提问器（`ToolContext.asker is None`） | `Error: AskUserQuestion is unavailable in this session: no interactive user can be asked. Proceed with your best judgement and state the assumption you made.` |
| 用户取消（Ctrl+C / Ctrl+D） | `User declined to answer. Proceed with your best judgement and state the assumption you made.` |
| 用户跳过了全部问题 | `User skipped every question. Proceed with your best judgement and state the assumption you made.` |

参数不合法时返回 `Error: AskUserQuestion: ...`，点名第几个问题、哪个字段错，
让模型能立刻改正重试（和 `Grep` 拒绝未知 `output_mode` 的风格一致）。

## 4. 分层

三层，和审批链路一一对应：

```
core/tool/builtin/question.py       Question / Option / QuestionAsker 协议
core/tool/builtin/question_tools.py ask_user_question 工具 + 输入 TypedDict
cli/question.py                     QuestionDialog（方向键列表）+ CliQuestionAsker
```

- **core 层不认识 UI**。`QuestionAsker` 是单方法 Protocol：
  `async def ask(questions) -> Optional[Sequence[str]]`。返回 `None`
  表示用户取消整批；返回序列表示逐题答案，空串表示该题被跳过。
- **`ToolContext.asker`** 是新的注入点，默认 `None`。默认不是"总是说不知道的
  提问器"，而是 `None`——和 `skills_manager` / `template_manager` 的约定一致：
  没有就是没有，工具用散文报告，而不是解引用一个假对象。
- **CLI 层**实现提问器，`bootstrap` 在构造 `ToolContext` 时顺手装上
  （`asker=CliQuestionAsker(ui)`）。`bootstrap` 已经持有 `ui`，不需要新增
  必填参数，因此现有调用点与测试一行都不用改。

## 5. Schema 从 TypedDict 派生

注册表的原则是「schema 永远从注解派生，绝不手写」（见 `register.py` 模块文档）。
嵌套对象参数以前没有出现过，所以 `_annotation_to_schema` 只认基础类型和容器。

本特性给 `ToolManager` 的 schema 构建器补上 **PEP 589 `TypedDict`** 支持：

- `TypedDict` → `{"type": "object", "properties": {...}, "required": [...],
  "additionalProperties": false}`；
- `required` 取自 `__required_keys__`，因此「部分必填」用标准的
  `class _Required(TypedDict)` + `class Input(_Required, total=False)` 表达，
  不引入 `typing_extensions` / PEP 655，3.10 上一样工作；
- 嵌套 `List[TypedDict]`、`Optional[...]` 自然递归；
- 类 docstring 非空时作为该对象 schema 的 `description`，注解即文档。

这样 `AskUserQuestion` 的 schema 仍然是派生的，`register.py` 里
`parameters_schema` 依旧一次都没有传过。

## 6. CLI 交互

### 6.1 面板

每个问题一个面板，多题 = 连续多个面板。面板是 `prompt_toolkit` 的
`Application`（`full_screen=False`），画在当前输入行处，退出时擦除：

```
Question 1/2 · 数据库
迁移用哪个数据库？

  ❯ 1. PostgreSQL — 沿用生产引擎
    2. SQLite — 只在测试里用
    3. Other — type your own answer

  ↑/↓ move · Enter select · 1-9 pick · Esc cancel
```

- `header` 为空时标题只有 `Question 1/2`；`header` 已在工具层截到 12 字符。
- `Other` 行永远存在，是自由文本的唯一入口（与 Claude Code 一致）。
- 多选时行首多一个勾选标记（`◉` 选中 / `○` 未选），提示行改为
  `Space toggle · Enter confirm · 1-9 toggle`。
- 长描述换行而不是截断：截断会让两个选项看起来一样，而选项正是要被读的。
- 光标不出现在面板里（`show_cursor=False`），列表本身不是输入行。
- `Other` 的 `description` 固定为 `type your own answer`，不占用模型给的
  选项名额。

面板文本由纯函数 `panel_lines(question, *, index, total, cursor, chosen)`
生成，返回 `(style, text)` 片段列表。渲染与状态分离，测试断言拼接后的
纯文本即可，不需要终端。

### 6.2 按键

| 键 | 单选 | 多选 |
| --- | --- | --- |
| `Esc` / `Ctrl+C` / `Ctrl+D` | 取消整批 | 取消整批 |
| `↑` / `↓` | 移动光标，到边界即停 | 同 |
| `Enter` | 选中光标项并确认 | 确认已勾选项；一项未勾＝跳过该题 |
| `Space` | 无动作 | 切换光标项的勾选 |
| `1`–`9` | 选中第 n 项并直接确认 | 切换第 n 项的勾选 |

数字键的意义是「我不想按方向键」：单选下等价于「移过去 + 回车」，
多选下等价于「移过去 + 空格」。越界的数字什么也不做。

### 6.3 Other 与跳过

- 光标在 `Other` 上回车后，Application 退出，`CliQuestionAsker` 用
  `ui.ask()` 收一行文本：非空即是该题的答案（原文，不做任何加工），
  空行表示跳过该题（返回 `""`）。
- 单选没有别的跳过途径——`Other` 留空就是跳过。多选下 `Enter` 时一项未勾
  也是跳过。
- `ui.ask()` 期间的 `Ctrl+C` / `Ctrl+D` 按「取消整批」处理，不是跳过：
  用户表达的是"别问了"，而不是"这题我不答"。

### 6.4 并发与打断

- 一个 `asyncio.Lock` 串行化整批问答：两个子代理同时提问时，第二个排队。
- 批次开始前若 `ui.prompt_active` 为真（用户正在主提示行上打字），
  不抢输入，直接按「取消」返回 `None`，并 `note` 一行。
  `CliUI.ask` 在第一次 `await` 之前就把 `prompt_active` 置真，因此
  「检查标志」与「进入面板」之间没有让出点；这个标志覆盖的是行式输入
  （REPL 提示、审批提示、`Other` 的自由文本）。
- 提问面板是独立的 `prompt_toolkit Application`，从不设置 `prompt_active`，
  所以它改用 `ui.terminal_busy` 这个共享的终端所有权标志：
  - `CliQuestionAsker` 在整批开始前 `claim_terminal()`，覆盖所有面板与
    `Other` 的自由文本追问，在 `finally` 中 `release_terminal()`，取消或
    外部中断都不会把所有权遗留给下一条输入。
  - `CliApprover._ask_with_lock_held` 在打开审批提示前检查该标志，为真时
    拒绝请求并给出「有提问正在进行」的提示，而不是在同一 stdin 上叠第二个
    提示。这个提示与 `prompt_active` 的「你正在打字」刻意区分。
  - `CliUI.read_prompt` 先 `wait_for_terminal()` 再开 REPL 提示，等当前批次
    结束，而不是盖在面板上。
  - `claim_terminal()` 的检查与置位之间没有 `await`，两个并发界面不可能
    同时看到一个空闲终端。
- `Application` 自己不抛 `KeyboardInterrupt`：三个打断键都绑成正常退出，
  取消是返回值而不是异常。仍然在 `dialog.run()` 外面兜一层
  `KeyboardInterrupt` / `EOFError`，因为管道关闭之类的外部中断不该炸掉回合。
- 整批前后 `pause_live` / `resume_live`，且 `resume_live` 放在 `finally` 里。

### 6.5 无终端可测

`Application` 不显式传 input/output 时用 `get_app_session()` 的当前值，
测试用 `create_app_session(input=create_pipe_input(), output=DummyOutput())`
包住即可无终端驱动——已在 prompt_toolkit 3.0.53 上验证 `↓ ↓ Enter`
能取到第 3 项。这条是本设计敢选方向键方案的前提。

## 7. 影响面

| 文件 | 变更 |
| --- | --- |
| `core/tool/builtin/question.py` | 新增：`Option`、`Question`、`QuestionAsker`、上限常量 |
| `core/tool/builtin/question_tools.py` | 新增：`ask_user_question` + 输入 `TypedDict` |
| `core/tool/builtin/context.py` | `ToolContext.asker: Optional[QuestionAsker] = None`；模块文档十二 → 十三 |
| `core/tool/builtin/register.py` | 注册表新增一行；全部「十二 / 十一」计数改为十三 / 十二 |
| `core/tool/builtin/__init__.py` | 包文档的「五个工具模块 / 十二个协程」计数同步 |
| `core/tool/tool_manager.py` | `_annotation_to_schema` 支持 `TypedDict` |
| `cli/question.py` | 新增：`Draft`、`panel_lines`、`QuestionDialog`、`CliQuestionAsker` |
| `cli/bootstrap.py` | 构造 `ToolContext` 时装上 `CliQuestionAsker(ui)` |
| `README.md` | 「Interactive CLI」补一段用户可见的行为说明 |
| `test/` | 8 个新/改测试文件（见实施计划） |

两处刻意不动：

- `cli/format.py` 的 `_PARAM_BY_TOOL` 不加 `AskUserQuestion`。`questions` 是
  列表，压成一行会把整批问题塞进工具调用行，而面板紧接着就会完整显示。
  工具行保持 `● AskUserQuestion`，与本来就没有参数可显示的 `ListAgent` 一致。
- `tui/` 不接线，理由见 §2。

## 8. 验收

1. `pytest` 全绿（基线 + 新增用例）；
2. `AskUserQuestion` 出现在 `tool_schemas("agent")` 里，`questions` 是数组，
   `items` 是对象且带 `required: ["options", "question"]`；
3. `panel_lines` 的纯文本有用例：编号、`header`、`Other` 行、多选标记、
   提示行两种形态；
4. `QuestionDialog` 用管道输入驱动：`↓ ↓ Enter` 取第 3 项、`2` 直接取第 2 项、
   多选 `Space` + `Enter` 取两项、`Esc` / `Ctrl+C` 取消；
5. `CliQuestionAsker` 用假 UI + 假 dialog：多选拼接、`Other` 文本、空行跳过、
   打字中拒绝、spinner 平衡、两批不重叠、打断按取消；
6. 无提问器时工具返回 `Error: ... unavailable ...`，不抛异常、不挂起；
7. 回合级：脚本化 provider 驱动一次 `AgentRuntime.run`，`AskUserQuestion`
   被真实调用、答案进入 `tool_result`、模型带着答案继续同一回合；
8. `black --check` / `isort --check` 干净，`pylint src/mitocode` 不低于 8/10。
