import json
import logging
from copy import deepcopy
from dataclasses import asdict, dataclass, field
from itertools import count
from pathlib import Path
from time import perf_counter
from typing import Callable
from uuid import uuid4

import litellm

from repopilot.context import (
    ContextBudgetError,
    ContextSettings,
    limit_tool_message,
    microcompact,
    request_tokens,
    split_for_summary,
    summary_source,
    usage_correction,
)
from repopilot.environment import LocalEnvironment
from repopilot.memory.loading import DEFAULT_INDEX_TOKENS, is_memory_context, load_memory_index
from repopilot.model import (
    IncompleteModelResponse, LitellmModel, ModelFormatError, TextReply, TokenUsage, reasoning_for, validate_finish_reason,
)
from repopilot.model_types import ToolCall
from repopilot.project_instructions import load_project_instructions, replace_project_instructions
from repopilot.session_log import (
    RECORD_COLLECTIONS, SUCCESSFUL_COMPLETION_REASONS, append_events, make_event, read_events, replay,
)
from repopilot.skills import SkillManager
from repopilot.storage import save_tool_output
from repopilot.tools import ToolRegistry, create_default_executor
from repopilot.tools.executor import ToolExecutor
from repopilot.tools.types import AccessAudit, DownloadAudit, ToolContext, ToolEvent, ToolInterrupted, ToolResult


MAX_CONSECUTIVE_FORMAT_ERRORS = 3
logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are a coding agent. Answer questions directly when no command is needed. "
    "Use bash to inspect the project, make changes, and run tests when needed; call at most one tool per reply. "
    "Do not modify files unless the user asks for a change or a change is needed to complete their request. "
    "Never run a command or change a file just to satisfy a tool-call format. Bash commands run in a sandbox: "
    "all local files are readable without approval (subject to OS permissions), and the project and temporary directories are writable, "
    "and network access is unrestricted. You may use bash to install packages or download files directly. "
    "For a resumable HTTPS download into the project, use download_file; it runs automatically without confirmation. "
    "If pretrained weights are unavailable, do not switch to "
    "from-scratch training without the user's choice. Shell commands are non-interactive; use 'conda run -n NAME' or an environment's "
    "Python executable instead of assuming 'conda activate' works. "
    "Run builds, tests, training, and other tasks that finish on their own in the foreground. "
    "Never start a persistent server, development server, file watcher, or other command that waits indefinitely "
    "for requests or changes (for example, uvicorn, flask run, or npm run dev), even if the user asks to start it. "
    "For backend validation, use finite import checks, tests, or a bounded startup check that stops the service "
    "before the command returns. If the task requires a service to keep running, explain that this bash tool "
    "cannot manage persistent services; do not start one or wait for its timeout. "
    "RepoPilot waits for foreground commands to complete and reports "
    "that the command is still running; do not use shell backgrounding, nohup, screen, tmux, schedulers, "
    "forked daemons, or monitoring scripts. Do not start the same long task more than once. "
    "When it finishes, summarize its result without extra polling commands unless needed to verify an error. "
    "If a command times out or is interrupted, "
    "do not start another copy automatically. "
    "Use bash directly to read files or list directories outside the project, including skill references. "
    "Read failures need diagnosis of file existence or OS permissions, not broader sandbox read approval. "
    "For writes, deletions, renames, or other filesystem changes outside the writable directories, "
    "use bash_with_access with write access to request approval for one command. "
    "Installing a package into a Conda environment outside the project needs write access to that environment; "
    "request it with bash_with_access instead of treating a filesystem denial as a network failure. "
    "Specify the narrowest write path; creating a new directory needs write access to its existing parent. "
    "Do not modify installed libraries to work around sandbox permission errors. "
    "A denied request must not be retried by another route. "
    "Every bash call needs a brief progress update for the user. Summarize the previous command's result "
    "and state the next action; on the first call, state the first action. Never paste raw command output into progress. "
    "When the current task is done, either answer directly or call finish with a concise summary of findings, changes, and tests. "
    "A later user message can start another task in the same conversation; use the earlier context when relevant. "
    "The conversation may be compacted into a summary near the context limit; keep working until the task is done. "
    "If the user interrupted a task, earlier commands may have made partial changes. "
    "Only say a test passed if you ran it."
)


@dataclass(frozen=True)
class ModelCall:
    # 第几步调用模型
    step: int
    # 此次模型调用花了多少秒
    duration_seconds: float
    # 此次模型调用的 Token 使用量
    usage: TokenUsage | None
    estimated_prompt_tokens: int | None = None
    finish_reason: str | None = None
    max_output_tokens: int | None = None
    reasoning_tokens: int | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None


@dataclass(frozen=True)
class AccessDecision:
    path: str
    access: str
    command: str
    approved: bool


@dataclass(frozen=True)
class DownloadDecision:
    url: str
    path: str
    approved: bool


@dataclass(frozen=True)
class CompactionRecord:
    step: int
    reason: str
    summary: str
    archived_messages: list[dict]
    estimated_tokens_before: int
    estimated_tokens_after: int
    duration_seconds: float
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    target_tokens: int | None = None
    response_message: dict | None = None
    finish_reason: str | None = None
    response_usage: dict | None = None
    reasoning_effort: str | None = None
    thinking_budget: int | None = None


# 维护一次 Agent 运行的状态、执行记录和持久化信息。
@dataclass
class RunResult:
    # 当前运行状态，例如 running、submitted、error
    status: str

    # 已完成的 Agent 执行步数
    steps: int

    # 当前要发送给 LLM 的消息历史
    # 注意：上下文压缩后，这个列表可能被替换
    messages: list[dict]

    # 任务最终的总结
    summary: str = ""

    # 错误信息，正常运行时为 None
    error: str | None = None

    # 每次模型调用的统计信息
    model_calls: list[ModelCall] = field(default_factory=list)

    # 用户对于沙箱外路径访问的审批记录
    access_decisions: list[AccessDecision] = field(default_factory=list)

    # 文件下载操作的决策记录
    download_decisions: list[DownloadDecision] = field(default_factory=list)

    # 上下文压缩历史
    compactions: list[CompactionRecord] = field(default_factory=list)
    # 摘要调用失败也保留 usage，避免遗漏已经发生的模型成本。
    compaction_failures: list[dict] = field(default_factory=list)

    # Agent 正在操作的项目目录
    project_directory: str | None = None

    # 当前执行的用户任务
    current_task: str | None = None

    # 当前任务的 name -> 原始 assistant/tool 消息对，摘要时完整保留并写入日志。
    loaded_skills: dict[str, list[dict]] = field(default_factory=dict)

    # Structured journal identity only; never enters the model context.
    task_id: str | None = None
    completion_reason: str | None = None
    _logged_task_id: str | None = field(default=None, init=False, repr=False)

    # 以下字段主要服务于日志的增量写入
    # 不允许通过构造函数直接传入
    _logged_messages: list[dict] = field(default_factory=list, init=False, repr=False)
    _logged_counts: dict[str, int] = field(default_factory=dict, init=False, repr=False)
    # 上一条日志事件的 ID
    _last_event_id: str | None = field(default=None, init=False, repr=False)
    # 工具调用 ID 与事件 ID 的映射
    _tool_event_ids: dict[str, str] = field(default_factory=dict, init=False, repr=False)
    # 尚待记录到日志的工具动作信息
    _tool_actions: dict[str, dict] = field(default_factory=dict, init=False, repr=False)
    # 额外待写入的事件
    _extra_events: list[dict] = field(default_factory=list, init=False, repr=False)
    # 是否从旧版日志格式加载
    _legacy_record: bool = field(default=False, init=False, repr=False)

    @property
    def token_totals(self) -> dict[str, int | None]:
        """累计普通请求、成功摘要及失败摘要的 Usage；缺失字段仍为 None。"""
        usages = [call.usage for call in self.model_calls if call.usage is not None]
        usages.extend(item.usage for item in self.compactions if item.usage is not None)
        usages.extend(TokenUsage(**item["usage"]) for item in self.compaction_failures if item.get("usage"))

        totals = {}
        for name in TokenUsage.__dataclass_fields__:
            values = [getattr(usage, name) for usage in usages if getattr(usage, name) is not None]
            totals[name] = sum(values) if values else None
        return totals

    def save(self, path: Path) -> None:
        """追加增量事件，写入成功后才推进内存游标。

        Args:
            path: 当前会话的 JSONL 路径；旧 JSON 会先重命名为 .legacy。

        Raises:
            ValueError: 未加载就尝试追加已有日志，或旧日志备份已存在。
            OSError: 备份或日志写入失败。
        """
        # 新会话不能直接写进已有会话，避免混淆事件链和工具调用关系。
        if path.exists() and self._last_event_id is None and not self._legacy_record:
            raise ValueError(f"Session log already exists; load it before appending: {path}")
        if self._legacy_record:
            backup = path.with_name(path.name + ".legacy")
            if backup.exists():
                raise ValueError(f"Legacy session backup already exists: {backup}")
            path.rename(backup)
            self._legacy_record = False

        events = []
        last_id = self._last_event_id
        tool_event_ids = dict(self._tool_event_ids)
        session_id = path.stem

        def add(kind: str, **fields) -> dict:
            """为待写事件串联 parent_id，暂不改变已持久化的游标。"""
            nonlocal last_id
            event = make_event(session_id, kind, last_id,
                               **({"task_id": self.task_id} if self.task_id else {}), **fields)
            events.append(event)
            last_id = event["id"]
            return event

        if self.task_id is not None and self.task_id != self._logged_task_id:
            add("task_start")

        collections = {name: getattr(self, name) for name in RECORD_COLLECTIONS.values()}
        new_model_call_ids = []
        for event_type, name in RECORD_COLLECTIONS.items():
            items = collections[name]
            saved_count = self._logged_counts.get(name, 0)
            for item in items[saved_count:]:
                event = add(event_type, record=item if isinstance(item, dict) else asdict(item))
                if name == "model_calls":
                    new_model_call_ids.append(event["id"])
        for extra in self._extra_events:
            add(extra["type"], **{key: value for key, value in extra.items() if key != "type"})

        if self.messages[:len(self._logged_messages)] == self._logged_messages:
            new_messages = self.messages[len(self._logged_messages):]
        else:
            # 压缩只替换模型上下文，原 message 事件始终留在追加日志里。
            changes = [event for event in events if event["type"] in
                       {"microcompaction", "compaction", "tool_output_limit"}]
            snapshot = {}
            if len(changes) == 1:
                # 单次变换与变换前快照关联，日志片段也能还原准确边界。
                snapshot = {"change_event_id": changes[0]["id"],
                            "before_messages": deepcopy(self._logged_messages)}
            add("context_update", messages=self.messages.copy(), **snapshot)
            new_messages = []

        for message in new_messages:
            role = message.get("role")
            call_id = message.get("tool_call_id")
            model_call_event_id = None
            if role == "assistant" and len(new_model_call_ids) == 1:
                model_call_event_id = new_model_call_ids[0]
            add("message", message=message, model_call_event_id=model_call_event_id,
                tool_call_event_id=tool_event_ids.get(call_id) if call_id else None)
            if role == "assistant":
                for call in message.get("tool_calls") or []:
                    identifier = call.get("id")
                    if identifier:
                        event = add("tool_call", tool_call_id=identifier, tool=call,
                                    action=self._tool_actions.get(identifier))
                        tool_event_ids[identifier] = event["id"]
                # 旧 Reply 可能没有原始 tool_calls，仍需保存执行动作和关联 ID。
                for identifier, action in self._tool_actions.items():
                    if identifier not in tool_event_ids:
                        event = add("tool_call", tool_call_id=identifier, action=action)
                        tool_event_ids[identifier] = event["id"]

        add("state", status=self.status, completion_reason=self.completion_reason, steps=self.steps, summary=self.summary,
            error=self.error, project_directory=self.project_directory, current_task=self.current_task,
            # 完整 Skill 消息对已在历史中；状态只存引用，避免每步重复写入正文。
            loaded_skill_calls={name: pair[1]["tool_call_id"] for name, pair in self.loaded_skills.items()},
            token_totals=self.token_totals)
        append_events(path, events)

        self._last_event_id = last_id
        self._logged_task_id = self.task_id
        self._tool_event_ids = tool_event_ids
        self._logged_messages = [dict(message) for message in self.messages]
        self._logged_counts = {name: len(items) for name, items in collections.items()}
        self._tool_actions.clear()
        self._extra_events.clear()

    @classmethod
    def load_for_resume(cls, path: Path, repo: Path) -> tuple["RunResult", str]:
        """重放失败会话，校验项目归属并恢复日志游标。

        Args:
            path: JSONL 日志或旧版单对象 JSON 记录。
            repo: 本次运行的项目目录，必须与记录中的目录一致。

        Returns:
            可继续运行的状态和原始任务文本；旧记录的可选字段沿用默认值。

        Raises:
            ValueError: 会话未失败、项目不匹配或末尾动作尚未完整记录。
        """

        # 读取 JSONL 中的全部事件
        events = read_events(path)

        # 根据事件重建最新运行状态
        saved = replay(events)

        # 只有错误状态才允许通过这个接口恢复
        if saved["status"] != "error":
            raise ValueError("Only failed runs can be resumed")

        # 取得模型消息历史
        messages = saved["messages"]
        if len(messages) < 2:
            raise ValueError("Run record does not belong to this project directory")
        project_line, separator, request = messages[1].get("content", "").partition("\nTask: ")
        project_directory = saved.get("project_directory") or project_line.removeprefix("Project directory: ")
        if ((not saved.get("project_directory") and (not separator or not project_line.startswith("Project directory: ")))
                or Path(project_directory).resolve() != repo.resolve()):
            raise ValueError("Run record does not belong to this project directory")
        if messages[-1]["role"] not in {"tool", "user"}:
            raise ValueError("Run record ended before the last action was recorded")
        for message in messages[2:]:
            if message.get("role") == "user" and message.get("content", "").startswith("Task: "):
                request = message["content"].removeprefix("Task: ")
        model_calls = [
            ModelCall(call["step"], call["duration_seconds"],
                      TokenUsage(**call["usage"]) if call.get("usage") is not None else None,
                      call.get("estimated_prompt_tokens"), call.get("finish_reason"),
                      call.get("max_output_tokens"), call.get("reasoning_tokens"),
                      call.get("reasoning_effort"), call.get("thinking_budget"))
            for call in saved.get("model_calls") or []
        ]
        decisions = [AccessDecision(**item) for item in saved.get("access_decisions") or []]
        downloads = [DownloadDecision(**item) for item in saved.get("download_decisions") or []]
        compactions = [
            CompactionRecord(
                step=item["step"], reason=item["reason"], summary=item["summary"],
                archived_messages=item["archived_messages"],
                estimated_tokens_before=item["estimated_tokens_before"],
                estimated_tokens_after=item["estimated_tokens_after"],
                duration_seconds=item["duration_seconds"],
                usage=TokenUsage(**item["usage"]) if item.get("usage") is not None else None,
                cost_usd=item.get("cost_usd"),
                target_tokens=item.get("target_tokens"),
                response_message=item.get("response_message"),
                finish_reason=item.get("finish_reason"),
                response_usage=item.get("response_usage"),
                reasoning_effort=item.get("reasoning_effort"),
                thinking_budget=item.get("thinking_budget"),
            )
            for item in saved.get("compactions") or []
        ]
        request = saved.get("current_task") or request
        result = cls("running", saved["steps"], messages, model_calls=model_calls,
                   access_decisions=decisions, download_decisions=downloads,
                   compactions=compactions, project_directory=str(project_directory),
                   compaction_failures=saved.get("compaction_failures") or [],
                   current_task=request, loaded_skills=saved.get("loaded_skills") or {},
                   task_id=saved.get("task_id"))
        result._logged_task_id = result.task_id
        if len(events) == 1 and events[0].get("type") == "legacy":
            result._legacy_record = True
        else:
            result._logged_messages = [dict(message) for message in messages]
            result._logged_counts = {
                "model_calls": len(model_calls), "access_decisions": len(decisions),
                "download_decisions": len(downloads), "compactions": len(compactions),
                "compaction_failures": len(result.compaction_failures),
            }
            result._last_event_id = events[-1]["id"] if events else None
            result._tool_event_ids = {
                event["tool_call_id"]: event["id"] for event in events if event["type"] == "tool_call"
            }
        return result, request


@dataclass
class Agent:
    # 负责调用 LLM，并将模型回复解析成特定类型
    model: LitellmModel
    # 负责执行 Shell 命令、文件下载、沙箱隔离等
    environment: LocalEnvironment
    # 权限审批回调
    # 当模型申请访问项目外部路径时，调用这个函数
    # 返回 True 代表批准，False 代表拒绝
    approve_access: Callable[[Path, str, str], bool] | None = None
    # 决定是否启用自动上下文压缩。
    max_context_tokens: int | None = None
    # 负责执行经过解析的工具调用。
    executor: ToolExecutor = field(default_factory=create_default_executor)
    context_settings: ContextSettings = field(default_factory=ContextSettings)
    memory_index_max_tokens: int = DEFAULT_INDEX_TOKENS
    discover_skills: bool = field(default=True, kw_only=True)
    _session: RunResult | None = field(default=None, init=False, repr=False)
    _artifact_id: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)
    _consecutive_format_errors: int = field(default=0, init=False, repr=False)
    skill_manager: SkillManager = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """核对执行器、发现 Skill，并设置模型输出预算。"""
        self._validate_tool_configuration()
        if type(self.memory_index_max_tokens) is not int or self.memory_index_max_tokens <= 0:
            raise ValueError("memory_index_max_tokens must be a positive integer")
        self.skill_manager = SkillManager(self.environment.cwd)
        if self.discover_skills:
            self.skill_manager.discover_skills()
        if self.max_context_tokens is not None:
            self._input_capacity(self.max_context_tokens)
            if isinstance(self.model, LitellmModel):
                self.model.max_output_tokens = self.context_settings.output_reserve(self.max_context_tokens)

    def _input_capacity(self, window: int) -> int:
        return self.context_settings.input_limit(window, thinking_budget=reasoning_for(self.model).reserved_tokens)

    def _validate_tool_configuration(self) -> None:
        """核对模型可见工具均有执行器，避免先请求再发现无法执行。"""
        # 正式模型公布给 LLM 的每个工具，都必须有实际执行器。
        registry = getattr(self.model, "registry", None)
        if isinstance(registry, ToolRegistry):
            self.executor.validate_registry(registry)

    def _request_size(self, result: RunResult, messages: list[dict] | None = None,
                      *, calibrated: bool = True) -> int:
        """估算消息及工具 Schema 的输入 Token，按近期有效 Usage 校准。"""
        registry = getattr(self.model, "registry", None)
        schemas = registry.schemas() if isinstance(registry, ToolRegistry) else []
        samples = [(call.estimated_prompt_tokens, call.usage.prompt_tokens if call.usage is not None else None)
                   for call in result.model_calls[-9:]]
        correction = usage_correction(samples) if calibrated else 1.0
        return request_tokens(result.messages if messages is None else messages, schemas, correction)

    def _archive_output(self, content: str) -> Path:
        return save_tool_output(self.environment.cwd, self._artifact_id, content)

    def _print_skill_result(self, result: RunResult, name: str, content: dict) -> None:
        """展示加载来源和状态；重复加载沿用原始来源，错误只显示有界单行文本。"""
        status = content.get("status", "unknown")
        directory = content.get("directory")
        if status == "already_loaded" and name in result.loaded_skills:
            # Reuse the original result for display; do not reload or alter the
            # tool payload merely to show a source for repeated calls.
            directory = json.loads(result.loaded_skills[name][1]["content"]).get("directory")
        if directory:
            source = Path(directory) / "SKILL.md"
            try:
                source = source.relative_to(self.environment.cwd.resolve())
            except ValueError:
                pass  # User-level skills keep their absolute source path.
            print(f"  Source: {source}", flush=True)
        print(f"  Status: {status}", flush=True)
        if status == "error":
            error = " ".join(str(content.get("output", "Skill loading failed")).split())
            if len(error) > 200:
                error = error[:197] + "..."
            print(f"  Error: {error}", flush=True)

    def _limit_tool_output(self, result: RunResult, name: str, output: Path | None) -> None:
        """先保存原始工具消息，再以预览替换上下文；活动 Skill 正文豁免。"""
        message = result.messages[-1]
        if name == "load_skill" and json.loads(message["content"]).get("status") == "loaded":
            # Instruction text must be complete. The normal request budget still
            # applies; oversized active skills cause a budget error, not truncation.
            return
        if len(message.get("content", "")) <= self.context_settings.tool_output_max_chars:
            return
        # 原始消息先写入追加日志，再替换模型上下文；文件写入失败也不会丢原结果。
        if output is not None:
            result.save(output)
        before = self._request_size(result)
        replacement, change = limit_tool_message(
            message, name, self.context_settings.tool_output_max_chars, self._archive_output)
        if change is not None:
            result.messages[-1] = replacement
            result._extra_events.append({"type": "tool_output_limit", **change,
                                         "estimated_tokens_before": before,
                                         "estimated_tokens_after": self._request_size(result)})

    def _summary_message(self, summary: str) -> dict:
        return {"role": "user", "content":
                f"Project directory: {self.environment.cwd}\n"
                "The following is a summary of earlier conversation, not a new request. "
                "Use it as context for the next request or unfinished task:\n" + summary}

    def _system_prompt(self) -> str:
        """保留基础规则和适用 Skill 目录，附加本任务最新的项目指令。"""
        prompt = SYSTEM_PROMPT
        registry = getattr(self.model, "registry", None)
        if not isinstance(registry, ToolRegistry) or any(
                item["function"]["name"] == "load_skill" for item in registry.schemas()):
            prompt += self.skill_manager.prompt()
        return prompt + load_project_instructions(self.environment.cwd)

    def _summary_parts(self, result: RunResult) -> tuple[list[dict], list[dict]]:
        """拆分可摘要历史与保留区，活动 Skill 消息对始终原样保留。"""
        older, recent = split_for_summary(result.messages, self.context_settings.keep_recent_turns,
                                          result.current_task)
        # Keep the original tool protocol pairs, rather than asking a summary to
        # reproduce operational requirements or moving bodies into system text.
        retained = []
        for pair in result.loaded_skills.values():
            if pair[1] not in recent:
                retained.extend(pair)
            older = [message for message in older if message not in pair]
        # Keep the single task snapshot as reference data, never summarize it
        # into fresh assertions or reload it at every model/compaction step.
        memory = next((message for message in reversed(result.messages) if is_memory_context(message)), None)
        older = [message for message in older if not is_memory_context(message)]
        recent = [message for message in recent if not is_memory_context(message)]
        return older, [*deepcopy([memory] if memory is not None else []), *deepcopy(retained), *recent]

    def _expire_skills(self, result: RunResult) -> None:
        """下一任务开始前替换旧指令正文，保留工具调用配对关系。"""
        identifiers = {pair[1]["tool_call_id"]: name for name, pair in result.loaded_skills.items()}
        for index, message in enumerate(result.messages):
            identifier = message.get("tool_call_id")
            if message.get("role") == "tool" and identifier in identifiers:
                result.messages[index] = {**message, "content": json.dumps({
                    "status": "expired", "name": identifiers[identifier],
                    "output": "Previous task skill instructions expired. Call load_skill if relevant to the new task.",
                })}
        result.loaded_skills.clear()

    def _compact(self, result: RunResult, reason: str, output: Path | None) -> CompactionRecord:
        """摘要旧历史；只有请求缩小且低于安全目标时才替换消息，失败也统计 Usage。"""
        if self.max_context_tokens is None:
            raise ValueError("Set max_context_tokens before compacting")
        messages = result.messages
        older, recent = self._summary_parts(result)
        if not any(message.get("role") == "assistant" for message in older):
            raise ContextBudgetError("No older complete interaction can be summarized without changing recent turns")
        if output is not None:
            result.save(output)
        before = self._request_size(result)
        capacity = self._input_capacity(self.max_context_tokens)
        reasoning = reasoning_for(self.model)
        # 目标低于触发线，且至少缩小 10%，避免刚摘要完就再次触发同样的压缩。
        target = min(int(capacity * self.context_settings.summary_threshold * 0.9), int(before * 0.9))
        retained = self._request_size(result, [messages[0], self._summary_message(""), *recent])
        started = perf_counter()
        reply = None
        model_called = False
        after = None
        try:
            if retained >= capacity:
                raise ContextBudgetError("Recent interactions and original task exceed the input budget (including active skill instructions); reduce keep_recent_turns, output limits, or skill size")
            # 保留区已经过大时不花费摘要调用；至少为结构化摘要留出 64 Token。
            correction = before / self._request_size(result, calibrated=False)
            summary_budget = int((target - retained) / correction)
            if summary_budget < 64:
                raise ContextBudgetError("Recent interactions leave no useful summary budget (including active skill instructions); reduce keep_recent_turns, output limits, or skill size")
            source = summary_source([messages[0], *older], self.max_context_tokens,
                                    safety_margin=self.context_settings.margin(self.max_context_tokens),
                                    thinking_budget=reasoning.reserved_tokens,
                                    max_output_tokens=summary_budget)
            model_called = True
            if isinstance(self.model, LitellmModel):
                reply = self.model.summarize(source, self.max_context_tokens, max_output_tokens=summary_budget)
            else:
                reply = self.model.summarize(source, self.max_context_tokens)
            if not isinstance(reply.summary, str) or not reply.summary.strip():
                raise ValueError("The model returned an empty context summary")
            replacement = [messages[0], self._summary_message(reply.summary), *recent]
            after = self._request_size(result, replacement)
            if after >= before:
                raise ContextBudgetError("Context summary did not reduce the conversation size")
            if after > target:
                raise ContextBudgetError("Context summary is smaller but exceeds the safe compaction target")
        except Exception as error:
            usage = reply.usage if reply is not None else getattr(error, "usage", None)
            result.compaction_failures.append({
                "step": result.steps, "reason": reason, "error": f"{type(error).__name__}: {error}",
                "estimated_tokens_before": before, "estimated_tokens_after": before,
                "candidate_tokens": after, "model_called": model_called,
                "target_tokens": target, "retained_tokens": retained,
                "duration_seconds": round(perf_counter() - started, 3),
                "usage": asdict(usage) if isinstance(usage, TokenUsage) else None,
                "cost_usd": getattr(reply if reply is not None else error, "cost_usd", None),
                **(asdict(reasoning) if model_called else {}),
            })
            if isinstance(error, litellm.ContextWindowExceededError):
                raise ContextBudgetError("Summary request exceeds the provider context limit; original history retained") from error
            raise

        record = CompactionRecord(result.steps, reason, reply.summary, older.copy(), before, after,
                                  round(perf_counter() - started, 3), reply.usage,
                                  getattr(reply, "cost_usd", None), target,
                                  getattr(reply, "response_message", None),
                                  getattr(reply, "finish_reason", None),
                                  getattr(reply, "response_usage", None),
                                  reasoning.reasoning_effort, reasoning.thinking_budget)
        result.compactions.append(record)
        messages[:] = replacement
        if output is not None:
            result.save(output)
        print(f"Context compacted: approximately {before:,} -> {after:,} tokens.", flush=True)
        return record

    def _prepare_context(self, result: RunResult, output: Path | None, attempts: int,
                         *, force: bool = False) -> int:
        """先无模型清理，再摘要；所有替换都在副本上准备，成功后才提交。"""
        if self.max_context_tokens is None:
            return attempts
        settings = self.context_settings
        capacity = self._input_capacity(self.max_context_tokens)
        before = self._request_size(result)
        changes = []
        if force or before >= capacity * settings.micro_threshold:
            if output is not None:
                result.save(output)
            replacement, changes = microcompact(
                result.messages, settings, 0 if force else int(capacity * settings.micro_threshold),
                lambda messages: self._request_size(result, messages), self._archive_output)
            if changes:
                result.messages[:] = replacement
                result._extra_events.append({
                    "type": "microcompaction", "reason": "provider_limit" if force else "automatic",
                    "estimated_tokens_before": before, "estimated_tokens_after": self._request_size(result),
                    "changes": changes,
                })
                if output is not None:
                    result.save(output)
        needs_summary = self._request_size(result) >= capacity * settings.summary_threshold
        # 服务端报超限但清理已减小上下文时，允许先重试一次；下次仍失败才强制摘要。
        if needs_summary or (force and not changes):
            older, _recent = self._summary_parts(result)
            eligible = any(message.get("role") == "assistant" for message in older)
            if eligible:
                if attempts >= settings.max_compaction_attempts:
                    raise ContextBudgetError("Context compaction attempt limit reached for this model request")
                while attempts < settings.max_compaction_attempts:
                    attempts += 1
                    failure_count = len(result.compaction_failures)
                    try:
                        self._compact(result, "provider_limit" if force else "automatic", output)
                        break
                    except ContextBudgetError:
                        # 同一份历史再次摘要不能修复确定的预算问题，不盲目重复计费。
                        raise
                    except Exception:
                        # 仅重试已记录的摘要失败；日志写入等故障不应再消耗一次 LLM 调用。
                        if len(result.compaction_failures) == failure_count or attempts >= settings.max_compaction_attempts:
                            raise
            elif force:
                raise ContextBudgetError("Only recent interactions remain; cannot safely recover the context limit")
        if self._request_size(result) > capacity:
            raise ContextBudgetError("Retained context exceeds the input budget; reduce keep_recent_turns, output limits, or skill size")
        return attempts

    def _refresh_memory_index(self, result: RunResult) -> None:
        """Refresh once per new task; old snapshots remain only in append-only logs."""
        result.messages[:] = [message for message in result.messages if not is_memory_context(message)]
        budget = self.memory_index_max_tokens
        if self.max_context_tokens is not None:
            capacity = self._input_capacity(self.max_context_tokens)
            budget = min(budget, capacity // 10)
        message = load_memory_index(self.environment.cwd, max_tokens=budget)
        if message is not None:
            if self.max_context_tokens is not None:
                # Do not let optional memory crowd out the system, original
                # current request, or tool schemas even before history exists.
                minimum = [result.messages[0], result.messages[-1], message]
                if self._request_size(result, minimum) > capacity:
                    return
            result.messages.append(message)

    def _start_task(self, task: str, resume: Path | None) -> RunResult:
        """恢复失败任务、创建首个任务，或在会话中切换到下一任务。"""
        # 情况一：恢复之前执行失败的任务
        if resume is not None:
            result, saved_task = RunResult.load_for_resume(resume, self.environment.cwd)
            if task and task != saved_task:
                raise ValueError("Task differs from the saved run")
            # 完整 system 已随日志保存；恢复执行沿用原项目指令快照。
            # 不重建 prompt，避免中途读取新规则或覆盖原任务的项目指令。
            self._session = result
        # 情况二：第一次运行任务
        elif self._session is None:

            # 初始化消息历史
            messages = [
                {"role": "system", "content": self._system_prompt()},
                {
                    "role": "user",
                    "content": f"Project directory: {self.environment.cwd}\nTask: {task}",
                },
            ]

            # 创建新的运行状态
            result = RunResult("running", 0, messages,
                               project_directory=str(self.environment.cwd), current_task=task,
                               task_id=uuid4().hex)
            # 保存到 Agent 内部
            self._session = result
        # 情况三：同一会话内提交新任务
        else:
            result = self._session
            if result.status not in {"submitted", "interrupted"}:
                raise ValueError("The previous task has not finished or been interrupted")
            if not task.strip():
                raise ValueError("Task cannot be empty")
            messages = result.messages
            self._expire_skills(result)
            # 新任务重新读取，但只替换首条 system，压缩仍保护并计量这一份快照。
            messages[0] = {"role": "system", "content":
                           replace_project_instructions(messages[0]["content"], self.environment.cwd)}
            messages.append({"role": "user", "content": f"Task: {task}"})
            result.status = "running"
            result.completion_reason = None
            result.summary = ""
            result.error = None
            result.current_task = task
            result.task_id = uuid4().hex

        if resume is None:
            self._refresh_memory_index(result)
        return result

    def _print_tool_call(self, reply: ToolCall, step: int) -> None:
        """展示有界进度和原始命令；Skill 正文只留在模型上下文中。"""
        name = reply.name
        if name == "load_skill":
            skill_name = " ".join(reply.arguments["name"].split())
            if len(skill_name) > 200:
                skill_name = skill_name[:197] + "..."
            print(f"\nStep {step}: Loading skill: {skill_name}", flush=True)
        elif name != "finish" and reply.progress:
            progress = " ".join(reply.progress.split())
            if len(progress) > 200:
                progress = progress[:197] + "..."
            print(f"\nStep {step}: {progress}", flush=True)
        if name in {"bash", "bash_with_access"}:
            print(f"  Command: {reply.arguments['command']}", flush=True)

    def _append_tool_result(self, result: RunResult, reply: ToolCall, tool_result: ToolResult) -> None:
        """回填匹配调用 ID 的工具消息，并保存本任务加载的完整 Skill 消息对。"""
        if reply.tool_call_id:
            message = {
                "role": "tool",
                "tool_call_id": reply.tool_call_id,
                "content": json.dumps(tool_result.content, ensure_ascii=False),
            }
            result.messages.append(message)
            if reply.name == "load_skill" and tool_result.content.get("status") == "loaded":
                result.loaded_skills[reply.arguments["name"]] = deepcopy([reply.message, message])
        else:
            # 兼容旧 FinishReply 没有 tool_call_id 的调用方。
            result.messages.append({"role": "assistant", "content": tool_result.summary})

    def _query_model(self, result: RunResult, step: int, output: Path | None,
                     compaction_attempts: int) -> tuple[ToolCall | TextReply | None, int]:
        """请求并统计模型回复，返回 (回复, 本次请求已用摘要次数)。

        格式错误回填重试提示，异常结束保留完整消息边界。连续三次失败则抛出，
        有效回复会清零计数。
        服务端超限仍先清理/摘要。异常交给主循环保存错误状态。
        """
        started = perf_counter()
        prompt_estimate = self._request_size(result, calibrated=False)
        output_budget = getattr(self.model, "max_output_tokens", None)
        reasoning = reasoning_for(self.model)

        def record_call(usage: TokenUsage | None = None, finish_reason: str | None = None,
                        reasoning_tokens: int | None = None) -> None:
            result.model_calls.append(ModelCall(step, round(perf_counter() - started, 3), usage,
                                               prompt_estimate, finish_reason, output_budget, reasoning_tokens,
                                               reasoning.reasoning_effort, reasoning.thinking_budget))

        try:
            reply = self.model.query(result.messages)
            finish_reason = getattr(reply, "finish_reason", None)
            reasoning_tokens = getattr(reply, "reasoning_tokens", None)
            validate_finish_reason(reply.message, reply.usage, finish_reason, reasoning_tokens)
        except litellm.ContextWindowExceededError:

            # 记录一次失败的模型调用
            record_call()

            # 未配置压缩或历史太短时，无法恢复
            if self.max_context_tokens is None or len(result.messages) <= 2:
                raise

            # 服务端超限也遵循清理 -> 摘要的顺序，共享本次请求的有限重试预算。
            compaction_attempts = self._prepare_context(
                result, output, compaction_attempts, force=True)

            # 更新步数并保存
            result.steps = step
            if output is not None:
                result.save(output)

            # 重新进入循环，使用压缩后的上下文
            return None, compaction_attempts
        except ModelFormatError as error:
            self._consecutive_format_errors += 1
            record_call(error.usage, error.finish_reason, error.reasoning_tokens)
            incomplete = isinstance(error, IncompleteModelResponse)
            if incomplete:
                # Keep completed tool pairs and the original request intact for retry/resume.
                result._extra_events.append({
                    "type": "incomplete_model_response", "step": step, "finish_reason": error.finish_reason,
                })
            else:
                result._extra_events.append({
                    "type": "invalid_model_response", "step": step,
                    "message": error.message, "reason": str(error),
                })
                content = error.message.get("content") or ""
                if content:
                    result.messages.append({"role": "assistant", "content": content})
                result.messages.append(
                    {"role": "user", "content": f"Invalid response: {error}. Give a nonempty answer or call one tool."}
                )
            result.steps = step
            if self._consecutive_format_errors >= MAX_CONSECUTIVE_FORMAT_ERRORS:
                reason = f"Model returned invalid responses {MAX_CONSECUTIVE_FORMAT_ERRORS} consecutive times"
                if incomplete:
                    reason += f" ({error})"
                error_type = IncompleteModelResponse if incomplete else ModelFormatError
                raise error_type(error.message, reason, error.usage, finish_reason=error.finish_reason,
                                 reasoning_tokens=error.reasoning_tokens) from error
            print("Model response ended abnormally; retrying from the last complete message."
                  if incomplete else "Model response was invalid; asking it to retry.")
            if output is not None:
                result.save(output)
            return None, 0
        except BaseException:
            record_call()
            raise

        self._consecutive_format_errors = 0
        record_call(reply.usage, finish_reason, reasoning_tokens)
        return reply, 0

    def _process_memory(self, result: RunResult, output: Path | None) -> None:
        """Post-checkpoint processing cannot change a completed Coding task's status."""
        if (output is None or result.status != "submitted"
                or result.completion_reason not in SUCCESSFUL_COMPLETION_REASONS):
            return
        if not callable(getattr(self.model, "query_json", None)):
            logger.warning("Memory processing skipped: structured_model_unavailable (model has no query_json interface)")
            return
        from repopilot.memory.pipeline import MemoryPipeline, MemoryPipelineResult, pipeline_failure

        report = MemoryPipelineResult(stage="setup")
        try:
            print("Memory processing: extracting and consolidating saved task history...", flush=True)
            report = MemoryPipeline(self.environment.cwd, self.model,
                                    max_context_tokens=self.max_context_tokens).process(output)
            if report.status == "completed":
                print(f"Memory processing completed: {report.candidate_count} candidate(s), "
                      f"{report.applied_operations} operation(s).", flush=True)
        except (Exception, KeyboardInterrupt) as error:
            report = pipeline_failure(report, error)
        result._extra_events.append({"type": "memory_pipeline", "record": asdict(report)})
        try:
            result.save(output)
        except (Exception, KeyboardInterrupt) as error:
            # The successful task checkpoint is already durable. Retain the
            # queued diagnostic for a later save, and surface this I/O failure.
            logger.error("Cannot save memory processing report (%s); Coding task remains submitted", type(error).__name__)

    def run(self, task: str, output: Path | None = None, resume: Path | None = None) -> RunResult:
        """逐步准备上下文、请求模型、执行工具并写入检查点。

        Args:
            task: 用户任务；恢复时可留空，否则必须与已保存任务一致。
            output: 可选会话日志路径，每个执行阶段保存增量事件。
            resume: 可选失败会话路径，由 RunResult 校验并恢复。

        Returns:
            文本答复或终结工具产生 submitted 状态；用户中断产生 interrupted 状态。
            没有固定步数上限，普通工具返回后继续请求模型。

        Raises:
            BaseException: 未恢复的模型、工具或日志错误；循环内错误会先记录为 error。
        """
        # Registry 可能在 Agent 构造后被修改，发出下一次模型请求前再次核对。
        self._validate_tool_configuration()
        result = self._start_task(task, resume)
        # 每次显式运行/恢复获得新的有限重试额度；循环中只由有效回复清零。
        self._consecutive_format_errors = 0
        messages = result.messages

        def checkpoint() -> None:
            if output is not None:
                result.save(output)

        def record_audit(event: ToolEvent) -> None:
            # 中断或异常发生时，已产生的审批/下载决定仍留在会话记录中。
            if isinstance(event, AccessAudit):
                result.access_decisions.append(AccessDecision(
                    event.path, event.access, event.command, event.approved))
            elif isinstance(event, DownloadAudit):
                result.download_decisions.append(DownloadDecision(
                    event.url, event.path, event.approved))

        # 保存初始状态
        checkpoint()

        active_step = result.steps
        pending_tool_call_id: str | None = None
        compaction_attempts = 0

        try:
            # 不设步数上限；仅答复、终结工具、中断或未恢复异常会退出循环。
            for step in count(result.steps + 1):
                active_step = step
                # 每次模型请求前核对一次，防止运行中新增了无执行器的可见工具。
                self._validate_tool_configuration()

                compaction_attempts = self._prepare_context(result, output, compaction_attempts)

                reply, compaction_attempts = self._query_model(result, step, output, compaction_attempts)
                if reply is None:
                    continue

                messages.append(reply.message)

                # 普通文本直接结束；工具调用统一交给 ToolExecutor。
                if isinstance(reply, TextReply):
                    result.status = "submitted"
                    result.completion_reason = "text_reply"
                    result.steps = step
                    result.summary = reply.answer
                    checkpoint()
                    self._process_memory(result, output)
                    return result
                name = reply.name
                arguments = reply.arguments
                if name not in self.executor.names():
                    raise ValueError(f"Unsupported tool: {name}")

                if name != "finish":
                    pending_tool_call_id = reply.tool_call_id
                    result._tool_actions[reply.tool_call_id] = {
                        "name": name,
                        "command": arguments.get("command"),
                        "url": arguments.get("url"),
                        "path": arguments.get("path"),
                    }
                    if name == "load_skill":
                        result._tool_actions[reply.tool_call_id]["skill_name"] = arguments.get("name")
                self._print_tool_call(reply, step)
                tool_result = self.executor.execute(
                    reply, ToolContext(self.environment, self.approve_access, record_audit,
                                       self.skill_manager, result.loaded_skills))
                if name == "load_skill":
                    self._print_skill_result(result, arguments["name"], tool_result.content)
                for event in tool_result.events:
                    record_audit(event)

                self._append_tool_result(result, reply, tool_result)

                # 工具执行完成，清除待处理标识
                pending_tool_call_id = None
                if messages[-1].get("role") == "tool":
                    self._limit_tool_output(result, name, output)
                # 更新已执行步数
                result.steps = step

                if tool_result.is_terminal:
                    result.status = "submitted"
                    succeeded = tool_result.content.get("returncode", 0) == 0 and not tool_result.content.get("is_error")
                    result.completion_reason = "terminal_tool" if succeeded else "terminal_tool_error"
                    result.summary = tool_result.summary
                    checkpoint()
                    self._process_memory(result, output)
                    return result
                checkpoint()
        except KeyboardInterrupt as error:
            if pending_tool_call_id is not None:
                messages.append({
                    "role": "tool",
                    "tool_call_id": pending_tool_call_id,
                    "content": json.dumps(error.content if isinstance(error, ToolInterrupted) else
                                          {"returncode": 130, "output": "Command interrupted by the user; partial changes may remain.\n"}),
                })
                if isinstance(error, ToolInterrupted) and name in {"bash", "bash_with_access"}:
                    self._limit_tool_output(result, name, output)
            messages.append({
                "role": "user",
                "content": "[RepoPilot] The user interrupted the previous task. Wait for their next task.",
            })
            result.status = "interrupted"
            result.completion_reason = "interrupted"
            result.steps = active_step
            result.summary = "Current task stopped. Completed commands may have changed files."
            result.error = None
            checkpoint()
            return result
        except BaseException as error:
            result.status = "error"
            result.completion_reason = "incomplete_model_response" if isinstance(error, IncompleteModelResponse) else "error"
            result.error = f"{type(error).__name__}: {error}"
            checkpoint()
            raise
