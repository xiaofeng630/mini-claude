import json
import logging
import time
from dataclasses import dataclass, field

import litellm

from repopilot.model_types import ToolCall
from repopilot.model_debug import capture_completion
from repopilot.context import summary_messages, summary_output_tokens
from repopilot.tools import ToolRegistry, create_default_registry
# 保留旧的导入名称供现有调用方使用，Schema 的唯一来源是 tools/schemas.py。
from repopilot.tools.schemas import BASH_TOOL, BASH_WITH_ACCESS_TOOL, DOWNLOAD_TOOL, FINISH_TOOL


logger = logging.getLogger(__name__)
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class ReasoningSettings:
    reasoning_effort: str | None = None
    thinking_budget: int | None = None

    def __post_init__(self) -> None:
        if self.reasoning_effort is not None and self.reasoning_effort not in REASONING_EFFORTS:
            raise ValueError(f"reasoning.reasoning_effort must be one of {', '.join(REASONING_EFFORTS)}")
        if self.thinking_budget is not None and (type(self.thinking_budget) is not int or self.thinking_budget <= 0):
            raise ValueError("reasoning.thinking_budget must be a positive integer")

    @classmethod
    def from_dict(cls, data: dict) -> "ReasoningSettings":
        if not isinstance(data, dict):
            raise ValueError("reasoning must be a JSON object")
        unknown = data.keys() - {"reasoning_effort", "thinking_budget"}
        if unknown:
            raise ValueError(f"Unknown reasoning setting(s): {', '.join(sorted(unknown))}")
        for name, value in data.items():
            if value is None:
                raise ValueError(f"reasoning.{name} cannot be null; omit it to use the provider default")
        return cls(**data)

    @property
    def reserved_tokens(self) -> int:
        return self.thinking_budget or 0

    def validate_model(self, model: str) -> None:
        if self == ReasoningSettings():
            return
        if not model.startswith("openai/"):
            raise ValueError("reasoning settings require an OpenAI-compatible model configured with the openai/ prefix")
        model_id = model.removeprefix("openai/").rsplit("/", 1)[-1].lower()
        if self.thinking_budget is not None and model_id.startswith(("glm-5.3", "deepseek-v4.1-flash")):
            raise ValueError("reasoning.thinking_budget is ignored by this model on Alibaba Cloud Model Studio")


def reasoning_for(model: object) -> ReasoningSettings:
    settings = getattr(model, "reasoning", None)
    return settings if isinstance(settings, ReasoningSettings) else ReasoningSettings()


class ModelFormatError(ValueError):
    """携带原始回复和已计费 Usage 的格式错误，供 Agent 记录并请求重试。"""

    def __init__(self, message: dict, reason: str, usage: "TokenUsage | None" = None,
                 *, finish_reason: str | None = None, reasoning_tokens: int | None = None):
        self.message = message
        self.usage = usage
        self.finish_reason = finish_reason
        self.reasoning_tokens = reasoning_tokens
        super().__init__(reason)


class IncompleteModelResponse(ModelFormatError):
    """The provider ended the response before it could be safely used."""


def _response_field(value: object, name: str):
    return value.get(name) if isinstance(value, dict) else getattr(value, name, None)


@dataclass(frozen=True)
class TokenUsage:
    """API 报告的 Token 统计；未提供的字段为 None，不能按零解释。"""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None

    @classmethod
    def from_response(cls, response: object) -> "TokenUsage | None":
        """兼容字典与 SDK 对象，只读取 Usage 及其中的缓存明细。"""
        usage = _response_field(response, "usage")
        if usage is None:
            return None
        details = _response_field(usage, "prompt_tokens_details")
        return cls(
            prompt_tokens=_response_field(usage, "prompt_tokens"),
            completion_tokens=_response_field(usage, "completion_tokens"),
            total_tokens=_response_field(usage, "total_tokens"),
            cache_read_tokens=_response_field(details, "cached_tokens"),
            cache_write_tokens=_response_field(details, "cache_write_tokens"),
        )


# 旧 Reply 类暂时保留给现有调用方；新模型解析只产生 ToolCall。
# 这些兼容属性让旧调用方也能经过 Agent 的统一工具名分派。
@dataclass(frozen=True)
class ModelReply:

    # 原始 assistant 消息
    # 后续需要加入 messages 历史
    message: dict

    # Shell 命令
    command: str

    # 工具调用 ID，用于匹配执行结果
    tool_call_id: str

    # 本次模型调用的 Token 消耗
    usage: TokenUsage | None = None

    # 展示给用户的进度说明
    progress: str = ""

    @property
    def name(self) -> str:
        return "bash"

    @property
    def arguments(self) -> dict[str, str]:
        return {"command": self.command, "progress": self.progress}


@dataclass(frozen=True)
class AccessReply:
    message: dict
    command: str
    path: str
    access: str
    tool_call_id: str
    usage: TokenUsage | None = None
    progress: str = ""

    @property
    def name(self) -> str:
        return "bash_with_access"

    @property
    def arguments(self) -> dict[str, str]:
        return {"command": self.command, "path": self.path, "access": self.access,
                "progress": self.progress}


@dataclass(frozen=True)
class DownloadReply:
    message: dict
    url: str
    path: str
    tool_call_id: str
    usage: TokenUsage | None = None
    progress: str = ""

    @property
    def name(self) -> str:
        return "download_file"

    @property
    def arguments(self) -> dict[str, str]:
        return {"url": self.url, "path": self.path, "progress": self.progress}


@dataclass(frozen=True)
class FinishReply:
    message: dict
    summary: str
    usage: TokenUsage | None = None

    @property
    def name(self) -> str:
        return "finish"

    @property
    def arguments(self) -> dict[str, str]:
        return {"summary": self.summary}

    @property
    def tool_call_id(self) -> str | None:
        calls = self.message.get("tool_calls") or []
        return calls[0].get("id") if calls else None


@dataclass(frozen=True)
class TextReply:
    message: dict
    answer: str
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    reasoning_tokens: int | None = None


@dataclass(frozen=True)
class SummaryReply:
    summary: str
    usage: TokenUsage | None = None
    cost_usd: float | None = None
    response_message: dict | None = None
    finish_reason: str | None = None
    response_usage: dict | None = None


@dataclass(frozen=True)
class JsonReply:
    content: str | None
    usage: TokenUsage | None = None
    finish_reason: str | None = None
    cost_usd: float | None = None
    reasoning_tokens: int | None = None


class SummaryError(ValueError):
    """摘要响应无效时仍携带已经计费的 usage。"""

    def __init__(self, reason: str, usage: TokenUsage | None, cost_usd: float | None):
        super().__init__(reason)
        self.usage = usage
        self.cost_usd = cost_usd


def validate_finish_reason(message: dict, usage: TokenUsage | None, finish_reason: str | None,
                           reasoning_tokens: int | None = None) -> None:
    # Some compatible endpoints omit the reason or use "stop" for valid tool calls.
    if finish_reason in (None, "stop") or (finish_reason == "tool_calls" and message.get("tool_calls")):
        return
    raise IncompleteModelResponse(
        message, f"Unusable model finish reason: {finish_reason!r}", usage,
        finish_reason=finish_reason, reasoning_tokens=reasoning_tokens)


def parse_reply(message: dict, usage: TokenUsage | None = None,
                registry: ToolRegistry | None = None, *, finish_reason: str | None = None,
                reasoning_tokens: int | None = None) -> ToolCall | TextReply:
    """解析普通文本或单个工具调用，保留原始 assistant 消息。

    Args:
        message: OpenAI 格式的 assistant 消息；工具参数为 JSON 字符串。
        usage: 当前响应已报告的 Token 统计，格式错误时也需保留。
        registry: 当前请求使用的工具注册表；省略时使用内置工具。
        finish_reason: 供应商返回的结束原因，先于正文与工具参数校验。
        reasoning_tokens: 供应商单独报告的推理 Token 数。

    Returns:
        非空文本 TextReply，或参数已通过 Registry 校验的 ToolCall。

    Raises:
        ModelFormatError: 回复为空、工具数不为一、参数 JSON 无效或参数校验失败。
    """
    validate_finish_reason(message, usage, finish_reason, reasoning_tokens)

    def invalid(reason: str) -> ModelFormatError:
        return ModelFormatError(message, reason, usage, finish_reason=finish_reason, reasoning_tokens=reasoning_tokens)

    calls = message.get("tool_calls") or []
    if not calls:
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return TextReply(message, content.strip(), usage, finish_reason, reasoning_tokens)
        raise invalid("Expected a nonempty answer or one tool call")
    if len(calls) != 1:
        raise invalid("Expected exactly one tool call")

    call = calls[0]
    name = call["function"]["name"]
    try:
        arguments = json.loads(call["function"]["arguments"])
    except (json.JSONDecodeError, TypeError) as error:
        raise invalid("Tool arguments must be valid JSON") from error
    if not isinstance(arguments, dict):
        raise invalid("Tool arguments must be a JSON object")

    if registry is None:
        registry = create_default_registry()
    try:
        parsed = registry.parse(name, arguments)
    except ValueError as error:
        raise invalid(str(error)) from error

    # MCP 的 progress 可能是任意类型的业务参数，不作为 CLI 进度展示。
    progress = ""
    if not name.startswith("mcp__") and isinstance(parsed.get("progress", ""), str):
        progress = parsed.get("progress", "")
    return ToolCall(name=name, tool_call_id=call["id"], arguments=parsed,
                    message=message, usage=usage, progress=progress, finish_reason=finish_reason,
                    reasoning_tokens=reasoning_tokens)


@dataclass
class LitellmModel:
    """LiteLLM 同步请求适配器，区分普通工具回复与无工具的上下文摘要。"""

    model_name: str
    api_base: str
    api_key: str = field(repr=False)

    # 可注入本次会话的工具注册表，确保声明和解析使用同一来源。
    registry: ToolRegistry = field(default_factory=create_default_registry)
    max_output_tokens: int | None = None
    reasoning: ReasoningSettings = field(default_factory=ReasoningSettings)

    def _completion(self, operation: str, **kwargs):
        effort, budget = self.reasoning.reasoning_effort, self.reasoning.thinking_budget
        if effort is not None or budget is not None:
            self.reasoning.validate_model(self.model_name)
            if litellm.drop_params is True:
                raise ValueError("Set LiteLLM drop_params=False when configuring reasoning controls")
            kwargs["drop_params"] = False
            if effort is not None:
                kwargs["reasoning_effort"] = effort
            if budget is not None:
                kwargs["extra_body"] = {"thinking_budget": budget}
            logger.info("Model request %s reasoning_effort=%s thinking_budget=%s max_tokens=%s",
                        operation, effort, budget, kwargs.get("max_tokens"))
        return capture_completion(litellm.completion,
                                  model=self.model_name, api_base=self.api_base, api_key=self.api_key, **kwargs)

    def query_json(self, messages: list[dict], schema: dict, *, max_output_tokens: int = 2048,
                   timeout_seconds: float = 60, response_mode: str = "json_schema") -> JsonReply:
        """One independent structured request, without tools or automatic retries."""
        if type(max_output_tokens) is not int or max_output_tokens <= 0:
            raise ValueError("JSON output budget must be a positive integer")
        if response_mode not in {"json_schema", "json_object"}:
            raise ValueError("Unsupported JSON response mode")
        response_format = {"type": response_mode}
        if response_mode == "json_schema":
            response_format["json_schema"] = {"name": "structured_reply", "strict": True, "schema": schema}
        response = self._completion("query_json",
            messages=messages, response_format=response_format, max_tokens=max_output_tokens,
            timeout=timeout_seconds, num_retries=0,
        )
        choice = response.choices[0]
        reason = "tool_calls" if getattr(choice.message, "tool_calls", None) else getattr(choice, "finish_reason", None)
        hidden = getattr(response, "_hidden_params", {}) or {}
        cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
        completion_details = _response_field(_response_field(response, "usage"), "completion_tokens_details")
        return JsonReply(choice.message.content, TokenUsage.from_response(response), reason, cost,
                         _response_field(completion_details, "reasoning_tokens"))

    def summarize(self, conversation: str, max_context_tokens: int, *, max_output_tokens: int | None = None) -> SummaryReply:
        """发送无工具的摘要请求，输出额度同时受模型窗口和调用方预算限制。

        Args:
            conversation: 已按摘要输入预算缩短的历史 JSON 文本。
            max_context_tokens: 模型窗口，用于确定默认摘要输出额度。
            max_output_tokens: 保留消息后可供摘要使用的输出上限。

        Returns:
            摘要正文、API Usage 和 SDK 已提供的费用。

        Raises:
            ValueError: 调用方给出的输出额度非正数。
            SummaryError: 正文为空；异常仍携带已计费的 Usage 和费用。
        """
        output_budget = summary_output_tokens(max_context_tokens)
        if max_output_tokens is not None:
            if max_output_tokens <= 0:
                raise ValueError("Summary output budget must be positive")
            output_budget = min(output_budget, max_output_tokens)
        response = self._completion("summarize",
            messages=summary_messages(conversation),
            max_tokens=output_budget,
        )
        # 仅记录服务端/SDK 已提供的费用，不猜测模型价格，也不额外联网查价。
        hidden = getattr(response, "_hidden_params", {}) or {}
        cost = hidden.get("response_cost") if isinstance(hidden, dict) else None
        choice = response.choices[0]
        message = choice.message
        content = message.content
        response_message = message.model_dump(mode="json", exclude_none=True) if hasattr(message, "model_dump") else vars(message).copy()
        raw_usage = getattr(response, "usage", None)
        response_usage = (raw_usage.model_dump(mode="json", exclude_none=True)
                          if hasattr(raw_usage, "model_dump") else
                          raw_usage.copy() if isinstance(raw_usage, dict) else
                          vars(raw_usage).copy() if raw_usage is not None else None)
        usage = TokenUsage.from_response(response)
        if not isinstance(content, str) or not content.strip():
            raise SummaryError("The model returned an empty context summary", usage, cost)
        return SummaryReply(content.strip(), usage, cost, response_message,
                            getattr(choice, "finish_reason", None), response_usage)

    def query(self, messages: list[dict]) -> ToolCall | TextReply:
        """请求一次回复；仅连接错误/服务端内部错误最多尝试三次，间隔 1、2 秒。

        格式错误交由 Agent 回填提示后重新请求，不在此处重复发送相同上下文。
        """

        # 最多尝试调用模型 3 次
        for attempt in range(3):
            try:
                response = self._completion("query",
                    messages=messages,
                    tools=self.registry.schemas(),
                    **({"max_tokens": self.max_output_tokens} if self.max_output_tokens is not None else {}),
                )

            # 连接错误或服务端内部错误时允许重试
            except (litellm.APIConnectionError, litellm.InternalServerError):
                if attempt == 2:
                    raise

                # 第一次等待 1 秒，第二次等待 2 秒
                time.sleep(2 ** attempt)
            else:
                choice = response.choices[0]
                completion_details = _response_field(_response_field(response, "usage"), "completion_tokens_details")
                return parse_reply(
                    choice.message.model_dump(mode="json", exclude_none=True),
                    TokenUsage.from_response(response),
                    registry=self.registry,
                    finish_reason=getattr(choice, "finish_reason", None),
                    reasoning_tokens=_response_field(completion_details, "reasoning_tokens"),
                )
