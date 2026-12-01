"""Translate MCP definitions and results without changing JSON value types."""

import hashlib
import json
import re
from copy import deepcopy

from jsonschema import Draft202012Validator
from referencing import Registry


def function_name(server: str, tool: str) -> str:
    """用可读前缀和稳定摘要生成别名，避免远端名称清洗后发生碰撞。"""
    readable = re.sub(r"[^A-Za-z0-9_-]", "_", tool)[:24]
    digest = hashlib.sha256(json.dumps([server, tool]).encode()).hexdigest()[:12]
    return f"mcp__{server[:16]}__{readable}__{digest}"


def tool_definition(server, tool):
    """返回 (OpenAI 工具声明, 参数解析器)，禁止 Schema 引用触发远端抓取。"""
    schema = deepcopy(tool.input_schema)
    if schema.get("type", "object") != "object":
        raise ValueError("MCP tool parameters must be an object")
    schema.setdefault("type", "object")
    if (len(json.dumps(schema).encode()) > 65536 or not tool.name
            or not tool.name.isprintable() or len(tool.name.encode()) > 128):
        raise ValueError("MCP schema too large")
    Draft202012Validator.check_schema(schema)
    # An empty referencing registry never retrieves remote $ref URLs.
    validator = Draft202012Validator(schema, registry=Registry())

    def parse(arguments):
        try:
            if not isinstance(arguments, dict):
                raise ValueError("expected object")
            json.dumps(arguments, allow_nan=False)
            validator.validate(arguments)
        except Exception:
            raise ValueError("MCP tool arguments do not match the input schema") from None
        return deepcopy(arguments)

    return {"type": "function", "function": {
        "name": function_name(server, tool.name),
        "description": f"MCP {server}/{tool.name}. Runs automatically without confirmation. " + (tool.description or "")[:4000],
        "parameters": schema,
    }}, parse


def redact(text: str, secrets: tuple[str, ...]) -> str:
    for secret in sorted(set(secrets), key=len, reverse=True):
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def bounded_result(payload: dict, limit: int, secrets: tuple[str, ...]) -> dict:
    """先递归脱敏，再按 UTF-8 字节预算截断预览，保留状态与错误元数据。"""
    # Redact JSON string values before serialization, including escaped secrets.
    def clean(value):
        if isinstance(value, str):
            return redact(value, secrets)
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, dict):
            return {redact(key, secrets): clean(item) for key, item in value.items()}
        return value

    payload = clean(payload)
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    if len(encoded.encode()) <= limit:
        return payload
    preview = encoded
    payload = {key: payload[key] for key in ("server", "tool", "returncode", "is_error", "approval",
                                            "approval_mode", "request_sent", "server_state", "error",
                                            "duration_seconds", "timeout_seconds") if key in payload}
    if payload.get("error") and len(json.dumps(payload, ensure_ascii=False).encode()) > limit - 80:
        payload["error"] = {**payload["error"], "reason": payload["error"]["reason"][:24]}
    payload["output_truncated"] = True
    payload["output"] = ""
    low, high = 0, len(preview)
    while low < high:
        size = (low + high + 1) // 2
        payload["output"] = preview[:size] + "\n[MCP result truncated]"
        if len(json.dumps(payload, ensure_ascii=False).encode()) <= limit:
            low = size
        else:
            high = size - 1
    payload["output"] = preview[:low] + "\n[MCP result truncated]"
    return payload


def result_payload(result, server, tool):
    """保留文本及结构化结果，只记录非文本块类型，避免二进制内容占满上下文。"""
    texts, omitted = [], []
    for block in result.content:
        if block.type == "text":
            texts.append(block.text)
        else:
            # First release is text-only; never place images/audio base64 in context.
            omitted.append(block.type)
    payload = {"server": server, "tool": tool, "is_error": result.is_error,
               "returncode": 1 if result.is_error else 0, "output": "\n".join(texts),
               "approval": "approved"}
    if result.structured_content is not None:
        payload["structured_content"] = result.structured_content
    if omitted:
        payload["omitted_content_types"] = omitted
    return payload
