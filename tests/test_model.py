from repopilot.model import ModelFormatError, TextReply, parse_reply
from repopilot.model_types import ToolCall


print("\n========== 正常的 bash 工具调用 ==========")
message = {
    "role": "assistant",
    "content": "查看当前目录",
    "tool_calls": [
        {
            "id": "call-1",
            "function": {"name": "bash", "arguments": '{"command": "ls -la", "progress": "检查项目文件"}'},
        }
    ],
}
reply = parse_reply(message)
print(reply)
assert reply == ToolCall("bash", "call-1", {"command": "ls -la", "progress": "检查项目文件"},
                         message, progress="检查项目文件")

message = {
    "role": "assistant",
    "tool_calls": [{"id": "access-1", "function": {"name": "bash_with_access", "arguments":
                    '{"command": "mkdir ../test", "path": "..", "access": "write", "progress": "Create the requested sibling directory"}'}}],
}
assert parse_reply(message) == ToolCall("bash_with_access", "access-1", {
    "command": "mkdir ../test", "path": "..", "access": "write",
    "progress": "Create the requested sibling directory",
}, message, progress="Create the requested sibling directory")

message = {
    "role": "assistant",
    "tool_calls": [{"id": "download-1", "function": {"name": "download_file", "arguments":
                    '{"url": "https://example.com/model.pt", "path": "model.pt", "progress": "Get pretrained weights"}'}}],
}
assert parse_reply(message) == ToolCall("download_file", "download-1", {
    "url": "https://example.com/model.pt", "path": "model.pt", "progress": "Get pretrained weights",
}, message, progress="Get pretrained weights")

print("\n========== 带总结的 finish 工具调用 ==========")
message = {
    "role": "assistant",
    "tool_calls": [{"id": "call-2", "function": {"name": "finish", "arguments": '{"summary": "库存不足时不扣减"}'}}],
}
reply = parse_reply(message)
print(reply)
assert reply == ToolCall("finish", "call-2", {"summary": "库存不足时不扣减"}, message)

message = {"role": "assistant", "content": "这是普通问题的回答。"}
assert parse_reply(message) == TextReply(message, "这是普通问题的回答。")

print("\n========== 错误的工具调用 ==========")
invalid_cases = [
    ({"role": "assistant", "content": "  "}, "nonempty answer"),
    ({"role": "assistant", "tool_calls": [{"function": {"name": "bash"}}, {"function": {"name": "finish"}}]},
     "exactly one tool call"),
    ({"tool_calls": [{"id": "call-3", "function": {"name": "unknown", "arguments": '{}'}}]}, "Unknown tool"),
    ({"tool_calls": [{"id": "call-4", "function": {"name": "bash", "arguments": '{"command": ""}'}}]}, "needs a command"),
    ({"tool_calls": [{"id": "call-4b", "function": {"name": "bash", "arguments": '{"command": "ls"}'}}]}, "needs a progress update"),
    ({"tool_calls": [{"id": "call-5", "function": {"name": "finish", "arguments": '{"summary": ""}'}}]}, "needs a summary"),
    ({"tool_calls": [{"id": "call-6", "function": {"name": "bash_with_access", "arguments":
                      '{"command": "ls", "path": "..", "access": "all", "progress": "Check"}'}}]}, "needs a path"),
    ({"tool_calls": [{"id": "call-7", "function": {"name": "download_file", "arguments":
                      '{"url": "", "path": "model.pt", "progress": "Download"}'}}]}, "needs a URL"),
]
for invalid_message, expected_error in invalid_cases:
    try:
        parse_reply(invalid_message)
    except ModelFormatError as error:
        print(error)
        assert error.message == invalid_message
        assert expected_error in str(error)
    else:
        raise AssertionError(f"Expected ModelFormatError for {invalid_message}")

print("\n模型回复解析测试通过！")
