from repopilot.model import FinishReply, ModelFormatError, ModelReply, parse_reply


print("\n========== 正常的 bash 工具调用 ==========")
message = {
    "role": "assistant",
    "content": "查看当前目录",
    "tool_calls": [
        {
            "id": "call-1",
            "function": {"name": "bash", "arguments": '{"command": "ls -la"}'},
        }
    ],
}
reply = parse_reply(message)
print(reply)
assert reply == ModelReply(message, "ls -la", "call-1")

print("\n========== 带总结的 finish 工具调用 ==========")
message = {
    "role": "assistant",
    "tool_calls": [{"id": "call-2", "function": {"name": "finish", "arguments": '{"summary": "库存不足时不扣减"}'}}],
}
reply = parse_reply(message)
print(reply)
assert reply == FinishReply(message, "库存不足时不扣减")

print("\n========== 错误的工具调用 ==========")
invalid_cases = [
    ({"role": "assistant", "content": "我想查看目录"}, "exactly one"),
    ({"tool_calls": [{"id": "call-3", "function": {"name": "unknown", "arguments": '{}'}}]}, "Unknown tool"),
    ({"tool_calls": [{"id": "call-4", "function": {"name": "bash", "arguments": '{"command": ""}'}}]}, "needs a command"),
    ({"tool_calls": [{"id": "call-5", "function": {"name": "finish", "arguments": '{"summary": ""}'}}]}, "needs a summary"),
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
