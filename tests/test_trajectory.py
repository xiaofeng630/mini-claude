import json
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.session_log import read_session
from repopilot.agent import RunResult


with TemporaryDirectory() as directory:
    path = Path(directory) / "runs" / "example.json"
    run = RunResult(
        status="submitted",
        steps=2,
        messages=[
            {"role": "user", "content": "说明 reserve 如何处理订单"},
            {"role": "tool", "content": "库存足够"},
        ],
        summary="先校验，再扣减库存。",
    )
    run.save(path)
    saved = read_session(path)
    assert saved["status"] == "submitted"
    assert saved["steps"] == 2
    assert saved["messages"] == run.messages
    assert saved["summary"] == run.summary
    assert not path.with_name(f"{path.name}.tmp").exists()
    print(path.read_text())
