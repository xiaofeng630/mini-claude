import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from repopilot.model import FinishReply, ModelReply
from repopilot.web import RunManager, create_app


class InterruptedModel:
    def query(self, messages: list[dict]) -> ModelReply:
        if len(messages) == 2:
            return ModelReply({"role": "assistant", "content": None}, "printf x >> marker.txt", "write")
        raise RuntimeError("simulated model outage")


class ResumedModel:
    def query(self, messages: list[dict]) -> FinishReply:
        assert len(messages) == 4
        assert json.loads(messages[-1]["content"]) == {"returncode": 0, "output": ""}
        return FinishReply({"role": "assistant", "tool_calls": [{"id": "finish"}]}, "marker.txt contains x")


class ModelFactory:
    def __init__(self):
        self.calls = 0

    def __call__(self, model: str, api_base: str, api_key: str):
        self.calls += 1
        return InterruptedModel() if self.calls == 1 else ResumedModel()


with TemporaryDirectory() as directory:
    repo = Path(directory)
    client = TestClient(create_app(RunManager(ModelFactory())))
    started = client.post("/api/runs", json={
        "repo": str(repo), "task": "Write marker.txt", "api_key": "private-test-key",
        "verify": 'test "$(cat marker.txt)" = x',
    })
    assert started.status_code == 201, started.text
    run_id = started.json()["id"]
    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["pending"]:
            break
        time.sleep(0.02)
    assert state["status"] == "waiting_approval", state
    assert client.post(f"/api/runs/{run_id}/decision", json={"approve": True}).status_code == 200
    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["status"] == "error":
            break
        time.sleep(0.02)
    assert state["status"] == "error" and state["steps"] == 1, state
    original = Path(state["output"])
    assert json.loads(original.read_text())["status"] == "error"
    assert (repo / "marker.txt").read_text() == "x"

    assert client.post("/api/runs", json={
        "repo": str(repo), "resume": str(original), "api_key": "private-test-key", "commit": "fix: marker",
    }).status_code == 400
    resumed = client.post("/api/runs", json={
        "repo": str(repo), "resume": str(original), "api_key": "private-test-key", "step_limit": 2,
    })
    assert resumed.status_code == 201, resumed.text
    state = resumed.json()
    assert state["steps"] == 1 and state["task"] == "Write marker.txt"
    assert state["output"] != str(original)
    for _ in range(100):
        state = client.get(f"/api/runs/{state['id']}").json()
        if state["status"] == "submitted":
            break
        time.sleep(0.02)
    assert state["status"] == "submitted" and state["steps"] == 2, state
    assert state["result"]["verification"]["returncode"] == 0
    assert (repo / "marker.txt").read_text() == "x"
    assert json.loads(original.read_text())["status"] == "error"
    assert json.loads(Path(state["output"]).read_text())["status"] == "submitted"
    assert client.post("/api/runs", json={
        "repo": str(repo), "resume": state["output"], "api_key": "private-test-key",
    }).status_code == 400
    assert 'id="resume"' in client.get("/").text
    assert "resume-current" in client.get("/assets/app.js").text

print("PASS: web resumes failed runs without repeating commands and preserves the original log")
