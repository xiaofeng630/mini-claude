import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from repopilot.model import FinishReply, ModelReply
from repopilot.web import RunManager, create_app


class ScriptedModel:
    def query(self, messages: list[dict]) -> ModelReply | FinishReply:
        if len(messages) in (2, 5):
            return ModelReply({"role": "assistant", "content": None}, "printf done > marker.txt", f"call-{len(messages)}")
        return FinishReply({"role": "assistant", "content": None}, "已写入 marker.txt")


with TemporaryDirectory() as directory:
    repo = Path(directory)
    client = TestClient(create_app(RunManager(lambda model, api_base, api_key: ScriptedModel())))
    response = client.post("/api/runs", json={
        "repo": str(repo), "task": "创建 marker.txt", "api_key": "private-test-key",
        "verify": "test -f marker.txt", "step_limit": 3,
    })
    assert response.status_code == 201, response.text
    run_id = response.json()["id"]

    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["pending"]:
            break
        time.sleep(0.02)
    assert state["status"] == "waiting_approval"
    assert not (repo / "marker.txt").exists()
    assert client.post(f"/api/runs/{run_id}/decision", json={"approve": False, "reason": "先不要执行"}).status_code == 200

    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["pending"]:
            break
        time.sleep(0.02)
    assert state["status"] == "waiting_approval"
    assert not (repo / "marker.txt").exists()
    assert client.post(f"/api/runs/{run_id}/decision", json={"approve": True}).status_code == 200

    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["status"] == "submitted":
            break
        time.sleep(0.02)
    assert state["status"] == "submitted", state
    assert (repo / "marker.txt").read_text() == "done"
    assert state["result"]["verification"]["returncode"] == 0
    assert [event["type"] for event in state["events"]] == [
        "command", "observation", "command", "observation", "verification",
    ]
    assert "private-test-key" not in json.dumps(state)
    assert "private-test-key" not in Path(state["output"]).read_text()

    assert client.get("/").status_code == 200
    assert client.get("/assets/app.js").status_code == 200
    assert client.post(f"/api/runs/{run_id}/cancel").status_code == 409

    second = client.post("/api/runs", json={
        "repo": str(repo), "task": "再运行一次", "api_key": "private-test-key",
    })
    assert second.status_code == 201
    second_id = second.json()["id"]
    for _ in range(100):
        state = client.get(f"/api/runs/{second_id}").json()
        if state["pending"]:
            break
        time.sleep(0.02)
    assert state["status"] == "waiting_approval"
    assert client.post("/api/runs", json={
        "repo": str(repo), "task": "不可并行", "api_key": "private-test-key",
    }).status_code == 400
    assert client.post(f"/api/runs/{second_id}/cancel").status_code == 200
    for _ in range(100):
        state = client.get(f"/api/runs/{second_id}").json()
        if state["status"] == "cancelled":
            break
        time.sleep(0.02)
    assert state["status"] == "cancelled"

print("PASS: web approval, rejection, verification, cancellation, and secret handling")

with TemporaryDirectory() as directory:
    repo = Path(directory)
    subprocess.run(["git", "init", "-b", "main"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "RepoPilot Test"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.email", "test@example.invalid"], cwd=repo, check=True)
    (repo / "README.md").write_text("Initial repository\n")
    subprocess.run(["git", "add", "README.md"], cwd=repo, check=True)
    subprocess.run(["git", "commit", "-m", "initial"], cwd=repo, check=True, capture_output=True)
    client = TestClient(create_app(RunManager(lambda model, api_base, api_key: ScriptedModel())))
    response = client.post("/api/runs", json={
        "repo": str(repo), "task": "创建 marker.txt", "api_key": "private-test-key",
        "verify": "test -f marker.txt", "commit": "fix: create marker",
    })
    assert response.status_code == 201, response.text
    run_id = response.json()["id"]
    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["pending"]:
            break
        time.sleep(0.02)
    assert state["pending"] == "printf done > marker.txt"
    assert client.post(f"/api/runs/{run_id}/decision", json={"approve": True}).status_code == 200
    for _ in range(100):
        state = client.get(f"/api/runs/{run_id}").json()
        if state["status"] == "submitted":
            break
        time.sleep(0.02)
    assert state["status"] == "submitted", state
    assert state["result"]["commit_hash"]
    assert "marker.txt" in state["result"]["patch"]
    assert state["result"]["git_status"] == ""
    assert subprocess.run(["git", "status", "--short"], cwd=repo, check=True, capture_output=True, text=True).stdout == ""

print("PASS: web verified run commits changes and leaves Git clean")
