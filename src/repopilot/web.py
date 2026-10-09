from dataclasses import dataclass, field
from pathlib import Path
from threading import Condition, Lock, Thread
from typing import Any, Callable
from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from repopilot.agent import Agent, RunResult
from repopilot.environment import LocalEnvironment
from repopilot.git import GitChanges, GitSnapshot, capture_git, commit_git, git_root
from repopilot.model import LitellmModel


ASSETS = Path(__file__).parent / "web_ui"


class StartRequest(BaseModel):
    repo: Path
    task: str = ""
    resume: Path | None = None
    model: str = "openai/kimi-k2.6"
    api_base: str = "https://api.moonshot.cn/v1"
    api_key: str = Field(min_length=1)
    step_limit: int = Field(default=12, ge=1, le=100)
    verify: str | None = None
    commit: str | None = None


class Decision(BaseModel):
    approve: bool
    reason: str = ""


class RunCancelled(Exception):
    pass


@dataclass
class RunSession:
    id: str
    repo: Path
    task: str
    output: Path
    steps: int = 0
    status: str = "running"
    events: list[dict] = field(default_factory=list)
    pending: str | None = None
    decision: str | None = None
    cancelled: bool = False
    result: dict | None = None
    condition: Condition = field(default_factory=Condition, repr=False)

    def snapshot(self) -> dict:
        with self.condition:
            return {
                "id": self.id, "repo": str(self.repo), "task": self.task,
                "status": self.status, "steps": self.steps, "events": self.events.copy(),
                "pending": self.pending, "result": self.result,
                "output": str(self.output),
            }

    def emit(self, event: dict) -> None:
        with self.condition:
            if self.cancelled:
                raise RunCancelled()
            self.events.append(event)
            self.steps = max(self.steps, event["step"])

    def approve(self, command: str) -> str:
        with self.condition:
            if self.cancelled:
                raise RunCancelled()
            self.pending = command
            self.status = "waiting_approval"
            while self.decision is None and not self.cancelled:
                self.condition.wait()
            if self.cancelled:
                raise RunCancelled()
            decision = self.decision
            self.decision = None
            self.pending = None
            self.status = "running"
            return decision

    def decide(self, decision: Decision) -> None:
        with self.condition:
            if self.pending is None or self.decision is not None:
                raise ValueError("No command is waiting for approval")
            self.decision = "" if decision.approve else decision.reason.strip() or "Rejected in web UI"
            self.pending = None
            self.status = "running"
            self.condition.notify_all()

    def cancel(self) -> None:
        with self.condition:
            if self.status not in {"running", "waiting_approval"}:
                raise ValueError("Run is not active")
            self.cancelled = True
            self.status = "stopping"
            self.condition.notify_all()

    def finish(self, status: str, result: dict) -> None:
        with self.condition:
            self.status = status
            self.steps = result.get("steps", self.steps)
            self.pending = None
            self.result = result


class RunManager:
    def __init__(self, model_factory: Callable[[str, str, str], Any] = LitellmModel):
        self.model_factory = model_factory
        self.sessions: dict[str, RunSession] = {}
        self.current_id: str | None = None
        self.lock = Lock()

    def start(self, request: StartRequest) -> RunSession:
        repo = request.repo.expanduser().resolve()
        if not repo.is_dir():
            raise ValueError("Project directory does not exist")
        resume = request.resume.expanduser().resolve() if request.resume else None
        steps = 0
        if resume is not None:
            try:
                saved, task, verify = RunResult.load_for_resume(resume, repo)
            except (OSError, ValueError, KeyError, TypeError) as error:
                raise ValueError(f"Cannot resume run: {error}") from error
            if request.task and request.task != task:
                raise ValueError("Task differs from the saved run")
            if request.verify and request.verify != verify:
                raise ValueError("Verification command differs from the saved run")
            if request.commit:
                raise ValueError("Automatic commit is unavailable when resuming")
            steps = saved.steps
        else:
            if not request.task.strip():
                raise ValueError("Task cannot be empty")
            task, verify = request.task, request.verify
        output = Path.home() / ".repopilot" / "runs" / f"{uuid4().hex[:12]}.json"
        if output.is_relative_to(repo):
            raise ValueError("Run records must be saved outside the project directory")
        before = capture_git(repo)
        if request.commit and (not request.commit.strip() or before is None or before.head is None
                               or before.status or git_root(repo) != repo):
            raise ValueError("Automatic commit requires a clean Git repository with an existing commit")
        with self.lock:
            if self.current_id and self.sessions[self.current_id].status in {"running", "waiting_approval", "stopping"}:
                raise ValueError("Another run is still active")
            run_id = output.stem
            session = RunSession(run_id, repo, task, output, steps=steps)
            self.sessions[run_id] = session
            self.current_id = run_id
        Thread(target=self._run, args=(session, request, before, resume, verify), daemon=True).start()
        return session

    def _run(self, session: RunSession, request: StartRequest, before: GitSnapshot | None,
             resume: Path | None, verify: str | None) -> None:
        try:
            agent = Agent(self.model_factory(request.model, request.api_base, request.api_key),
                          LocalEnvironment(session.repo), request.step_limit,
                          approve=session.approve, on_event=session.emit)
            result = agent.run(session.task, verify, session.output, resume)
            if session.cancelled:
                raise RunCancelled()
            after = capture_git(session.repo)
            if after is not None:
                result.git_changes = GitChanges(before, after)
            success = result.status == "submitted" and (
                result.verification is None or result.verification.observation.returncode == 0
            )
            if request.commit and success:
                result.commit_hash = commit_git(session.repo, before, request.commit)
            result.save(session.output)
            final_status = capture_git(session.repo) if result.commit_hash else after
            session.finish(result.status, {
                "steps": result.steps, "summary": result.summary,
                "verification": {
                    "command": result.verification.command,
                    "returncode": result.verification.observation.returncode,
                    "output": result.verification.observation.output,
                } if result.verification else None,
                "git_status": final_status.status if final_status else None,
                "patch": after.patch if after else None,
                "commit_hash": result.commit_hash,
            })
        except RunCancelled:
            session.finish("cancelled", {"summary": "Run cancelled by user"})
        except Exception as error:
            session.finish("error", {"summary": f"{type(error).__name__}: {error}"})

    def get(self, run_id: str) -> RunSession:
        if run_id not in self.sessions:
            raise KeyError(run_id)
        return self.sessions[run_id]


def create_app(manager: RunManager | None = None) -> FastAPI:
    manager = manager or RunManager()
    app = FastAPI(title="RepoPilot Web")
    app.mount("/assets", StaticFiles(directory=ASSETS), name="assets")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(ASSETS / "index.html")

    @app.get("/api/runs/current")
    def current() -> dict | None:
        return manager.get(manager.current_id).snapshot() if manager.current_id else None

    @app.post("/api/runs", status_code=201)
    def start(request: StartRequest) -> dict:
        try:
            return manager.start(request).snapshot()
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.get("/api/runs/{run_id}")
    def get(run_id: str) -> dict:
        try:
            return manager.get(run_id).snapshot()
        except KeyError as error:
            raise HTTPException(404, "Run not found") from error

    @app.post("/api/runs/{run_id}/decision")
    def decide(run_id: str, decision: Decision) -> dict:
        try:
            session = manager.get(run_id)
            session.decide(decision)
            return session.snapshot()
        except KeyError as error:
            raise HTTPException(404, "Run not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    @app.post("/api/runs/{run_id}/cancel")
    def cancel(run_id: str) -> dict:
        try:
            session = manager.get(run_id)
            session.cancel()
            return session.snapshot()
        except KeyError as error:
            raise HTTPException(404, "Run not found") from error
        except ValueError as error:
            raise HTTPException(409, str(error)) from error

    return app


app = create_app()


def main() -> None:
    print("RepoPilot Web: http://127.0.0.1:8765")
    uvicorn.run(app, host="127.0.0.1", port=8765, access_log=False)
