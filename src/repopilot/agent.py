import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

from repopilot.environment import LocalEnvironment, Observation
from repopilot.git import GitChanges
from repopilot.model import FinishReply, LitellmModel, ModelFormatError


SYSTEM_PROMPT = (
    "You are a coding agent. Call exactly one tool in every reply. "
    "Use bash to inspect the project, make changes, and run tests as needed. "
    "Do not run git commit or git push; the CLI handles optional commits. "
    "When the task is done, call finish with a concise summary of your findings, changes, and tests. "
    "If independent verification fails, use its output to continue fixing the task. "
    "Only say a test passed if you ran it."
)


@dataclass(frozen=True)
class Verification:
    command: str
    observation: Observation


@dataclass
class RunResult:
    status: str
    steps: int
    messages: list[dict]
    summary: str = ""
    verification: Verification | None = None
    git_changes: GitChanges | None = None
    commit_hash: str | None = None
    error: str | None = None

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(f"{path.name}.tmp")
        temporary.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n")
        temporary.replace(path)

    @classmethod
    def load_for_resume(cls, path: Path, repo: Path) -> tuple["RunResult", str, str | None]:
        saved = json.loads(path.read_text())
        if saved["status"] not in {"error", "step_limit"}:
            raise ValueError("Only failed or step-limited runs can be resumed")
        messages = saved["messages"]
        if len(messages) < 2:
            raise ValueError("Run record does not belong to this project directory")
        project_line, separator, request = messages[1].get("content", "").partition("\nTask: ")
        if (not separator or not project_line.startswith("Project directory: ")
                or Path(project_line.removeprefix("Project directory: ")).resolve() != repo.resolve()):
            raise ValueError("Run record does not belong to this project directory")
        if messages[-1]["role"] not in {"tool", "user"}:
            raise ValueError("Run record ended before the last action was recorded")
        task, separator, verify = request.partition(
            "\nVerification command (run when you call finish): "
        )
        return cls("running", saved["steps"], messages), task, verify if separator else None


@dataclass
class Agent:
    model: LitellmModel
    environment: LocalEnvironment
    step_limit: int = 8
    approve: Callable[[str], str] | None = None
    on_event: Callable[[dict], None] | None = None

    def run(self, task: str, verify: str | None = None, output: Path | None = None,
            resume: Path | None = None) -> RunResult:
        if self.step_limit < 1:
            raise ValueError("step_limit must be positive")
        if resume is not None:
            result, saved_task, saved_verify = RunResult.load_for_resume(resume, self.environment.cwd)
            if task and task != saved_task:
                raise ValueError("Task differs from the saved run")
            if verify is not None and verify != saved_verify:
                raise ValueError("Verification command differs from the saved run")
            verify = saved_verify
            messages = result.messages
        else:
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Project directory: {self.environment.cwd}\nTask: {task}"
                    + (f"\nVerification command (run when you call finish): {verify}" if verify is not None else ""),
                },
            ]
            result = RunResult("running", 0, messages)

        def checkpoint() -> None:
            if output is not None:
                result.save(output)

        checkpoint()
        try:
            for step in range(result.steps + 1, result.steps + self.step_limit + 1):
                try:
                    reply = self.model.query(messages)
                except ModelFormatError as error:
                    content = error.message.get("content") or ""
                    if content:
                        print(f"\nStep {step}: {content}")
                        messages.append({"role": "assistant", "content": content})
                    messages.append(
                        {"role": "user", "content": f"Invalid response: {error}. Call bash or finish exactly once."}
                    )
                    print("Model response had no valid tool call; asking it to retry.")
                    if self.on_event:
                        self.on_event({"type": "model_error", "step": step, "message": str(error)})
                    result.steps = step
                    checkpoint()
                    continue
                messages.append(reply.message)
                if isinstance(reply, FinishReply):
                    if verify is None:
                        result.status = "submitted"
                        result.steps = step
                        result.summary = reply.summary
                        checkpoint()
                        return result
                    print(f"Verification command: {verify}")
                    result.verification = Verification(verify, self.environment.execute(verify))
                    if self.on_event:
                        self.on_event({"type": "verification", "step": step,
                                       "command": verify, "output": result.verification.observation.output,
                                       "returncode": result.verification.observation.returncode})
                    if result.verification.observation.returncode == 0:
                        result.status = "submitted"
                        result.steps = step
                        result.summary = reply.summary
                        checkpoint()
                        return result
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": reply.message["tool_calls"][0]["id"],
                            "content": json.dumps(asdict(result.verification.observation), ensure_ascii=False),
                        }
                    )
                    messages.append(
                        {"role": "user", "content": f"Independent verification failed: {verify}. Continue within the task constraints, then call finish again."}
                    )
                    print("Verification failed; asking the model to continue.")
                    result.steps = step
                    checkpoint()
                    continue
                print(f"\nStep {step}: {reply.command}")
                if self.on_event:
                    self.on_event({"type": "command", "step": step, "command": reply.command})
                rejection = (self.approve(reply.command) if self.approve else input("Press Enter to run, or type a reason to reject: ")).strip()
                observation = (
                    Observation(f"Command rejected by user: {rejection}", -1)
                    if rejection
                    else self.environment.execute(reply.command)
                )
                if not rejection:
                    result.verification = None
                if self.on_event:
                    self.on_event({"type": "observation", "step": step, "output": observation.output,
                                   "returncode": observation.returncode})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": reply.tool_call_id,
                        "content": json.dumps(
                            {"returncode": observation.returncode, "output": observation.output}, ensure_ascii=False
                        ),
                    }
                )
                if rejection:
                    messages.append({"role": "user", "content": f"Command not executed. User feedback: {rejection}"})
                result.steps = step
                checkpoint()
            if verify is not None and result.verification is None:
                print(f"Verification command: {verify}")
                result.verification = Verification(verify, self.environment.execute(verify))
                if self.on_event:
                    self.on_event({"type": "verification", "step": result.steps,
                                   "command": verify, "output": result.verification.observation.output,
                                   "returncode": result.verification.observation.returncode})
            result.status = "step_limit"
            checkpoint()
            return result
        except BaseException as error:
            result.status = "error"
            result.error = f"{type(error).__name__}: {error}"
            checkpoint()
            raise
