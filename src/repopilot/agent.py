import json
from dataclasses import asdict, dataclass
from pathlib import Path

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

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2) + "\n")


@dataclass
class Agent:
    model: LitellmModel
    environment: LocalEnvironment
    step_limit: int = 8

    def run(self, task: str, verify: str | None = None) -> RunResult:
        if self.step_limit < 1:
            raise ValueError("step_limit must be positive")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Project directory: {self.environment.cwd}\nTask: {task}"
                + (f"\nVerification command (run when you call finish): {verify}" if verify is not None else ""),
            },
        ]
        verification = None
        for step in range(1, self.step_limit + 1):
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
                continue
            messages.append(reply.message)
            if isinstance(reply, FinishReply):
                if verify is None:
                    return RunResult("submitted", step, messages, reply.summary)
                print(f"Verification command: {verify}")
                verification = Verification(verify, self.environment.execute(verify))
                if verification.observation.returncode == 0:
                    return RunResult("submitted", step, messages, reply.summary, verification)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": reply.message["tool_calls"][0]["id"],
                        "content": json.dumps(asdict(verification.observation), ensure_ascii=False),
                    }
                )
                messages.append(
                    {"role": "user", "content": f"Independent verification failed: {verify}. Continue within the task constraints, then call finish again."}
                )
                print("Verification failed; asking the model to continue.")
                continue
            print(f"\nStep {step}: {reply.command}")
            rejection = input("Press Enter to run, or type a reason to reject: ").strip()
            observation = (
                Observation(f"Command rejected by user: {rejection}", -1)
                if rejection
                else self.environment.execute(reply.command)
            )
            if not rejection:
                verification = None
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
        if verify is not None and verification is None:
            print(f"Verification command: {verify}")
            verification = Verification(verify, self.environment.execute(verify))
        return RunResult("step_limit", self.step_limit, messages, verification=verification)
