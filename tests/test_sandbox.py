import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from repopilot.agent import Agent
from repopilot.environment import LocalEnvironment
from repopilot.model import AccessReply, FinishReply


class AccessModel:
    def __init__(self, command: str, path: Path):
        self.command = command
        self.path = path

    def query(self, messages: list[dict]) -> AccessReply | FinishReply:
        if len(messages) == 2:
            message = {"role": "assistant", "tool_calls": [{"id": "access-1", "function": {"name": "bash_with_access"}}]}
            return AccessReply(message, self.command, str(self.path), "write", "access-1", progress="Create a file outside the project")
        return FinishReply({"role": "assistant", "tool_calls": [{"id": "finish-1", "function": {"name": "finish"}}]}, "Done")


with TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
    root = Path(directory)
    project = root / "project"
    outside = root / "outside"
    project.mkdir()
    outside.mkdir()
    (project / "inside.txt").write_text("inside\n")
    (project / ".repopilot.json").write_text('"private-key"\n')
    (outside / "secret.txt").write_text("outside\n")
    env = LocalEnvironment(project)

    assert env.execute("cat inside.txt").output == "inside\n"
    assert env.execute("cat .repopilot.json").output == '"private-key"\n'
    assert env.execute("printf created > created.txt").returncode == 0
    assert (project / "created.txt").read_text() == "created"

    read = env.execute("cat ../outside/secret.txt")
    assert read.output == "outside\n"
    assert env.execute("cat ../outside/secret.txt", extra_path=outside / "secret.txt",
                       access="read").output == "outside\n"
    assert env.execute("printf changed > ../outside/secret.txt", extra_path=outside / "secret.txt",
                       access="read").returncode != 0
    (project / "outside-link").symlink_to(outside / "secret.txt")
    assert env.execute("cat outside-link").output == "outside\n"
    assert env.execute("printf changed > outside-link").returncode != 0
    assert (outside / "secret.txt").read_text() == "outside\n"
    write = env.execute("printf blocked > ../outside/blocked.txt")
    assert write.returncode != 0 and not (outside / "blocked.txt").exists()

    with TemporaryDirectory() as other_directory:
        other_file = Path(other_directory) / "elsewhere.txt"
        other_file.write_text("elsewhere\n")
        assert env.execute(f"cat {other_file}").output == "elsewhere\n"

    command = "printf approved > ../outside/approved.txt"
    approved = Agent(AccessModel(command, outside), env, approve_access=lambda path, access, cmd:
                     (path, access, cmd) == (outside.resolve(), "write", command)).run("Create an outside file")
    assert approved.status == "submitted"
    assert (outside / "approved.txt").read_text() == "approved"
    assert approved.access_decisions[0].approved
    assert env.execute("printf blocked > ../outside/blocked.txt").returncode != 0
    assert not (outside / "blocked.txt").exists()

    denied_command = "printf denied > ../outside/denied.txt"
    denied = Agent(AccessModel(denied_command, outside), env,
                   approve_access=lambda path, access, cmd: False).run("Try outside write")
    assert denied.status == "submitted"
    assert not denied.access_decisions[0].approved
    assert not (outside / "denied.txt").exists()
    denied_observation = json.loads(next(message["content"] for message in denied.messages
                                         if message["role"] == "tool"))
    assert denied_observation["returncode"] == 126

    with patch.dict(os.environ, {"REPOPILOT_API_KEY": "private-marker", "OTHER_SECRET_TOKEN": "other-marker"}):
        secret = env.execute("printenv REPOPILOT_API_KEY OTHER_SECRET_TOKEN")
    assert secret.returncode != 0 and "private-marker" not in secret.output
    assert "other-marker" not in secret.output

    with patch("repopilot.sandbox.os.access", return_value=False):
        try:
            env.execute("echo should-not-run")
        except RuntimeError as error:
            assert ("sandbox-exec" if sys.platform == "darwin" else "Bubblewrap") in str(error)
        else:
            raise AssertionError("Missing filesystem sandbox must fail closed")

print("Sandbox tests passed")
