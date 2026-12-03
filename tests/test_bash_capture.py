import json
import shlex
from pathlib import Path
from stat import S_IMODE

import pytest

from repopilot.agent import Agent
from repopilot.bash_capture import BashCapture
from repopilot.context import _status_tool_message, limit_tool_message
from repopilot.environment import BashInterrupted, LocalEnvironment, Observation
from repopilot.model import ModelReply, TextReply
from repopilot.session_log import read_events
from repopilot.storage import bash_output_directory


@pytest.fixture
def environment(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: home)
    repo = tmp_path / "repo"
    repo.mkdir()
    return LocalEnvironment(repo, output_memory_bytes=32, output_max_bytes=8192, output_project_bytes=16384)


def test_capture_keeps_small_text_and_spills_short_binary(environment):
    capture = BashCapture(environment.cwd, 4, 64, 128)
    capture.append(b"a\r")
    capture.append(b"\nb")
    assert capture.finish() == ("a\nb", None, 4, None)
    assert not bash_output_directory(environment.cwd).exists()

    capture = BashCapture(environment.cwd, 4, 64, 128)
    capture.append(b"\xff\r\n")
    _, path, size, reason = capture.finish()
    assert path.read_bytes() == b"\xff\r\n"
    assert size == 3 and reason is None


def test_quota_accounts_for_other_live_reservations(environment):
    first = BashCapture(environment.cwd, 4, 12, 18)
    second = BashCapture(environment.cwd, 4, 12, 18)
    try:
        first.append(b"A" * 5)
        second.append(b"B" * 10)
        _, second_path, size, reason = second.finish()
        assert size == 6 and reason == "project_output_quota"
        assert second_path.read_bytes() == b"B" * 6
        _, first_path, size, reason = first.finish()
        assert size == 5 and reason is None
        assert first_path.read_bytes() == b"A" * 5
    finally:
        first.close()
        second.close()


def test_spill_failure_keeps_a_bounded_diagnostic(environment, monkeypatch):
    def out_of_disk(*args):
        raise OSError("No space left on device")

    monkeypatch.setattr("repopilot.bash_capture.reserve_bash_output", out_of_disk)
    result = environment.execute("printf start; printf '%0100d' 0")
    assert result.returncode == 125
    assert result.output_incomplete_reason == "archive_error"
    assert result.output_file is None


def test_sandbox_archives_exact_raw_bytes_and_can_read_but_not_write(environment):
    assert environment.execute(r"printf 'x\r\ny\r'") == Observation("x\ny\n", 0)
    command = r"printf 'head\r\n'; printf '%02000d' 0; printf '\377tail\r' >&2; exit 7"
    result = environment.execute(command)
    assert result.returncode == 7 and result.output_complete
    expected = b"head\r\n" + b"0" * 2000 + b"\xfftail\r"
    assert result.output_file.read_bytes() == expected
    assert result.output_bytes == len(expected) and len(result.output) < len(expected)
    assert S_IMODE(result.output_file.stat().st_mode) == 0o600
    assert S_IMODE(result.output_file.parent.stat().st_mode) == 0o700
    path = shlex.quote(str(result.output_file))
    assert environment.execute(f"head -c 4 {path}").output == "head"
    # This mocked HOME is inside the system temp tree, which Bash can otherwise write.
    assert environment.execute(f"printf changed > {path}").returncode != 0
    assert result.output_file.read_bytes() == expected


def test_command_limit_and_timeout_keep_partial_archive(environment):
    environment.output_max_bytes = 1024
    result = environment.execute("printf '%01024d' 0")
    assert result.output_complete and result.output_bytes == 1024
    result = environment.execute("printf '%02000d' 0; sleep 20")
    assert result.returncode == 125 and result.output_incomplete_reason == "command_output_limit"
    assert result.output_file.read_bytes() == b"0" * 1024

    environment.timeout = 0.5
    result = environment.execute("printf '%0100d' 0; sleep 20")
    assert result.returncode == 124 and result.output_incomplete_reason == "timeout"
    assert result.output_file.read_bytes() == b"0" * 100
    assert not list(result.output_file.parent.glob("*.part"))


@pytest.mark.parametrize("through_agent", [False, True])
def test_interrupt_publishes_partial_output_and_stops_child(environment, monkeypatch, tmp_path, through_agent):
    original_drain = LocalEnvironment._drain_output
    processes = []

    def interrupt_after_output(process, selector, capture, seconds, *, running=False):
        if running:
            processes.append(process)
            append = capture.append

            def append_and_interrupt(chunk):
                capture.append = append
                append(chunk)
                raise KeyboardInterrupt

            monkeypatch.setattr(capture, "append", append_and_interrupt)
        return original_drain(process, selector, capture, seconds, running=running)

    monkeypatch.setattr(LocalEnvironment, "_drain_output", staticmethod(interrupt_after_output))
    command = "printf '%0100d' 0; sleep 20"
    if through_agent:
        class Model:
            def query(self, messages):
                return ModelReply(
                    {"role": "assistant", "tool_calls": [{"id": "stop", "function": {"name": "bash"}}]},
                    command, "stop", progress="Capture output",
                )

        journal = tmp_path / "interrupted.jsonl"
        result = Agent(Model(), environment).run("Capture output", output=journal)
        assert result.status == "interrupted"
        event, = [item["message"] for item in read_events(journal)
                  if item["type"] == "message" and item["message"]["role"] == "tool"]
        payload = json.loads(event["content"])
    else:
        with pytest.raises(BashInterrupted) as caught:
            environment.execute(command)
        payload = caught.value.observation.tool_content()

    assert payload["returncode"] == 130 and payload["output_incomplete_reason"] == "interrupted"
    assert not payload["output_complete"]
    assert Path(payload["output_file"]).read_bytes() == b"0" * 100
    assert processes[0].poll() is not None


def test_agent_session_and_compaction_reuse_raw_archive(environment, tmp_path):
    class Model:
        def query(self, messages):
            if len(messages) == 2:
                return ModelReply(
                    {"role": "assistant", "tool_calls": [{"id": "big", "function": {"name": "bash"}}]},
                    "printf 'head'; printf '%02000d' 0; printf 'tail'", "big", progress="Capture output",
                )
            self.message = messages[-1]
            return TextReply({"role": "assistant", "content": "Done"}, "Done", None)

    model = Model()
    journal = tmp_path / "session.jsonl"
    Agent(model, environment).run("Capture output", output=journal)
    event, = [item["message"] for item in read_events(journal)
              if item["type"] == "message" and item["message"]["role"] == "tool"]
    payload = json.loads(event["content"])
    assert payload["output_format"] == "raw" and payload["output_complete"]
    assert payload["output_bytes"] == 2008
    assert Path(payload["output_file"]).read_bytes() == b"head" + b"0" * 2000 + b"tail"
    assert "0" * 1500 not in journal.read_text()
    assert model.message == event

    def unexpected_archive(_):
        pytest.fail("Already archived Bash output must reuse its raw reference")

    preview, _ = limit_tool_message(event, "bash", 600, unexpected_archive, micro=True)
    status, _ = _status_tool_message(event, "bash", 600, unexpected_archive)
    for message in (preview, status):
        compacted = json.loads(message["content"])
        assert compacted["output_file"] == payload["output_file"]
        assert compacted["output_format"] == "raw" and compacted["output_bytes"] == 2008
