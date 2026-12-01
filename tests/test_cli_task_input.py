"""Long task input and terminal lifecycle; no model calls or commands."""

import io
import json
import os
import select
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot import cli


def test_redirected_input_keeps_long_tasks_and_separate_lines(monkeypatch):
    task = '训练模型，使用独立 venv，优先清华源。' * 500
    monkeypatch.setattr(sys, 'stdin', io.StringIO(task + '\n下一个任务\n/exit\n'))
    assert cli.prompt_task() == task
    assert cli.prompt_task() == '下一个任务'
    assert cli.prompt_task() is None


@pytest.mark.parametrize('failure', [EOFError, KeyboardInterrupt, cli.typer.Abort])
def test_prompt_interrupts_end_the_session(monkeypatch, failure):
    monkeypatch.setattr(cli, 'sys', SimpleNamespace(
        stdin=SimpleNamespace(isatty=lambda: True), stdout=SimpleNamespace(isatty=lambda: True)))

    def interrupt(message):
        raise failure

    monkeypatch.setattr(cli, 'PromptSession', lambda: SimpleNamespace(prompt=interrupt))
    assert cli.prompt_task() is None


@pytest.mark.parametrize('command', ['/exit', '/quit', 'exit', 'quit'])
def test_interactive_empty_task_retries_and_exit_commands_work(monkeypatch, command):
    monkeypatch.setattr(cli, 'sys', SimpleNamespace(
        stdin=SimpleNamespace(isatty=lambda: True), stdout=SimpleNamespace(isatty=lambda: True)))
    replies = iter(['   ', command.upper()])
    monkeypatch.setattr(cli, 'PromptSession', lambda: SimpleNamespace(prompt=lambda message: next(replies)))
    assert cli.prompt_task() is None


def _read_until(master, token):
    output = bytearray()
    deadline = time.monotonic() + 15
    while token not in output:
        remaining = deadline - time.monotonic()
        assert remaining > 0, f'Terminal timed out waiting for {token!r}: {bytes(output[-500:])!r}'
        ready, _, _ = select.select([master], [], [], remaining)
        if ready:
            try:
                chunk = os.read(master, 65536)
            except OSError as error:
                pytest.fail(f'Terminal closed before {token!r}: {error}; {bytes(output[-500:])!r}')
            assert chunk, f'Terminal EOF before {token!r}'
            output.extend(chunk)
    return bytes(output)


@pytest.mark.skipif(os.name != 'posix', reason='PTY regression requires a POSIX terminal')
@pytest.mark.parametrize('task, ending', [
    ('x' * 12000, b'\r'),
    ('使用独立 venv，清华源优先，代理端口7890。' * 500, b'\r'),
    ('训练平台\n\n只实现 YOLO 板块\n创建独立 venv\n代理端口7890', b'\r'),
    ('', b'\x03'),  # Ctrl-C
    ('', b'\x04'),  # Ctrl-D
], ids=['ascii', 'chinese', 'multiline', 'interrupt', 'eof'])
def test_real_terminal_preserves_long_paste_and_restores_mode(task, ending):
    import pty
    import termios

    master, slave = pty.openpty()
    original = termios.tcgetattr(slave)
    script = (
        'import json\n'
        'from repopilot.cli import prompt_task\n'
        'for _ in range(2):\n'
        '    task = prompt_task()\n'
        '    print("RESULT:" + json.dumps(task, ensure_ascii=True), flush=True)\n'
        '    if task is None: break\n'
    )
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, 'PYTHONPATH': str(root / 'src'),
           'LITELLM_LOCAL_MODEL_COST_MAP': 'true', 'TERM': 'xterm-256color',
           'PROMPT_TOOLKIT_NO_CPR': '1'}
    process = None
    try:
        process = subprocess.Popen([sys.executable, '-u', '-B', '-c', script],
                                   stdin=slave, stdout=slave, stderr=slave, cwd=root, env=env)
        _read_until(master, b'\x1b[?2004h')  # Wait until the editor accepts bracketed paste.
        assert not termios.tcgetattr(slave)[3] & termios.ICANON
        if task:
            payload = b'\x1b[200~' + task.encode('utf-8') + b'\x1b[201~'
            while payload:
                sent = os.write(master, payload[:512])
                payload = payload[sent:]
        os.write(master, ending)
        expected = task if task else None
        token = b'RESULT:' + json.dumps(expected, ensure_ascii=True).encode() + b'\r\n'
        output = _read_until(master, token)
        if task:
            # A multiline paste must not become several independently submitted tasks.
            if b'\x1b[?2004h' not in output.split(token, 1)[1]:
                _read_until(master, b'\x1b[?2004h')
            os.write(master, b'/exit\r')
            _read_until(master, b'RESULT:null\r\n')
        assert process.wait(timeout=5) == 0
        restored = termios.tcgetattr(slave)
        # macOS may set PENDIN when returning to canonical mode to retype pending
        # input. It is transient kernel state, not an editor setting to restore.
        pending = getattr(termios, 'PENDIN', 0)
        restored[3] &= ~pending
        original[3] &= ~pending
        assert restored == original
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait(timeout=5)
        os.close(master)
        os.close(slave)
