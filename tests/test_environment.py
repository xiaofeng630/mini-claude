import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from repopilot.environment import LocalEnvironment, Observation


with TemporaryDirectory() as directory:
    env = LocalEnvironment(Path(directory))
    assert env.timeout == 300

    print("\n========== 工作目录和正常输出 ==========")
    result = env.execute("pwd")
    print(result)
    assert result.returncode == 0
    assert Path(result.output.strip()).resolve() == env.cwd.resolve()
    assert env.execute("echo ready") == Observation("ready\n", 0)
    assert env.execute("sleep 0.3; echo finished") == Observation("finished\n", 0)

    print("\n========== 后台任务被拒绝 ==========")
    for command in ("sleep 10 &", "nohup sleep 10", "screen -dmS test sleep 10",
                    "tmux new-session -d sleep 10", "setsid sleep 10", "echo sleep 10 | at now"):
        rejected = env.execute(command)
        assert rejected.returncode == 126 and "foreground" in rejected.output
    assert env.execute("echo left && echo right").returncode == 0
    assert env.execute("printf '%s' 'A & B'").output == "A & B"
    assert env.execute("command -v screen >/dev/null || command -v bash >/dev/null").returncode == 0
    assert env.execute("cat > sample.txt <<'EOF'\nA & B\nEOF\n").returncode == 0
    assert (env.cwd / "sample.txt").read_text() == "A & B\n"

    print("\n========== 错误输出和退出码 ==========")
    result = env.execute("echo broken >&2; exit 7")
    print(result)
    assert result == Observation("broken\n", 7)

    print("\n========== 超时后保留部分输出 ==========")
    env.timeout = 0.2
    result = env.execute(f"{sys.executable} -c 'import time; print(\"started\", flush=True); time.sleep(2)'")
    print(result)
    assert result.returncode == 124
    assert result.output.startswith("started\n")
    assert "Command timed out after 0.2 seconds." in result.output

print("\n环境测试通过！")
