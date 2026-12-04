import hashlib
import json
import os
import re
import selectors
import shlex
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

from repopilot.bash_capture import READ_BYTES, BashCapture
from repopilot.storage import bash_output_directory, mcp_config_path, project_storage, settings_path

MAX_BASH_COMMAND_SECONDS = 300
MAX_INLINE_BASH_BYTES = 8 * 1024**2
STOP_GRACE_SECONDS = 5


def default_writable_roots(cwd: Path) -> tuple[Path, Path]:
    """返回 Bash 固有可写根目录，供审批判断和沙箱使用同一份权限约定。

    路径必须按真实位置比较；具体配置文件写保护仍由沙箱的 deny 规则执行。
    每条命令独有的 scratch 目录只在执行时添加，不成为持久授权。
    """
    return cwd.resolve(), Path("/tmp").resolve()


@dataclass(frozen=True)
class Observation:
    """Shell 合并输出或下载状态，以及保持原始含义的退出码。"""

    # Shell 标准输出与标准错误输出的合并结果
    output: str

    # 命令的退出状态码
    # 通常 0 表示成功，非 0 表示失败或特殊状态
    returncode: int
    output_file: Path | None = None
    output_bytes: int | None = None
    output_incomplete_reason: str | None = None

    @property
    def output_complete(self) -> bool:
        return self.output_incomplete_reason is None

    def tool_content(self) -> dict:
        content = {"returncode": self.returncode, "output": self.output}
        if self.output_file is not None:
            content.update(output_file=str(self.output_file), output_format="raw",
                           output_compacted="capture")
        if self.output_bytes is not None:
            content.update(output_bytes=self.output_bytes, output_complete=self.output_complete)
        if not self.output_complete:
            content["output_incomplete_reason"] = self.output_incomplete_reason
        return content


class BashInterrupted(KeyboardInterrupt):
    def __init__(self, observation: Observation):
        super().__init__("Bash command interrupted")
        self.observation = observation


@dataclass
class LocalEnvironment:
    """在项目写权限边界内执行前台命令，并管理下载及子进程清理。"""

    # Agent 当前工作的项目目录
    cwd: Path

    # Shell 执行超时时间（单位：秒）
    timeout: float | None = MAX_BASH_COMMAND_SECONDS
    output_memory_bytes: int = field(
        default_factory=lambda: int(os.getenv("REPOPILOT_BASH_MEMORY_BYTES", 64 * 1024)))
    output_max_bytes: int = field(
        default_factory=lambda: int(os.getenv("REPOPILOT_BASH_MAX_BYTES", 256 * 1024**2)))
    output_project_bytes: int = field(
        default_factory=lambda: int(os.getenv("REPOPILOT_BASH_PROJECT_BYTES", 1024**3)))

    def __post_init__(self) -> None:

        # 将工作目录转换为规范化的绝对路径
        self.cwd = self.cwd.resolve()
        if not 0 < self.output_memory_bytes <= min(MAX_INLINE_BASH_BYTES, self.output_max_bytes):
            raise ValueError("Bash memory threshold must be positive, at most 8 MiB, and within the command limit")
        if self.output_project_bytes <= 0:
            raise ValueError("Bash project output quota must be positive")

    def download(self, url: str, destination: Path) -> Observation:
        """将 HTTPS 文件断点续传到项目内的新路径。

        Args:
            url: 不含用户名或密码的 HTTPS 地址。
            destination: 项目内尚不存在的目标路径，不得覆盖受保护配置。

        Returns:
            下载状态及退出码；失败保留部分文件，服务器不支持续传时清理缓存。
            curl 总时限为 1200 秒，外层 1210 秒看门狗负责终止卡住的进程组。
        """
        try:
            parsed = urlsplit(url)
        except ValueError:
            return Observation("Download URL is invalid.\n", 126)
        if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
            return Observation("Download requires an HTTPS URL without embedded credentials.\n", 126)
        destination = destination.expanduser().resolve()
        if not destination.is_relative_to(self.cwd) or destination == self.cwd:
            return Observation("Downloads must stay inside the current project.\n", 126)
        if (destination in {self.cwd / ".repopilot.json", self.cwd / "settings.json", settings_path().resolve(),
                            mcp_config_path().resolve()}
                or destination.exists() or destination.is_symlink()):
            return Observation("Download destination is protected or already exists.\n", 126)
        curl = next((path for path in (Path("/usr/bin/curl"), Path("/bin/curl"))
                     if path.is_file() and os.access(path, os.X_OK)), None)
        if curl is None:
            return Observation("A system curl executable is required to download files.\n", 127)

        partial_root = project_storage(self.cwd) / "downloads"
        if partial_root.is_symlink():
            return Observation("Download cache directory must not be a symbolic link.\n", 126)
        digest = hashlib.sha256(f"{url}\0{destination}".encode()).hexdigest()[:24]
        partial = partial_root / f"{digest}.part"
        try:
            destination.parent.mkdir(parents=True, exist_ok=True)
            partial_root.mkdir(mode=0o700, exist_ok=True)
            descriptor = os.open(partial, os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0), 0o600)
            try:
                if not stat.S_ISREG(os.fstat(descriptor).st_mode):
                    return Observation("Download cache is not a regular file.\n", 126)
            finally:
                os.close(descriptor)
            existing = partial.stat().st_size
        except OSError as error:
            return Observation(f"Cannot prepare download destination: {error}\n", 1)

        inherited = {"http_proxy", "https_proxy", "no_proxy", "all_proxy", "HTTP_PROXY",
                     "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "CURL_CA_BUNDLE",
                     "SSL_CERT_FILE", "SSL_CERT_DIR"}
        child_env = {name: value for name, value in os.environ.items() if name in inherited}
        arguments = [str(curl), "-q", "--fail", "--location", "--silent", "--show-error",
                     "--proto", "=https", "--proto-redir", "=https", "--continue-at", "-",
                     "--connect-timeout", "30", "--speed-limit", "1024", "--speed-time", "60",
                     "--max-time", "1200", "--output", str(partial), "--", url]
        print(f"  Downloading {destination.name}: {existing:,} bytes already received", flush=True)
        try:
            process = subprocess.Popen(arguments, cwd=self.cwd, env=child_env,
                                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                       text=True, start_new_session=True)
        except OSError as error:
            return Observation(f"Cannot start download: {error}\n", 1)
        started = time.monotonic()
        last_reported = existing
        try:
            while True:
                try:
                    returncode = process.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    received = partial.stat().st_size
                    if received != last_reported:
                        print(f"  Downloaded {received / 1048576:.2f} MiB so far...", flush=True)
                        last_reported = received
                    elif time.monotonic() - started >= 20:
                        print("  Waiting for download data...", flush=True)
                    if time.monotonic() - started > 1210:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait()
                        return Observation(f"Download timed out; {received:,} bytes kept for retry.\n", 124)
        except BaseException:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
            raise
        error = process.stderr.read().strip() if process.stderr else ""
        received = partial.stat().st_size
        if returncode != 0:
            if returncode == 33:
                partial.unlink(missing_ok=True)
                return Observation("Server cannot resume this download; retry from the beginning.\n", 33)
            return Observation(f"Download failed: {error}. {received:,} bytes kept for retry; "
                               "do not train from scratch without the user's choice.\n", returncode)
        if received == 0:
            return Observation("Download returned an empty file.\n", 1)
        try:
            os.link(partial, destination)
        except FileExistsError:
            return Observation("Download destination appeared while downloading; file was not replaced.\n", 126)
        except OSError as error:
            return Observation(f"Cannot save download: {error}\n", 1)
        partial.unlink(missing_ok=True)
        return Observation(f"Downloaded {received:,} bytes to {destination}.\n", 0)

    @staticmethod
    def _conda_installation() -> Path | None:
        """从 Conda 可执行文件或当前环境前缀定位安装根目录。"""
        executable = os.environ.get("CONDA_EXE") or shutil.which("conda")
        if executable:
            candidate = Path(executable).expanduser().resolve().parent.parent
            if (candidate / "envs").is_dir():
                return candidate
        prefix = Path(sys.prefix).resolve()
        if prefix.parent.name == "envs":
            return prefix.parent.parent
        return None

    @staticmethod
    def _is_detached_command(command: str) -> bool:
        """检查现有后台操作符和启动器规则，跳过 Here Document 的数据行。"""
        shell_lines = []
        here_document: str | None = None

        for line in command.splitlines(keepends=True):
            # Here Document 的数据可能包含 & 等字符，不能当作 Shell 运算符。
            if here_document is not None:
                if line.strip() == here_document:
                    here_document = None
                continue
            shell_lines.append(line)

            # 尝试识别 <<EOF 一类 Here Document 语法
            marker = re.search(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1", line)
            if marker:
                here_document = marker.group(2)
        try:

            # 使用 shlex 将 Shell 命令拆成 Token
            lexer = shlex.shlex("".join(shell_lines), posix=True, punctuation_chars=";&|<>\n")
            lexer.whitespace = " \t\r"
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError:
            tokens = []
        command_start = True
        detached = False
        for token in tokens:
            # 检测可能表示后台执行的 & 符号
            # 排除 &&、>&、&> 和 |& 等其他操作符
            # shlex 会把引号内的 "A & B" 保留为普通文本 Token；仅检查运算符 Token。
            if token.strip(";&|<>\n") == "" and re.search(r"(?<![<>&|])&(?![>&])", token):
                detached = True
                break

            # 遇到命令分隔符，标记下一条命令即将开始
            if token in {";", "&&", "||", "|", "\n"}:
                command_start = True

            # 禁止使用常见的后台/脱离会话工具
            elif command_start and token in {"nohup", "setsid", "screen", "tmux", "at"}:
                detached = True
                break

            # 找到普通命令的第一个有效 Token
            elif command_start and "=" not in token and token not in {"<", ">", "<<", ">>", "2>", "2>>"}:
                command_start = False

        return detached

    def _shell_environment(self) -> dict[str, str]:
        """Build the filtered environment for a non-interactive Bash command."""
        conda_installation = self._conda_installation()
        # Do not pass model keys or unrelated host secrets to agent commands.
        inherited = {"PATH", "HOME", "LANG", "TERM", "TMPDIR", "TMP", "TEMP",
                     "VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "PYTHONPATH",
                     "http_proxy", "https_proxy", "no_proxy", "all_proxy", "HTTP_PROXY",
                     "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY", "CURL_CA_BUNDLE",
                     "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
        child_env = {name: value for name, value in os.environ.items()
                     if name in inherited or name.startswith("LC_")}
        if conda_installation is not None:
            conda_bin = str(conda_installation / "bin")
            current_path = child_env.get("PATH", "")
            if conda_bin not in current_path.split(os.pathsep):
                child_env["PATH"] = os.pathsep.join(filter(None, (current_path, conda_bin)))
        return child_env

    def _sandbox_environment(self, scratch: Path) -> dict[str, str]:
        env = self._shell_environment()
        env.update(TMPDIR=str(scratch), TMP=str(scratch), TEMP=str(scratch))
        return env

    def _sandbox_rules(self, scratch: Path, extra_write: Path | None) -> list[str]:
        writes = [*default_writable_roots(self.cwd), scratch]
        if extra_write is not None:
            writes.append(extra_write)
        rules = [
            "(allow user-preference-read)", "(allow mach-lookup)",
            "(allow ipc-posix-shm)", "(allow ipc-posix-sem)",
            "(allow iokit-open)", "(allow iokit-get-properties)",
            "(allow sysctl-read)", "(allow file-ioctl)",
            "(allow file-read*)", "(allow network*)",
        ]
        rules.extend(f"(allow file-write* (subpath {json.dumps(str(path))}))" for path in writes)
        rules.extend(f"(allow file-write* (literal {json.dumps(path)}))"
                     for path in ("/dev/null", "/dev/zero", "/dev/tty"))
        return rules

    def execute(self, command: str, *, extra_path: Path | None = None,
                access: str | None = None) -> Observation:
        """在临时沙箱中执行前台 Bash 命令，并等待完成或中断。

        Args:
            command: 原始 Shell 文本，拒绝已识别的后台或脱离会话执行方式。
            extra_path: 本次命令额外获准访问的路径。
            access: 与 extra_path 成对提供；read 不扩大写权限，write 仅放行该路径。

        Returns:
            合并 stdout/stderr 及退出码；超时为 124，策略拒绝为 126。

        Raises:
            RuntimeError: 当前平台无法提供 macOS sandbox-exec。
            ValueError: extra_path 与 access 配置不成对或 access 无效。
            BaseException: 启动失败或执行被中断；已启动的进程会先尝试清理。
        """
        detached = self._is_detached_command(command)
        if detached:
            return Observation("Background or detached commands are not supported. Run the command in the foreground; "
                               "RepoPilot will wait for it to finish and Ctrl-C can stop it.\n", 126)
        sandbox = Path("/usr/bin/sandbox-exec")

        # 当前执行器要求 macOS 和 sandbox-exec
        if sys.platform != "darwin" or not sandbox.is_file() or not os.access(sandbox, os.X_OK):
            raise RuntimeError("Unrestricted-network filesystem sandbox requires macOS sandbox-exec.")
        if (extra_path is None) != (access is None) or access not in (None, "read", "write"):
            raise ValueError("extra_path requires read or write access")

        # 获取当前用户家目录
        home = Path.home().resolve()

        # 一些需要额外保护的文件
        credential_file = self.cwd / ".repopilot.json"
        settings_file = self.cwd / "settings.json"
        global_settings_file = settings_path(home)
        mcp_config = mcp_config_path(home)
        archive_directory = bash_output_directory(self.cwd)
        extra_write = extra_path.resolve() if access == "write" else None
        if extra_write in {credential_file, settings_file, global_settings_file, mcp_config}:
            return Observation("RepoPilot's configuration cannot be modified by agent commands.\n", 126)

        with tempfile.TemporaryDirectory(prefix="repopilot-sandbox-") as directory:
            scratch = Path(directory) / "scratch"
            scratch.mkdir(mode=0o700)
            child_env = self._sandbox_environment(scratch)
            profile = [
                # 沙箱配置版本
                "(version 1)",

                # 默认拒绝所有没有明确授权的操作
                "(deny default)",

                # 允许执行新进程和创建子进程
                "(allow process-exec)", "(allow process-fork)",

                # 允许部分进程信息查询和信号操作
                "(allow process-info* (target same-sandbox))",
                "(allow signal (target same-sandbox))",
            ]
            profile.extend(self._sandbox_rules(scratch, extra_write))
            profile.append(f"(deny file-write* (literal {json.dumps(str(credential_file))}))")
            profile.append(f"(deny file-write* (literal {json.dumps(str(settings_file))}))")
            profile.append(f"(deny file-write* (literal {json.dumps(str(global_settings_file))}))")
            profile.append(f"(deny file-write* (literal {json.dumps(str(mcp_config))}))")
            profile.append(f"(deny file-write* (subpath {json.dumps(str(archive_directory))}))")
            # Protect configuration and archive locations from ancestor renames.
            profile.extend(f"(deny file-write-unlink (literal {json.dumps(str(parent))}))"
                           for parent in dict.fromkeys((*mcp_config.parents, *archive_directory.parents)))
            profile_path = Path(directory) / "profile.sb"
            profile_path.write_text("\n".join(profile) + "\n")
            process = subprocess.Popen(
                [str(sandbox), "-f", str(profile_path), "/bin/bash", "-c", command],

                # 指定子进程的工作目录
                cwd=self.cwd,

                # 使用经过过滤的环境变量
                env=child_env,

                # 不允许命令从交互式标准输入读取内容
                stdin=subprocess.DEVNULL,

                # 捕获命令标准输出
                stdout=subprocess.PIPE,

                # 将标准错误合并到标准输出
                stderr=subprocess.STDOUT,

                # 独立进程组使超时和 Ctrl-C 能覆盖此命令启动的子进程。
                start_new_session=True,
            )
            return self._wait_for_command(process)

    def _wait_for_command(self, process: subprocess.Popen) -> Observation:
        """Drain a binary pipe, with bounded capture and bounded group cleanup."""
        limit = min(self.timeout, MAX_BASH_COMMAND_SECONDS) if self.timeout is not None else MAX_BASH_COMMAND_SECONDS
        capture = BashCapture(self.cwd, self.output_memory_bytes, self.output_max_bytes, self.output_project_bytes)
        reason = None
        try:
            with process.stdout, selectors.DefaultSelector() as selector:
                try:
                    selector.register(process.stdout, selectors.EVENT_READ)
                    reason = self._drain_output(process, selector, capture, limit, running=True)
                except KeyboardInterrupt:
                    reason = "interrupted"
                finally:
                    if reason or process.returncode is None or selector.get_map():
                        self._stop_process(process, selector, capture)
            output, path, retained, failure = capture.finish()
        finally:
            capture.close()

        reason = reason or failure
        if reason is None:
            return Observation(output, process.returncode, path, retained if path else None)

        code, detail = {
            "timeout": (124, f"Command timed out after {limit} seconds."),
            "detached": (126, "A background process kept the command output open and was stopped."),
            "interrupted": (130, "Command interrupted by the user; partial changes may remain."),
            "command_output_limit": (125, "Bash output exceeded the per-command archive limit."),
            "project_output_quota": (125, "Bash output exceeded the project archive quota."),
            "archive_error": (125, "Bash output could not be archived."),
        }[reason]
        separator = "\n" if output and not output.endswith("\n") and path else ""
        observation = Observation(output + separator + detail + "\n", code, path, retained, reason)
        if reason == "interrupted":
            raise BashInterrupted(observation)
        return observation

    @staticmethod
    def _drain_output(process, selector, capture, seconds, *, running=False):
        started = time.monotonic()
        deadline = started + seconds
        progress_at = started + 30
        while (now := time.monotonic()) < deadline:
            if running and now >= progress_at:
                if selector.get_map() and process.poll() is not None:
                    return "detached"
                print(f"  Command still running ({int(now - started)} seconds)...", flush=True)
                progress_at = now + 30
            if not selector.get_map():
                try:
                    process.wait(timeout=min(deadline - now, progress_at - now) if running else deadline - now)
                except subprocess.TimeoutExpired:
                    continue
                return None
            events = selector.select(min(deadline - now, 0.25))
            if not events:
                if running and process.poll() is not None:
                    return "detached"
                continue
            key, _ = events[0]
            chunk = os.read(key.fd, READ_BYTES)
            if not chunk:
                selector.unregister(key.fd)
            else:
                capture.append(chunk)
                if running and capture.failure:
                    return capture.failure
        return "timeout"

    @staticmethod
    def _signal_process(process: subprocess.Popen, signum: int) -> None:
        """Signal the entire command group, falling back to individual members on macOS."""
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass
        except PermissionError:
            # macOS can reject a group signal even when individual members
            # remain signalable. Target only this command's new process group.
            LocalEnvironment._signal_group_members(process.pid, signum)
            if process.poll() is None:
                try:
                    process.send_signal(signum)
                except (ProcessLookupError, PermissionError):
                    pass

    @staticmethod
    def _signal_group_members(group_id: int, signum: int) -> None:
        """仅向指定进程组发信号，忽略清理期间已经退出或无权限的进程。"""
        ps = next((path for path in ("/bin/ps", "/usr/bin/ps") if Path(path).is_file()), None)
        if ps is None:
            return
        try:
            listing = subprocess.run([ps, "-axo", "pid=,pgid="], capture_output=True, text=True, timeout=2)
        except (OSError, subprocess.TimeoutExpired):
            return
        if listing.returncode != 0:
            return
        for line in listing.stdout.splitlines():
            parts = line.split()
            if len(parts) != 2 or not all(part.isdecimal() for part in parts):
                continue
            pid, pgid = map(int, parts)
            if pgid == group_id and pid != os.getpid():
                try:
                    os.kill(pid, signum)
                except (ProcessLookupError, PermissionError):
                    pass

    @staticmethod
    def _stop_process(process, selector, capture):
        """Drain pending bytes while stopping the command group, escalating to SIGKILL."""
        LocalEnvironment._signal_process(process, signal.SIGTERM)
        try:
            if LocalEnvironment._drain_output(process, selector, capture, STOP_GRACE_SECONDS) is None:
                return
        finally:
            # A descendant can close stdout before exiting. Signal the group
            # even after EOF; the shell itself was already reaped in that case.
            LocalEnvironment._signal_process(process, signal.SIGKILL)
        LocalEnvironment._drain_output(process, selector, capture, STOP_GRACE_SECONDS)
