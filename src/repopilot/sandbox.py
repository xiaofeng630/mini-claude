"""Build the platform sandbox launcher for a single Bash command."""

import errno
import fcntl
import json
import os
import stat
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path


class SandboxPolicyError(RuntimeError):
    """The requested paths cannot be represented safely by the backend."""


def sandbox_executable() -> Path:
    if sys.platform == "darwin":
        executable = Path("/usr/bin/sandbox-exec")
        if executable.is_file() and os.access(executable, os.X_OK):
            return executable
        raise RuntimeError("The filesystem sandbox requires macOS sandbox-exec.")
    if sys.platform == "linux":
        # Use the system package rather than an executable from the writable project/PATH.
        executable = Path("/usr/bin/bwrap")
        if executable.is_file() and os.access(executable, os.X_OK):
            return executable
        raise RuntimeError("The filesystem sandbox requires Bubblewrap (/usr/bin/bwrap). "
                           "On Ubuntu, install it with sudo apt install bubblewrap.")
    raise RuntimeError("The filesystem sandbox supports macOS and Linux.")


def _macos_arguments(sandbox, scratch, writable, protected, archive):
    profile = [
        "(version 1)", "(deny default)",
        "(allow process-exec)", "(allow process-fork)",
        "(allow process-info* (target same-sandbox))", "(allow signal (target same-sandbox))",
        "(allow user-preference-read)", "(allow mach-lookup)",
        "(allow ipc-posix-shm)", "(allow ipc-posix-sem)",
        "(allow iokit-open)", "(allow iokit-get-properties)",
        "(allow sysctl-read)", "(allow file-ioctl)",
        "(allow file-read*)", "(allow network*)",
    ]
    profile.extend(f"(allow file-write* (subpath {json.dumps(str(path))}))" for path in writable)
    profile.extend(f"(allow file-write* (literal {json.dumps(path)}))"
                   for path in ("/dev/null", "/dev/zero", "/dev/tty"))
    profile.extend(f"(deny file-write* (literal {json.dumps(str(path))}))" for path in protected)
    profile.append(f"(deny file-write* (subpath {json.dumps(str(archive))}))")
    # The MCP configuration and archive determine the ancestor rename restrictions.
    profile.extend(f"(deny file-write-unlink (literal {json.dumps(str(parent))}))"
                   for parent in dict.fromkeys((*protected[-1].parents, *archive.parents)))
    profile_path = scratch.parent / "profile.sb"
    profile_path.write_text("\n".join(profile) + "\n")
    return [str(sandbox), "-f", str(profile_path)]


def _remove_empty_mount_target(path: Path) -> None:
    try:
        path.rmdir()
    except FileNotFoundError:
        pass
    except OSError as error:
        # Host-side output capture can populate the archive while its mount is
        # read-only to Bash. Keep the archive and any directories it needed.
        if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
            raise


def _prepare_mount_target(path: Path, cleanup: ExitStack) -> Path:
    """Guard an absent name at its first missing component."""
    for entry in (*reversed(path.parents), path):
        try:
            info = entry.lstat()
        except FileNotFoundError:
            # bwrap needs a destination dentry. A directory occupies the name
            # without being mistaken for a configuration file by the host.
            entry.mkdir(mode=0o700)
            cleanup.callback(_remove_empty_mount_target, entry)
            return entry
        if not (stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)):
            raise SandboxPolicyError(f"Cannot protect special or symbolic path: {entry}")
        if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
            raise SandboxPolicyError(f"Cannot protect a file with hard links: {entry}")
    return path


def _linux_arguments(sandbox, cwd, home, writable, protected, archive, cleanup):
    writable = [path.resolve() for path in writable]
    reserved = (Path("/proc"), Path("/dev"), Path("/sys"))
    for path in writable:
        if any(path.is_relative_to(base) or base.is_relative_to(path) for base in reserved):
            raise SandboxPolicyError(f"Cannot grant filesystem writes to {path} with Bubblewrap.")
        if not (path.is_dir() or path.is_file()):
            raise SandboxPolicyError(f"Bubblewrap needs an existing file or directory for write access: {path}. "
                                     "For a new path, request its existing parent directory.")

    # Keep the PID view private so host processes and their writable FDs are
    # inaccessible. Retain the host network namespace for ordinary networking.
    args = [str(sandbox), "--unshare-user", "--unshare-pid", "--unshare-ipc",
            "--die-with-parent", "--cap-drop", "ALL", "--ro-bind", "/", "/",
            "--dev", "/dev", "--proc", "/proc"]

    def inside_writable(path):
        return any(path.is_relative_to(root) for root in writable)

    if any(root.is_relative_to(archive.resolve()) for root in writable):
        raise SandboxPolicyError(f"Cannot grant filesystem writes inside {archive}.")

    readonly = set()
    candidates = []
    for path in (*protected, archive):
        resolved = path.resolve()
        if path in protected:
            try:
                info = resolved.stat()
            except FileNotFoundError:
                pass
            else:
                # A writable alias could be inside the project even when the
                # configured location is entirely outside the write grants.
                if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
                    raise SandboxPolicyError(f"Cannot protect a file with hard links: {path}")
        if inside_writable(path) or inside_writable(resolved):
            if resolved != path:
                raise SandboxPolicyError(f"Cannot protect symbolic path: {path}")
            candidates.append(path)

    # Coordinate transient placeholders across commands in the same project or
    # using the same writable home configuration. Directory locks need no files.
    locks = {cwd if path in protected[:2] else home for path in candidates}
    for directory in sorted(locks):
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        cleanup.callback(os.close, descriptor)
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise SandboxPolicyError(f"Sandbox paths are in use: {directory}. Retry after the other command exits.") from error

    write_mounts = set(writable)
    for path in candidates:
        if any(path.is_relative_to(parent) for parent in readonly):
            continue
        target = _prepare_mount_target(path, cleanup)
        readonly.add(target)
        # A protected file's mount prevents replacing the file itself. Pin
        # writable ancestors too, so a rename cannot displace the whole tree.
        write_mounts.update(parent for parent in target.parents if inside_writable(parent))

    for path in sorted(write_mounts, key=lambda path: (len(path.parts), path)):
        args.extend(("--bind", str(path), str(path)))
    for path in sorted(readonly):
        args.extend(("--ro-bind", str(path), str(path)))
    args.extend(("--chdir", str(cwd), "--"))
    return args


@contextmanager
def sandbox_command(sandbox: Path, cwd: Path, home: Path, scratch: Path,
                    writable: list[Path], protected: tuple[Path, ...],
                    archive: Path, command: str):
    """Keep platform-specific setup alive until the shared command runner exits."""
    with ExitStack() as cleanup:
        if sys.platform == "darwin":
            arguments = _macos_arguments(sandbox, scratch, writable, protected, archive)
        else:
            arguments = _linux_arguments(sandbox, cwd, home, writable, protected, archive, cleanup)
        yield [*arguments, "/bin/bash", "-c", command]
