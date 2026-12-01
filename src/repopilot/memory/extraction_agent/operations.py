"""Conservative metadata extraction, never a shell interpreter or executor."""

import re
import shlex


MAX_PROGRESS = 200
MAX_COMMAND_SUMMARY = 120
MAX_TARGET_CHARS = 512
MAX_TARGETS = 16


def brief(value: str, limit: int) -> str:
    # Bound the scan as well as the retained string; never flatten long source.
    text = " ".join(value[:limit + 1].split())
    return text[:limit - 1] + "…" if len(value) > limit or len(text) > limit else text


def command_summary(command: str) -> str:
    # Only show the executable and size, never an argument/source-code prefix.
    match = re.match(r"\s*([A-Za-z0-9_./+-]{1,64})(?=\s|$)", command[:128])
    executable = match.group(1) if match else "shell command"
    return brief(f"{executable} ({len(command)} chars, {command.count(chr(10)) + 1} lines)", MAX_COMMAND_SUMMARY)


def _literal_path(value) -> bool:
    return (isinstance(value, str) and 0 < len(value) <= MAX_TARGET_CHARS
            and not any(char in value for char in "\x00\r\n$`*?[]{}~") and value != "-")


_HEREDOC_WORD = r"(?:'[^'\r\n]+'|\"[^\"\\$`\r\n]+\"|[A-Za-z0-9_./+-]+)"
_HEREDOC_DELIMITER = r"(?:'[A-Za-z_][A-Za-z0-9_]{0,63}'|\"[A-Za-z_][A-Za-z0-9_]{0,63}\"|[A-Za-z_][A-Za-z0-9_]{0,63})"
_HEREDOC_INPUT = rf"<<(?P<tabs>-?)[ \t]*(?P<delimiter>{_HEREDOC_DELIMITER})"
_HEREDOC_OUTPUT = rf"(?P<redirect>>>|>)[ \t]*(?P<path>{_HEREDOC_WORD})"
_HEREDOC_HEADERS = [re.compile(rf"[ \t]*(?:cat|/bin/cat|/usr/bin/cat)[ \t]*{body}[ \t]*")
                    for body in (rf"{_HEREDOC_INPUT}[ \t]*{_HEREDOC_OUTPUT}",
                                 rf"{_HEREDOC_OUTPUT}[ \t]*{_HEREDOC_INPUT}")]


def _heredoc_operation(command: str) -> tuple[str | None, list[str]]:
    """Recognize a single cat heredoc with exactly one literal output redirect.

    Inspect the header and first closing delimiter, never interpret the body.
    Unquoted substitutions and trailing shell commands remain unknown.
    """
    newline = command.find("\n", 0, 2049)
    if newline < 0:
        return None, []
    header = command[:newline]
    match = next((found for pattern in _HEREDOC_HEADERS if (found := pattern.fullmatch(header))), None)
    if match is None:
        return None, []
    path = shlex.split(match["path"])[0]
    if not _literal_path(path):
        return None, []
    raw_delimiter = match["delimiter"]
    quoted = raw_delimiter[0] in "\"'"
    delimiter = raw_delimiter[1:-1] if quoted else raw_delimiter
    position = newline + 1
    while position <= len(command):
        end = command.find("\n", position)
        end = len(command) if end < 0 else end
        line = command[position:end]
        if (line.lstrip("\t") if match["tabs"] else line) == delimiter:
            if command[end:].strip(" \t\n"):
                return None, []
            return ("append" if match["redirect"] == ">>" else "write"), [path]
        if not quoted and any(char in line for char in "$`\\"):
            return None, []
        if end == len(command):
            break
        position = end + 1
    return None, []


def operation(tool_name: str | None, arguments: dict) -> tuple[str | None, list[str]]:
    if tool_name == "download_file" and _literal_path(arguments.get("path")):
        return "download", [arguments["path"]]
    if tool_name not in {"bash", "bash_with_access"}:
        return None, []
    command = arguments.get("command")
    if isinstance(command, str) and "<<" in command[:2048]:
        return _heredoc_operation(command)
    # Compound shell, expansions, source strings, pipelines and scripts are
    # intentionally unknown. A permission path is not an operation target.
    if (not isinstance(command, str) or len(command) > 4096
            or any(char in command for char in "\n\r;$`|&<>(){}\\#")):
        return None, []
    try:
        words = shlex.split(command)
    except ValueError:
        return None, []
    if not words:
        return None, []
    name, paths = words[0], words[1:]
    kinds = {"cat": "read", "head": "read", "tail": "read", "touch": "touch",
             "rm": "delete", "cp": "copy", "mv": "move"}
    if name not in kinds:
        return None, []
    # Only a tiny, unambiguous grammar; flags with values need tool-specific
    # parsing and are left unknown rather than mistaken for filenames.
    if paths[:1] == ["--"]:
        paths = paths[1:]
    elif any(path.startswith("-") for path in paths):
        return None, []
    if not 1 <= len(paths) <= MAX_TARGETS or not all(_literal_path(path) for path in paths):
        return None, []
    if name in {"cp", "mv"} and len(paths) != 2:
        return None, []
    return kinds[name], paths
