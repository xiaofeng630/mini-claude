"""Opt-in local failure snapshots at the actual LiteLLM call boundary."""

import json
import logging
import math
import os
import re
import stat
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from urllib.parse import quote, quote_plus
from uuid import uuid4

from repopilot.storage import settings_path


MAX_SNAPSHOTS = 20
_ACTIVE = ContextVar("repopilot_failed_model_request", default=None)
_FILENAME = re.compile(r"model-error-\d{8}T\d{12}Z-[a-f0-9]{32}\.json")
logger = logging.getLogger(__name__)


def _plain(value):
    """Detach JSON data; never repr opaque SDK objects or credential containers."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"non_json_number": str(value)}
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump())
    if is_dataclass(value) and not isinstance(value, type):
        return _plain(asdict(value))
    return {"unserialized_type": type(value).__name__}


def _credential_field(name):
    key = re.sub(r"[^a-z0-9]", "", name.lower())
    return (key in {"apikey", "authorization", "authentication", "proxyauthorization", "cookie", "cookies", "setcookie",
                    "password", "passwd", "secret", "token", "credential"}
            or key.endswith(("apikey", "token", "secret", "password", "credential", "credentials", "auth")))


def _redacted(value, secrets):
    # Learn short/custom header credentials too, including JSON embedded in content.
    values = {item for item in secrets if isinstance(item, str) and item}

    def remember(key, part):
        if isinstance(part, dict):
            for value in part.values():
                remember(key, value)
            return
        if isinstance(part, list):
            for value in part:
                remember(key, value)
            return
        if not isinstance(part, str) or not part:
            return
        values.add(part)
        if re.match(r"(?i)^(Bearer|Basic)\s+", part) and len(part.split(None, 1)) == 2:
            values.add(part.split(None, 1)[1])
        if "cookie" in key.lower():
            values.update(v.strip() for p in part.split(";")
                          for _, sep, v in [p.partition("=")] if sep and v.strip())

    def collect(item):
        if isinstance(item, dict):
            for key, part in item.items():
                if _credential_field(key):
                    remember(key, part)
                else:
                    collect(part)
        elif isinstance(item, list):
            for part in item:
                collect(part)
        elif isinstance(item, str):
            if item.lstrip().startswith(("{", "[")):
                try:
                    decoded = json.loads(item)
                except (ValueError, RecursionError):
                    pass
                else:
                    collect(decoded)
            for match in re.finditer(r"(?im)\b(authorization|proxy[-_]authorization|cookie|set-cookie)\s*[:=]\s*([^\r\n]+)", item):
                remember(match[1], match[2].strip())
            for match in re.finditer(r"(?i)\b(api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)"
                                     r"[\s\"'\\]*[:=][\s\"'\\]*([^\s\"',;\\}]+)", item):
                remember(match[1], match[2])

    collect(value)
    variants = set()
    for item in values:
        variants.update((item, json.dumps(item, ensure_ascii=False)[1:-1],
                         json.dumps(item, ensure_ascii=True)[1:-1], repr(item)[1:-1],
                         quote(item, safe=""), quote_plus(item)))
    variants.update(re.sub(r"%[0-9A-F]{2}", lambda match: match[0].lower(), item)
                    for item in list(variants))
    variants = sorted(variants, key=len, reverse=True)

    def clean(item):
        if isinstance(item, dict):
            return {clean(key): "[REDACTED]" if _credential_field(key) else clean(part)
                    for key, part in item.items()}
        if isinstance(item, list):
            return [clean(part) for part in item]
        if isinstance(item, str):
            for secret in variants:
                item = item.replace(secret, "[REDACTED]")
            item = re.sub(r"(?i)\b(?:Bearer|Basic)\s+[A-Za-z0-9._~+/%=-]+", "[REDACTED]", item)
            item = re.sub(r"(?i)\b(?:authorization|proxy[-_]authorization|cookie|set-cookie)\s*[:=]\s*[^\r\n]+",
                          "[REDACTED]", item)
            item = re.sub(r"(?i)\b(?:api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|password|passwd)"
                          r"[\s\"'\\]*[:=][\s\"'\\]*[^\s\"',;\\}]+", "[REDACTED]", item)
            item = re.sub(r"\b(?:sk-[A-Za-z0-9_-]+|gh[pousr]_[A-Za-z0-9]+|github_pat_[A-Za-z0-9_]+|AKIA[A-Z0-9]{16})\b",
                          "[REDACTED]", item)
            item = re.sub(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----[\s\S]*?(?:-----END (?:[A-Z]+ )*PRIVATE KEY-----|$)",
                          "[REDACTED]", item)
            item = re.sub(r"(?i)(https?://)[^\s/:@]+:[^\s/@]+@", r"\1[REDACTED]@", item)
        return item

    return clean(value)


@contextmanager
def _directory(home):
    """Walk with directory descriptors: no symlink redirects, even during mkdir."""
    descriptor = os.open(home, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in (".repopilot", "debug", "model-errors"):
            try:
                os.mkdir(name, 0o700, dir_fd=descriptor)
            except FileExistsError:
                pass
            child = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=descriptor)
            os.close(descriptor)
            descriptor = child
        os.fchmod(descriptor, 0o700)
        yield descriptor
    finally:
        os.close(descriptor)


def _save(home, data):
    import fcntl

    now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    filename = f"model-error-{now}-{uuid4().hex}.json"
    temporary = f".{filename}.tmp"
    with _directory(home) as directory:
        lock = os.open(".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            if not stat.S_ISREG(os.fstat(lock).st_mode) or os.fstat(lock).st_nlink != 1:
                raise ValueError("Unsafe debug lock")
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                                     0o600, dir_fd=directory)
                with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
                    os.fchmod(stream.fileno(), 0o600)
                    json.dump(data, stream, ensure_ascii=True, allow_nan=False, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, filename, src_dir_fd=directory, dst_dir_fd=directory)
            finally:
                try:
                    os.unlink(temporary, dir_fd=directory)
                except FileNotFoundError:
                    pass
            snapshots = sorted(name for name in os.listdir(directory) if _FILENAME.fullmatch(name)
                               and stat.S_ISREG(os.stat(name, dir_fd=directory, follow_symlinks=False).st_mode))
            for name in snapshots[:-MAX_SNAPSHOTS]:
                os.unlink(name, dir_fd=directory)
        finally:
            os.close(lock)
    return str(home / ".repopilot" / "debug" / "model-errors" / filename)


class FailedModelRequests:
    """One invocation's file references; no prompts enter controller diagnostics."""

    def __init__(self, stage, model, *, scope=None, secrets=(), home=None):
        self.stage, self.scope = stage, scope or {}
        self.paths = []
        self.enabled = False
        self.secrets = secrets
        try:
            self.home = (Path.home() if home is None else Path(home)).resolve()
            path = settings_path(self.home)
            if path.is_symlink() or path.parent.is_symlink() or not path.is_file():
                return
            config = json.loads(path.read_text(encoding="utf-8"))
            debug = config.get("debug", {})
            self.enabled = isinstance(debug, dict) and debug.get("capture_failed_model_requests") is True
            if self.enabled:
                self.secrets = (*secrets, getattr(model, "api_key", None))
        except Exception:
            self.enabled = False
            # Debug configuration never replaces model/controller outcomes.
            logger.warning("Debug snapshot configuration unavailable; capture disabled.")

    def request(self, *, round=None, attempt=1):
        return _Attempt(self, round, attempt)


class _Attempt:
    def __init__(self, owner, request_round, attempt):
        self.owner, self.round, self.attempt = owner, request_round, attempt
        self.request = self.response = self.error = None
        self.response_received = False
        self.elapsed = 0.0
        self.saved = False

    def __enter__(self):
        self.token = _ACTIVE.set(self if self.owner.enabled else None)
        return self

    def __exit__(self, kind, error, traceback):
        _ACTIVE.reset(self.token)
        if isinstance(error, Exception):
            self.fail("model_request" if self.error is not None else "response_validation", error=error)

    def fail(self, phase, *, error=None, code=None, details=None):
        if not self.owner.enabled or self.request is None or self.saved:
            return
        try:
            exception = self.error if self.error is not None else error
            data = {"schema_version": 1, "captured_at": datetime.now(timezone.utc).isoformat(),
                    "stage": self.owner.stage, "phase": phase, "investigation_round": self.round,
                    "attempt_count": self.attempt, "elapsed_seconds": round(self.elapsed, 6),
                    "context": self.owner.scope, "request_source": "litellm.completion kwargs",
                    "request": self.request, "response": self.response,
                    "response_received": self.response_received,
                    "error": {"exception_type": type(exception).__name__ if exception is not None else None,
                              "message": str(exception) if exception is not None else code,
                              "code": code or getattr(error, "code", None), "details": details}}
            path = _save(self.owner.home, _redacted(data, self.owner.secrets))
            self.owner.paths.append(path)
            self.saved = True
        except Exception:
            logger.warning("Failed model request snapshot could not be saved; original outcome retained.")


def capture_completion(completion, **kwargs):
    """Observe exactly these kwargs, without adding/removing provider parameters."""
    active = _ACTIVE.get()
    if active is None:
        return completion(**kwargs)
    try:
        active.request = _plain(kwargs)
    except Exception:
        logger.warning("Model request could not be captured; original request retained.")
    started = perf_counter()
    try:
        response = completion(**kwargs)
    except Exception as error:
        active.elapsed = max(0.0, perf_counter() - started)
        active.error = error
        raise
    else:
        active.elapsed = max(0.0, perf_counter() - started)
        active.response_received = True
        try:
            active.response = _plain(response)
        except Exception:
            active.response = {"unavailable": "response_serialization_failed"}
            logger.warning("Model response could not be captured; original response retained.")
        return response
