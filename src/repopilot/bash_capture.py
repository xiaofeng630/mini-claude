"""Bounded byte capture for a single Bash output stream."""

import locale
import os
from pathlib import Path

from repopilot.storage import publish_bash_output, reserve_bash_output


READ_BYTES = 64 * 1024
PREVIEW_EDGE_BYTES = 512


class BashCapture:
    def __init__(self, repo: Path, threshold: int, limit: int, quota: int):
        self.repo = repo
        self.threshold = threshold
        self.limit = limit
        self.quota = quota
        self.buffer = bytearray()
        self.path = None
        self.stream = None
        self.capacity = 0
        self.stored = 0
        self.failure = None
        self.encoding = locale.getpreferredencoding(False)

    def _spill(self):
        try:
            reservation = reserve_bash_output(self.repo, self.limit, self.quota)
            if reservation is None:
                self.failure = "project_output_quota"
                return
            self.path, self.stream, self.capacity = reservation
            self._write(self.buffer)
            self.buffer.clear()
        except (OSError, ValueError):
            self.failure = "archive_error"

    def _write(self, chunk):
        available = self.capacity - self.stored
        remaining = memoryview(chunk)[:available]
        while remaining:
            count = self.stream.write(remaining)
            if not count:
                raise OSError("Cannot write Bash output archive")
            self.stored += count
            remaining = remaining[count:]
        if len(chunk) > available:
            self.failure = "command_output_limit" if self.capacity == self.limit else "project_output_quota"

    def append(self, chunk: bytes):
        if self.failure:
            return
        if self.stream is None:
            if len(self.buffer) + len(chunk) <= self.threshold:
                self.buffer.extend(chunk)
                return
            self._spill()
        if not self.failure:
            try:
                self._write(chunk)
            except OSError:
                self.failure = "archive_error"

    def _preview(self, head: bytes, tail: bytes) -> str:
        return (head.decode(self.encoding, errors="replace")
                + "\n[... raw Bash output; read output_file for the archived bytes ...]\n"
                + tail.decode(self.encoding, errors="replace"))

    def finish(self):
        """Return text, archive path, retained byte count and any capture failure."""
        if self.stream is None and not self.failure:
            try:
                # Equivalent to subprocess text mode for a successfully decoded small result.
                output = self.buffer.decode(self.encoding).replace("\r\n", "\n").replace("\r", "\n")
                return output, None, len(self.buffer), None
            except UnicodeError:
                # Preserve even a short binary result instead of failing to decode it.
                self._spill()

        if self.stream is None:
            output = self.buffer[:PREVIEW_EDGE_BYTES].decode(self.encoding, errors="replace")
            return output, None, 0, self.failure

        try:
            edge = min(PREVIEW_EDGE_BYTES, self.stored // 4)
            self.stream.seek(0)
            head = self.stream.read(edge)
            self.stream.seek(self.stored - edge)
            tail = self.stream.read(edge)
            self.stream.truncate(self.stored)
            os.fsync(self.stream.fileno())
            self.stream.close()
            destination = publish_bash_output(self.path)
        except OSError:
            self.close()
            return "", None, 0, "archive_error"

        self.path = None
        return self._preview(head, tail), destination, self.stored, self.failure

    def close(self):
        if self.stream:
            self.stream.close()
        if self.path:
            self.path.unlink(missing_ok=True)
