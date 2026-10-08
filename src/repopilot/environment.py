import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Observation:
    output: str
    returncode: int


@dataclass
class LocalEnvironment:
    cwd: Path
    timeout: float = 30

    def execute(self, command: str) -> Observation:
        try:
            result = subprocess.run(
                command,
                shell=True,
                cwd=self.cwd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired as error:
            output = error.stdout or b""
            if isinstance(output, bytes):
                output = output.decode(errors="replace")
            output += f"Command timed out after {self.timeout} seconds.\n"
            print(output, end="")
            return Observation(output, 124)
        print(result.stdout, end="")
        return Observation(result.stdout, result.returncode)
