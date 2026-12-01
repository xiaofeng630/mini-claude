"""Post-task memory configuration, independent of Coding Agent settings/loop."""

from dataclasses import dataclass, field

from repopilot.memory.extraction_agent.investigator import InvestigationConfig
from repopilot.memory.budget import DEFAULT_CONTEXT_TOKENS
from repopilot.memory.extractor import _strict_json
from repopilot.storage import settings_path


class MemoryConfigurationError(ValueError):
    code = "invalid_memory_configuration"

    def __init__(self, code="invalid_memory_configuration", *, details=None):
        self.code = code
        self.details = details or {}
        super().__init__(self.details.get("hint", code))


def load_memory_context_window(home=None):
    """Read only the shared model window; offline helpers need no credentials."""
    path = settings_path(home)
    try:
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError
        if not path.exists():
            return DEFAULT_CONTEXT_TOKENS
        data = _strict_json(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError
        window = data.get("max_context_tokens", DEFAULT_CONTEXT_TOKENS)
        if type(window) is not int or window <= 0:
            raise ValueError
        return window
    except (OSError, ValueError, TypeError, RecursionError):
        raise MemoryConfigurationError("invalid_memory_configuration") from None


@dataclass(frozen=True)
class MemoryPipelineConfig:
    extractor_mode: str = "agent"
    agent: InvestigationConfig = field(default_factory=InvestigationConfig)

    def __post_init__(self):
        if self.extractor_mode == "legacy":
            raise MemoryConfigurationError("legacy_extractor_retired", details={
                "hint": "Legacy memory extraction is retired. Set memory.extractor_mode to 'agent' "
                        "or remove extractor_mode; existing Raw Memory and receipts remain compatible.",
            })
        if self.extractor_mode != "agent" or not isinstance(self.agent, InvestigationConfig):
            raise MemoryConfigurationError("invalid_memory_configuration")


def load_memory_config(home=None):
    """Read optional settings.memory; all supported configurations use the Agent."""
    path = settings_path(home)
    try:
        if path.is_symlink() or path.parent.is_symlink():
            raise ValueError
        if not path.exists():
            return MemoryPipelineConfig()
        data = _strict_json(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError
        memory = data.get("memory", {})
        if not isinstance(memory, dict) or set(memory) - {"extractor_mode", "agent"}:
            raise ValueError
        options = memory.get("agent", {})
        if not isinstance(options, dict):
            raise ValueError
        return MemoryPipelineConfig(memory.get("extractor_mode", "agent"), InvestigationConfig(**options))
    except MemoryConfigurationError:
        raise
    except (OSError, ValueError, TypeError, RecursionError):
        raise MemoryConfigurationError("invalid_memory_configuration") from None
