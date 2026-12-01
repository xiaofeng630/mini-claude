"""Memory investigation with offline trajectory indexing and retrieval."""

from .indexer import TrajectoryIndexer
from .journal import Journal, resolve_evidence
from .models import EvidenceRef, TaskBoundary, TextEvent, ToolEvent, TrajectoryError, TrajectoryIndex
from .retrieval import TrajectoryTools

__all__ = ["EvidenceRef", "Journal", "TaskBoundary", "TextEvent", "ToolEvent", "TrajectoryError", "TrajectoryIndex",
           "TrajectoryIndexer", "TrajectoryTools", "resolve_evidence", "InvestigationConfig", "MemoryInvestigationAgent"]


def __getattr__(name):
    # Keep trajectory indexing and retrieval imports independent of model dependencies.
    if name in ("InvestigationConfig", "MemoryInvestigationAgent"):
        from .investigator import InvestigationConfig, MemoryInvestigationAgent
        return {"InvestigationConfig": InvestigationConfig, "MemoryInvestigationAgent": MemoryInvestigationAgent}[name]
    raise AttributeError(name)
