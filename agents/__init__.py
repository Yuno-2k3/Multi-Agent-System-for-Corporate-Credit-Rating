"""Agents package for multi-agent credit rating (M7 stacking of specialists).

This package initially exported from `combined_agents.py`. The codebase now
uses `Cores.py` (consolidated). Export the main classes from `Cores` to
keep imports stable for existing callers.
"""

from .Cores import QuantitativeRiskOrchestrator, LLMBasedOrchestrator, ExecutiveAgent
from .specialist import SpecialistAgent

# Backwards compatibility: provide old name
OrchestratorAgent = QuantitativeRiskOrchestrator

__all__ = [
    "QuantitativeRiskOrchestrator",
    "LLMBasedOrchestrator",
    "ExecutiveAgent",
    "OrchestratorAgent",
    "SpecialistAgent",
]
