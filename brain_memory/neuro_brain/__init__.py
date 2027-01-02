"""
NeuroBrain — ONE Unified Frontier Neural Memory Package (v0.6.0).

Combines all proven Neuro components under one clean API:
  - Split CA3/CA1 episodic memory (brain_memory.v10.NeuroEngine)
  - 4-column neural cortex (ENS-4: v5a, v5b, v5c, v6) — pure NumPy CPU
  - IDF-weighted ColBERT MaxSim comparator (zero rules)
  - Shared tiny PFC checker head (153 KB, zero duplicate embeddings)
  - Benna-Fusi (2016) + Shannon context-gated live plasticity (Problem 27)
  - DeltaFastWeights surprise-gated online meaning memory (Problem 30)
  - AutoMemoryMiddleware autonomous save/recall + importance filter (Problem 29)
"""
from .automem import AutoMemoryMiddleware
from .brain import NeuroBrain
from .fast_memory import DeltaFastWeights
from .plasticity import BennaFusiPlasticity

__all__ = [
    "NeuroBrain",
    "AutoMemoryMiddleware",
    "DeltaFastWeights",
    "BennaFusiPlasticity",
]
