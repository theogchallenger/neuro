"""Drop-in NeuroMemoryPlugin: Biophysical Hippocampal Memory for any AI Agent or App.

Zero LLMs, zero cloud GPUs, zero vector DBs:
- Wraps BiophysicalHippocampalMemory (RawByteDelayReceptorBank + ConductanceDendrite + CA3 links).
- Observes incoming turns/facts in 1 shot and wakes only the relevant neurons (>= abstain_mv).
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Sequence

from .hippocampus import BiophysicalHippocampalMemory


class NeuroMemoryPlugin:
    """3-method drop-in neuron memory module (observe / wake / stats)."""

    def __init__(self, abstain_mv: float = 2.5) -> None:
        self.abstain_mv = abstain_mv
        self.mem = BiophysicalHippocampalMemory()
        self._seen_texts: set[str] = set()
        self._turn_idx = 0

    @staticmethod
    def _split_clauses(text: str) -> List[str]:
        parts = [p.strip() for p in re.split(r"[\n;]+|(?<=[.!?])\s+", text) if p.strip()]
        out: List[str] = []
        for p in parts:
            if len(p) > 65:
                sub = [s.strip() for s in re.split(r",\s+and\s+|(?<!\d),\s+(?!\d)", p) if len(s.strip()) >= 4]
                out.extend(sub if sub else [p])
            else:
                out.append(p)
        return out or [text]

    def observe(self, text: str, session_id: str = "agent") -> int:
        """Store a fact or conversation turn into sparse biophysical neurons (0 LLM tokens)."""
        clean = (text or "").strip()
        if not clean:
            return 0
        added = 0
        for clause in self._split_clauses(clean):
            if clause in self._seen_texts:
                continue
            ep_idx = self.mem.absorb_turn(clause, session_id=session_id, turn_idx=self._turn_idx)
            if ep_idx >= 0:
                self._seen_texts.add(clause)
                self._turn_idx += 1
                added += 1
        return added

    def observe_history(self, history: Sequence[Dict[str, str]], session_id: str = "agent") -> int:
        """Index conversation turns incrementally without duplicating already-absorbed turns."""
        added = 0
        for msg in history:
            content = str(msg.get("content", "") or "").strip()
            if content:
                added += self.observe(content, session_id=session_id)
        return added

    def wake(self, query: str, top_k: int = 2) -> Dict[str, object]:
        """Wake only neurons matching query above abstain_mv; returns empty list if unknown."""
        t0 = time.perf_counter()
        if not self.mem.episode_meta or not (query or "").strip():
            return {"hits": [], "abstained": True, "recall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

        raw_hits = self.mem.recall(query, top_k=top_k, use_ca3_hop=False)
        kept = [
            {
                "neuron_id": int(h["ep_idx"]),
                "score_mv": float(h["score_mv"]),
                "text": str(h["text"]),
            }
            for h in raw_hits
            if float(h["score_mv"]) >= self.abstain_mv
        ]
        return {
            "hits": kept,
            "abstained": len(kept) == 0,
            "recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def stats(self) -> Dict[str, object]:
        return {
            "neurons_allocated": len(self.mem.episode_meta),
            "abstain_mv": self.abstain_mv,
        }
