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

    @staticmethod
    def _content_overlap(query: str, text: str) -> int:
        stop = {"what", "when", "where", "which", "who", "whom", "whose", "why", "how", "tell", "about", "everything", "the", "is", "are", "was", "were", "and", "for", "with", "that", "this", "from", "have", "has", "had"}
        qw = {w for w in re.findall(r"[a-z0-9]{3,}", query.lower()) if w not in stop}
        tw = {w for w in re.findall(r"[a-z0-9]{3,}", text.lower()) if w not in stop}
        return len(qw & tw)

    def wake(self, query: str, top_k: int = 12) -> Dict[str, object]:
        """Wake all neurons matching query above threshold and synthesize their combined answer."""
        t0 = time.perf_counter()
        if not self.mem.episode_meta or not (query or "").strip():
            return {
                "hits": [],
                "answer": "",
                "matched_count": 0,
                "abstained": True,
                "recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        pool_k = min(len(self.mem.episode_meta), max(top_k, 1))
        raw_hits = self.mem.recall(query, top_k=pool_k, use_ca3_hop=False)
        best_mv = float(raw_hits[0]["score_mv"]) if raw_hits else 0.0
        if not raw_hits or best_mv < self.abstain_mv:
            return {
                "hits": [],
                "answer": "",
                "matched_count": 0,
                "abstained": True,
                "recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        co_fire_mv = max(1.2, best_mv * 0.45)
        kept = []
        seen_texts = set()
        for h in raw_hits:
            mv = float(h["score_mv"])
            txt = str(h["text"]).strip()
            has_overlap = self._content_overlap(query, txt) > 0
            if mv < self.abstain_mv and not (has_overlap and mv >= co_fire_mv):
                continue
            if txt in seen_texts:
                continue
            seen_texts.add(txt)
            kept.append(
                {
                    "neuron_id": int(h["ep_idx"]),
                    "score_mv": mv,
                    "text": txt,
                }
            )
        combined = " ".join(item["text"] for item in kept)
        return {
            "hits": kept,
            "answer": combined,
            "matched_count": len(kept),
            "abstained": len(kept) == 0,
            "recall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def stats(self) -> Dict[str, object]:
        return {
            "neurons_allocated": len(self.mem.episode_meta),
            "abstain_mv": self.abstain_mv,
        }
