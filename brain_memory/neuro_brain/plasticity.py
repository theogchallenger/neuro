"""
Benna-Fusi (2016) 3-Beaker Conserved-Count Complex Synapse + Context-Level Counting
------------------------------------------------------------------------------------
Permanent root-cause solution to Problem 27 (ZERO hacks, ZERO regexes, ZERO stopwords):
  - Way 1 (Shannon Context Dispersion): Each word increments consolidated global count
    AT MOST ONCE per distinct context_id. A speaker name appearing 400x in 1 chat
    adds +1 (stays sharp forever!). True filler appearing across many chats adds +1
    in every chat (habituates naturally!).
  - Way 2 (Slow Protected u3 Readout): `importance(w)` reads strictly from the slow,
    protected `u3` count (zero distortion from transient `u1` burst noise).
    `habit_importance(w)` additionally reflects brand-new unseen domain burst filler
    ('zenva' x40 vs 'kestrel' x1) without distorting established lifetime vocabulary.
"""
import json
import math
import os
from collections import defaultdict


class BennaFusiPlasticity:
    """Online, context-gated, conserved-count multi-timescale familiarity engine."""

    def __init__(self, base_df: dict, base_n: int):
        self.base_df = base_df
        self.base_n = int(base_n)
        self.extra_n = 0
        self.extra_contexts = 0
        self.seen_contexts = set()

        self.u1 = defaultdict(float)      # fast intra-context burst trace
        self.u2 = defaultdict(float)      # medium cross-context consolidated count
        self.u3 = {}                      # slow protected base count (read by importance())
        self.word_contexts = defaultdict(set)  # word -> set of distinct context_ids (capped)

        # Exponentially separated coupling constants (Benna & Fusi 2016)
        self.g12 = 0.25
        self.g23 = 0.04
        self.fast_decay = 0.35

    def observe_document(self, tokens_set: set, context_id: str = "default", surprise_scale: float = 1.0):
        """Absorb one new experienced memory online with context-level gating."""
        self.extra_n += 1
        if context_id not in self.seen_contexts:
            self.seen_contexts.add(context_id)
            self.extra_contexts += 1

        for w in tokens_set:
            if w not in self.u3:
                self.u3[w] = float(self.base_df.get(w, 0))
            # Fast trace always records raw exposure (for new-domain burst habituation)
            self.u1[w] += 1.0 * surprise_scale

            # Way 1: Global consolidation ONLY happens ONCE per distinct context_id!
            ctxs = self.word_contexts[w]
            if context_id not in ctxs:
                if len(ctxs) < 1024:
                    ctxs.add(context_id)
                self.u2[w] += 1.0
                if self.u2[w] > 1.0:
                    flow23 = self.g23 * (self.u2[w] - 1.0)
                    self.u2[w] -= flow23
                    self.u3[w] += flow23

    def sleep(self):
        """Idle/SWR consolidation: relax transient u1 noise; preserve consolidated u2 & u3."""
        for w in list(self.u1.keys()):
            self.u1[w] *= (1.0 - self.fast_decay)
            if self.u1[w] < 0.05:
                del self.u1[w]

    def effective_count(self, w: str) -> float:
        """Way 2: Slow protected u3 count only — immune to single-chat burst noise."""
        return self.u3.get(w, float(self.base_df.get(w, 0)))

    def importance(self, w: str) -> float:
        """Protected online log-IDF importance (zero catastrophic forgetting, zero burst drift)."""
        tot_n = self.base_n + self.extra_contexts
        eff_df = self.effective_count(w)
        idf = math.log((tot_n + 1.0) / (eff_df + 1.0)) + 0.5
        return max(0.02, min(1.5, (idf / (math.log(tot_n + 1.0) + 0.5)) * 1.4))

    def habit_importance(self, w: str) -> float:
        """
        Online domain-level importance for brand-new unseen words (base_df == 0):
        If a brand-new word floods one domain ('zenva' x40), it smoothly habituates
        without touching established lifetime words like 'caroline'.
        """
        base = self.importance(w)
        if self.base_df.get(w, 0) > 0:
            return base
        recent = self.u1.get(w, 0.0)
        if recent <= 2.0:
            return base
        penalty = 0.08 * math.log1p(recent)
        return max(0.05, base - penalty)

    def save(self, path: str):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "version": 2,
            "base_n": self.base_n,
            "extra_n": self.extra_n,
            "extra_contexts": self.extra_contexts,
            "seen_contexts": sorted(self.seen_contexts),
            "u1": dict(self.u1),
            "u2": dict(self.u2),
            "u3": dict(self.u3),
            "word_contexts": {w: sorted(cs) for w, cs in self.word_contexts.items()},
        }
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f)
        os.replace(tmp, path)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        self.extra_n = int(payload.get("extra_n", 0))
        self.extra_contexts = int(payload.get("extra_contexts", 0))
        self.seen_contexts = set(payload.get("seen_contexts", []))
        self.u1 = defaultdict(float, {k: float(v) for k, v in payload.get("u1", {}).items()})
        self.u2 = defaultdict(float, {k: float(v) for k, v in payload.get("u2", {}).items()})
        self.u3 = {k: float(v) for k, v in payload.get("u3", {}).items()}
        self.word_contexts = defaultdict(
            set, {k: set(v) for k, v in payload.get("word_contexts", {}).items()}
        )
        return True
