"""Broca Cortical Sequence Generator: non-LLM, non-backprop answer synthesis from recalled engrams.

Uses purely biological mechanisms:
- STDP directed causal transitions (w_t -> w_{t+1} and skip-1 w_t -> w_{t+2}) learned from experienced turns.
- Presynaptic short-term depression (_tok_rate) suppressing common function words naturally (no stopword list!).
- Query-induced synaptic fatigue (words in the question depress their own firing so new answer words win).
- M-current (KCNQ) spike-frequency adaptation preventing repetitive token loops during rollout.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple


class BrocaCorticalGenerator:
    """Self-organizing STDP lexical assembly & M-current sequence generator."""

    def __init__(self, depression_gain: float = 40.0, m_adapt: float = 1.5):
        self.depression_gain = depression_gain
        self.m_adapt = m_adapt
        self.tok_rate: Dict[str, int] = {}
        self.total_toks: int = 0
        # Directed STDP causal transition weights: prev_tok -> {next_tok: strength}
        self.stdp_next: Dict[str, Dict[str, float]] = {}

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        # Simple whitespace + trailing punctuation strip (no regexes, no NLP libraries)
        out: List[str] = []
        for raw in text.split():
            tok = raw.strip(".,!?;:\"'()[]{}")
            if tok:
                out.append(tok)
        return out

    def observe_text(self, text: str) -> None:
        """Learns causal STDP token transitions and presynaptic firing rates from an experienced utterance."""
        toks = self._tokenize(text)
        if not toks:
            return
        for i, tok in enumerate(toks):
            lo = tok.lower()
            self.total_toks += 1
            self.tok_rate[lo] = self.tok_rate.get(lo, 0) + 1
            if i + 1 < len(toks):
                nxt = toks[i + 1].lower()
                row = self.stdp_next.setdefault(lo, {})
                row[nxt] = row.get(nxt, 0.0) + 1.0

    def _presynaptic_gain(self, tok_lower: str) -> float:
        if self.total_toks == 0:
            return 1.0
        rate = self.tok_rate.get(tok_lower, 0) / self.total_toks
        return 1.0 / (1.0 + self.depression_gain * rate)

    def generate_from_engrams(
        self,
        question: str,
        recalled_texts: List[str],
        max_tokens: int = 8,
    ) -> str:
        """Synthesizes a concise answer phrase from recalled hippocampal engrams via local window + STDP + M-current."""
        if not recalled_texts:
            return ""
        q_toks = {t.lower() for t in self._tokenize(question)}
        q_salient = {t: self._presynaptic_gain(t) for t in q_toks}

        # 1. Focus on the highest-scoring local dendritic window across top-3 recalled engrams
        best_win_toks: List[str] = []
        best_win_score = -1.0
        for rank, txt in enumerate(recalled_texts[:3]):
            toks = self._tokenize(txt)
            if not toks:
                continue
            rank_w = 1.0 / (1.0 + 0.5 * rank)
            win_len = 14
            if len(toks) <= win_len:
                w_sc = rank_w * sum(q_salient.get(t.lower(), 0.0) for t in toks)
                if w_sc > best_win_score:
                    best_win_score = w_sc
                    best_win_toks = toks
            else:
                for start in range(len(toks) - win_len + 1):
                    seg = toks[start:start + win_len]
                    seen_q = set()
                    w_sc = 0.0
                    for t in seg:
                        lo = t.lower()
                        if lo in q_salient and lo not in seen_q:
                            w_sc += q_salient[lo]
                            seen_q.add(lo)
                    w_sc *= rank_w
                    if w_sc > best_win_score:
                        best_win_score = w_sc
                        best_win_toks = seg

        if not best_win_toks:
            best_win_toks = self._tokenize(recalled_texts[0])[:14]
        if not best_win_toks:
            return ""

        # 2. Score tokens in the focused engram window: query words are fatigued (0.0), novel salient words win
        cand_scores: Dict[str, float] = {}
        cand_surface: Dict[str, str] = {}
        for ti, tok in enumerate(best_win_toks):
            lo = tok.lower()
            cand_surface.setdefault(lo, tok)
            if lo in q_toks:
                continue
            prox = 0.0
            for off in (-3, -2, -1, 1, 2, 3):
                nb_i = ti + off
                if 0 <= nb_i < len(best_win_toks) and best_win_toks[nb_i].lower() in q_toks:
                    prox += q_salient.get(best_win_toks[nb_i].lower(), 0.2) / abs(off)
            sc = self._presynaptic_gain(lo) * (0.3 + prox)
            if sc > cand_scores.get(lo, 0.0):
                cand_scores[lo] = sc

        if not cand_scores:
            return " ".join(best_win_toks[:max_tokens])

        seed = max(cand_scores, key=lambda k: cand_scores[k])
        # Find seed's position in best_win_toks and roll forward along the engram's causal STDP sequence
        seed_pos = next((i for i, t in enumerate(best_win_toks) if t.lower() == seed), 0)
        generated: List[str] = [best_win_toks[seed_pos]]
        m_current: Dict[str, float] = {seed: self.m_adapt}
        cur = seed

        for pos in range(seed_pos + 1, min(len(best_win_toks), seed_pos + max_tokens)):
            nxt = best_win_toks[pos].lower()
            w_stdp = self.stdp_next.get(cur, {}).get(nxt, 0.0)
            gain = self._presynaptic_gain(nxt)
            val = (math.log1p(w_stdp) * 0.4 + cand_scores.get(nxt, 0.1)) * gain - m_current.get(nxt, 0.0)
            if val < 0.05 and len(generated) >= 2:
                break
            generated.append(best_win_toks[pos])
            cur = nxt
            m_current[cur] = m_current.get(cur, 0.0) + self.m_adapt

        return " ".join(generated)
