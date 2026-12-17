"""Pure-NumPy Neocortex Semantic Bridge (0 LLMs, 0 PyTorch/ONNX).

Loads a compact 1.5 MB quantized int8 static co-occurrence table (`neocortex_64d.npz`)
to bridge zero-overlap conceptual synonyms (e.g. "much" <-> "price", "vehicle" <-> "drive",
"drink" <-> "coffee") alongside the biophysical Hippocampal byte-delay receptor bank.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

_DEFAULT_NPZ = Path(__file__).with_name("neocortex_64d.npz")


class NeocortexSemanticBridge:
    """Lazy-loaded pure-NumPy 64-D static semantic cortex."""

    def __init__(self, npz_path: Path = _DEFAULT_NPZ) -> None:
        self.npz_path = npz_path
        self._loaded = False
        self._words: List[str] = []
        self._w2i: Dict[str, int] = {}
        self._mat: Optional[np.ndarray] = None
        self._change_proto: Optional[np.ndarray] = None

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        if not self.npz_path.exists():
            return
        data = np.load(self.npz_path)
        words = [str(w) for w in data["words"]]
        q_emb = data["q_emb"].astype(np.float32)
        scales = data["scales"][:, None].astype(np.float32)
        mat = q_emb * scales
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        mat = mat / np.maximum(norms, 1e-8)
        self._words = words
        self._w2i = {w: i for i, w in enumerate(words)}
        self._mat = mat
        proto_words = ("changed", "switched", "migrated", "replaced", "moved")
        p_vecs = [mat[self._w2i[w]] for w in proto_words if w in self._w2i]
        if p_vecs:
            proto = np.mean(p_vecs, axis=0)
            pn = float(np.linalg.norm(proto))
            self._change_proto = (proto / pn) if pn > 1e-8 else None

    def max_change_drive(self, words: Sequence[str]) -> float:
        """Continuous 64-D transition/prediction-error drive (0..1) without hardcoded verb regexes."""
        self._ensure_loaded()
        if self._mat is None or self._change_proto is None:
            return 0.0
        idxs = [self._w2i[w] for w in words if w in self._w2i]
        if not idxs:
            return 0.0
        return float(np.max(self._mat[idxs] @ self._change_proto))

    def has_word(self, word: str) -> bool:
        self._ensure_loaded()
        return word.lower() in self._w2i

    def max_word_sim(self, query_word: str, candidate_words: Sequence[str]) -> float:
        """Max cosine similarity between query_word and any word in candidate_words."""
        self._ensure_loaded()
        if self._mat is None:
            return 0.0
        qi = self._w2i.get(query_word.lower())
        if qi is None:
            return 0.0
        c_idxs = [self._w2i[cw] for cw in candidate_words if cw in self._w2i]
        if not c_idxs:
            return 0.0
        qv = self._mat[qi]
        sims = self._mat[c_idxs] @ qv
        return float(np.max(sims))

    def expand_neighbors(self, query_word: str, top_k: int = 8, min_sim: float = 0.42) -> List[str]:
        """Returns nearest semantic neighbors in pure NumPy (<0.2 ms) for zero-overlap FTS5 lookup."""
        self._ensure_loaded()
        if self._mat is None:
            return []
        qi = self._w2i.get(query_word.lower())
        if qi is None:
            return []
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            sims = self._mat @ self._mat[qi]
        top_idxs = np.argpartition(sims, -min(top_k + 1, len(sims)))[-(top_k + 1):]
        ranked = sorted(
            ((float(sims[i]), self._words[int(i)]) for i in top_idxs if int(i) != qi and float(sims[i]) >= min_sim),
            reverse=True,
        )
        return [w for _, w in ranked[:top_k]]

    def sentence_sim(self, words_a: Sequence[str], words_b: Sequence[str]) -> float:
        """Mean-pooled unit-norm sentence cosine similarity in 64-D Neocortex space."""
        self._ensure_loaded()
        if self._mat is None:
            return 0.0
        ia = [self._w2i[w] for w in words_a if w in self._w2i]
        ib = [self._w2i[w] for w in words_b if w in self._w2i]
        if not ia or not ib:
            return 0.0
        va = np.mean(self._mat[ia], axis=0)
        vb = np.mean(self._mat[ib], axis=0)
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na <= 1e-8 or nb <= 1e-8:
            return 0.0
        return float(np.dot(va, vb) / (na * nb))
