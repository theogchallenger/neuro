"""Self-taught sensory representation learning without pre-trained transformers.

Implements:
- SensoryReceptorBank: raw text -> sparse signed receptor projections (word unigrams/bigrams + char 3-grams).
- SelfTaughtL4Cortex: unsupervised competitive Hebbian/Oja + homeostatic k-WTA feature learning.
- SelfTaughtCorticalSystem: full L1/Thalamus -> L4 (self-taught) -> L2/3 (HumanCorticalLayer) pipeline.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from .biophysics import PyramidalCompartmentNeuron
from .cortical_layer import HumanCorticalLayer, LayerForwardResult
from .embedder import normalize


class SensoryReceptorBank:
    """Projects raw text streams into sparse receptor activations with zero pre-trained weights."""

    def __init__(self, dim: int = 512, stream_mode: bool = False, stream_decay: float = 1.0):
        self.dim = dim
        self.stream_mode = stream_mode
        self.stream_decay = stream_decay

    def encode_stream(self, text: str, decay: Optional[float] = None) -> List[float]:
        """Streams tokens word-by-word over time (t=0,1,...) with Kir2 working memory + asymmetric STDP."""
        vec = [0.0] * self.dim
        s = (text or "").lower().strip()
        if not s:
            return vec
        words = re.findall(r"[a-z0-9']+", s)
        if not words:
            return vec
        d = self.stream_decay if decay is None else decay
        prev_w: Optional[str] = None
        seen_w = set()
        seen_tr = set()
        for t, w in enumerate(words):
            if d < 1.0:
                for i in range(self.dim):
                    if vec[i] != 0.0:
                        vec[i] *= d
            salience = 1.5 if t < 2 else 1.0
            scale = 2.0 * salience if w not in seen_w else 0.7
            seen_w.add(w)
            h = int(hashlib.md5(f"w:{w}".encode(), usedforsecurity=False).hexdigest()[:8], 16)
            vec[h % self.dim] += (1.0 if ((h >> 8) & 1) == 0 else -1.0) * scale
            if t < 2:
                hp = int(hashlib.md5(f"pos{t}:{w}".encode(), usedforsecurity=False).hexdigest()[:8], 16)
                vec[hp % self.dim] += (1.0 if ((hp >> 8) & 1) == 0 else -1.0) * 2.0
            if prev_w is not None:
                edge = f"{prev_w}->{w}"
                if edge not in seen_tr:
                    seen_tr.add(edge)
                    he = int(hashlib.md5(f"stdp:{edge}".encode(), usedforsecurity=False).hexdigest()[:8], 16)
                    vec[he % self.dim] += (1.0 if ((he >> 8) & 1) == 0 else -1.0) * 2.5
            prev_w = w
        return normalize(vec)

    def encode(self, text: str) -> List[float]:
        """Encodes raw text with receptor saturation, temporal reference-frame binding, and causal STDP."""
        if self.stream_mode:
            return self.encode_stream(text)
        vec = [0.0] * self.dim
        s = (text or "").lower().strip()
        if not s:
            return vec
        words = re.findall(r"[a-z0-9']+", s)
        if not words:
            return vec
        w_counts = Counter(words)
        feats = [("w", w, 2.0 * (1.0 + math.log(cnt))) for w, cnt in w_counts.items()]
        bg_counts = Counter(f"{words[i]}_{words[i + 1]}" for i in range(len(words) - 1))
        feats.extend(("bg", bg, 2.5 * (1.0 + math.log(cnt))) for bg, cnt in bg_counts.items())
        n_w = len(words)
        for t, w in enumerate(words):
            rel = t / n_w
            frame = "onset" if t < 2 else ("early" if rel < 0.35 else ("mid" if rel < 0.70 else "late"))
            feats.append((frame, w, 1.5))
        for kind, tok, weight in feats:
            h = int(hashlib.md5(f"{kind}:{tok}".encode(), usedforsecurity=False).hexdigest()[:8], 16)
            idx = h % self.dim
            sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0
            vec[idx] += sign * weight
        return normalize(vec)


class RawByteDelayReceptorBank:
    """Zero-regex, zero-MD5 raw byte cortical delay-line receptors (temporal axonal delays over ASCII/UTF-8 bytes)."""

    def __init__(self, dim: int = 8192):
        self.dim = dim

    def encode(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        for idx, val in self.encode_sparse(text):
            vec[idx] = val
        return vec

    def encode_sparse(self, text: str) -> List[Tuple[int, float]]:
        """Sparse O(len(text)) version of encode() returning normalized (index, weight) pairs."""
        raw = (text or "").lower().encode("utf-8", "ignore")
        if not raw:
            return []
        acc: Dict[int, float] = {}
        dim = self.dim
        p2, p1 = 0, 0
        for b in raw:
            i1 = b % dim
            i2 = (p1 * 131 + b) % dim
            i3 = (p2 * 17191 + p1 * 131 + b) % dim
            acc[i1] = acc.get(i1, 0.0) + 0.3
            acc[i2] = acc.get(i2, 0.0) + 1.0
            acc[i3] = acc.get(i3, 0.0) + 1.5
            p2, p1 = p1, b
        norm = math.sqrt(sum(v * v for v in acc.values()))
        if norm <= 1e-12:
            return []
        inv = 1.0 / norm
        return [(i, v * inv) for i, v in acc.items() if v != 0.0]


class NumericReceptorBank:
    """Population-coded tuning curves (place/grid-like receptors) for continuous numerical/sensor streams."""

    def __init__(self, num_features: int, bins_per_feature: int = 16, sigma: float = 0.25):
        self.num_features = num_features
        self.bins_per_feature = bins_per_feature
        self.sigma = sigma
        self.dim = num_features * bins_per_feature
        self._mins: List[float] = []
        self._maxs: List[float] = []
        self._centers = [
            i / max(1, bins_per_feature - 1) for i in range(bins_per_feature)
        ]

    def fit_range(self, samples: List[List[float]]) -> None:
        if not samples:
            return
        self._mins = [min(s[j] for s in samples) for j in range(self.num_features)]
        self._maxs = [max(s[j] for s in samples) for j in range(self.num_features)]

    def encode(self, values: List[float]) -> List[float]:
        vec = [0.0] * self.dim
        inv_2s2 = 1.0 / (2.0 * self.sigma * self.sigma)
        for j in range(min(self.num_features, len(values))):
            lo = self._mins[j] if j < len(self._mins) else 0.0
            hi = self._maxs[j] if j < len(self._maxs) else 1.0
            span = (hi - lo) if (hi - lo) > 1e-9 else 1.0
            v_norm = max(0.0, min(1.0, (values[j] - lo) / span))
            base = j * self.bins_per_feature
            for b, c in enumerate(self._centers):
                diff = v_norm - c
                vec[base + b] = math.exp(-diff * diff * inv_2s2)
        return normalize(vec)


class VisionPatchReceptorBank:
    """2D V1-like spatial intensity + horizontal/vertical edge receptors for image grids."""

    def __init__(self, height: int, width: int):
        self.height = height
        self.width = width
        self.dim = height * width * 3

    def encode(self, pixels: List[float]) -> List[float]:
        """Encodes flattened grayscale image into intensity + dx + dy V1 simple-cell channels."""
        n = self.height * self.width
        p = list(pixels[:n]) + [0.0] * max(0, n - len(pixels))
        dx = [0.0] * n
        dy = [0.0] * n
        for r in range(self.height):
            for c in range(self.width):
                idx = r * self.width + c
                if c + 1 < self.width:
                    dx[idx] = p[idx + 1] - p[idx]
                if r + 1 < self.height:
                    dy[idx] = p[idx + self.width] - p[idx]
        return normalize(p + dx + dy)


class SelfTaughtL4Cortex:
    """Unsupervised L4 cortical feature layer with homeostatic k-WTA + Oja-Hebbian plasticity."""

    def __init__(
        self,
        input_dim: int = 512,
        n_columns: int = 256,
        k_wta: int = 24,
        k_learn: int = 8,
        lr: float = 0.08,
        skip_weight: float = 0.5,
        local_threshold: Optional[float] = 0.45,
    ):
        self.input_dim = input_dim
        self.n_columns = n_columns
        self.k_wta = max(1, min(k_wta, n_columns))
        self.k_learn = max(1, min(k_learn, n_columns))
        self.lr = lr
        self.skip_weight = max(0.0, min(1.0, skip_weight))
        self.local_threshold = local_threshold
        self.weights: List[List[float]] = []
        self.usage: List[float] = []
        self.frozen: List[bool] = []
        self.thresholds: List[float] = []
        self._sim_ema: float = 0.0
        self._sim_cnt: int = 0

    @property
    def output_dim(self) -> int:
        return self.n_columns + (self.input_dim if self.skip_weight > 0.0 else 0)

    def consolidate(self) -> int:
        """KIBRA-freezes active L4 columns after a task phase so future tasks never drift prior representations."""
        newly_frozen = 0
        for j in range(len(self.frozen)):
            if not self.frozen[j]:
                self.frozen[j] = True
                newly_frozen += 1
        return newly_frozen

    def observe(self, x: List[float], epochs: int = 1) -> None:
        """Self-taught unsupervised plasticity on an unlabeled sensory vector without drifting frozen columns."""
        nx = normalize(x)
        if not nx:
            return
        if not self.weights:
            self.weights.append(list(nx))
            self.usage.append(1.0)
            self.frozen.append(False)
            self.thresholds.append(0.25)
            return
        for _ in range(max(1, epochs)):
            nz = [(i, val) for i, val in enumerate(nx) if val != 0.0]
            sims = [sum(col[i] * val for i, val in nz) for col in self.weights]
            max_sim = max(sims)
            self._sim_cnt += 1
            self._sim_ema += (max_sim - self._sim_ema) / self._sim_cnt
            if len(self.weights) < self.n_columns and max_sim < 0.75:
                self.weights.append(list(nx))
                self.usage.append(1.0)
                self.frozen.append(False)
                self.thresholds.append(max(0.15, 0.75 * self._sim_ema))
                continue
            plastic = [j for j in range(len(self.weights)) if not self.frozen[j]]
            if not plastic:
                return
            plastic.sort(key=lambda j: sims[j] - 0.005 * self.usage[j], reverse=True)
            for rank, j in enumerate(plastic[: self.k_learn]):
                step_lr = self.lr / (rank + 1)
                self.usage[j] += 1.0
                self.weights[j] = normalize(
                    [(1.0 - step_lr) * w + step_lr * xi for w, xi in zip(self.weights[j], nx)]
                )
                self.thresholds[j] = max(0.15, 0.75 * self._sim_ema)

    def observe_batch(self, vectors: List[List[float]], epochs: int = 3) -> None:
        """Learns/recruits L4 receptive fields from an unlabeled sensory stream."""
        if not vectors:
            return
        for _ in range(max(1, epochs)):
            for x in vectors:
                self.observe(x, epochs=1)

    def encode(self, x: List[float]) -> List[float]:
        """Produces sparse L4 representation (local-threshold or k-WTA), optionally with L1 skip."""
        nx = normalize(x)
        l4_out = [0.0] * self.n_columns
        if self.weights:
            nz = [(i, val) for i, val in enumerate(nx) if val != 0.0]
            if self.local_threshold is not None:
                for j, col in enumerate(self.weights):
                    thr = self.thresholds[j] if j < len(self.thresholds) else self.local_threshold
                    act = sum(col[i] * val for i, val in nz) - thr
                    if act > 0.0:
                        l4_out[j] = act
                if any(l4_out):
                    l4_out = normalize(l4_out)
            else:
                acts = [
                    max(0.0, sum(col[i] * val for i, val in nz))
                    for col in self.weights
                ]
                top_idx = sorted(range(len(acts)), key=lambda j: acts[j], reverse=True)[: self.k_wta]
                for j in top_idx:
                    l4_out[j] = acts[j]
                l4_out = normalize(l4_out)
        if self.skip_weight > 0.0:
            return normalize(
                [self.skip_weight * xi for xi in nx]
                + [(1.0 - self.skip_weight) * oi for oi in l4_out]
            )
        return l4_out


class SpikingEpropCortex:
    """Biophysical spiking cortical layer using PyramidalCompartmentNeuron, PV+ k-WTA, and e-prop eligibility traces."""

    def __init__(
        self,
        input_dim: int = 1024,
        n_columns: int = 256,
        k_wta: int = 32,
        skip_weight: float = 0.6,
        dt_ms: float = 5.0,
    ):
        self.input_dim = input_dim
        self.n_columns = n_columns
        self.k_wta = max(1, min(k_wta, n_columns))
        self.skip_weight = max(0.0, min(1.0, skip_weight))
        self.dt_ms = dt_ms
        self.columns: List[PyramidalCompartmentNeuron] = [
            PyramidalCompartmentNeuron(n_basal=1) for _ in range(n_columns)
        ]
        for col in self.columns:
            col.soma.tau_m_ms = 10.0  # Human specific membrane capacitance Cm ~ 0.5 uF/cm^2
        self.weights: List[List[float]] = [[0.0] * input_dim for _ in range(n_columns)]
        self._seeded_cols: int = 0
        self.receptors = SensoryReceptorBank(dim=input_dim)

    @property
    def output_dim(self) -> int:
        return self.n_columns + (self.input_dim if self.skip_weight > 0.0 else 0)

    def _spike_step(self, word_vec: List[float], ach: float = 0.8) -> List[float]:
        nz = [(i, val) for i, val in enumerate(word_vec) if val != 0.0]
        raw_rates = []
        for k in range(self.n_columns):
            wk = self.weights[k]
            i_syn = 140.0 * sum(val * wk[i] for i, val in nz)
            res = self.columns[k].step([max(0.0, i_syn)], dt_ms=self.dt_ms, ach_novelty=ach)
            rate = (
                (1.5 if res["soma"].burst else 1.0)
                if res["soma"].spiked
                else max(0.0, (res["soma"].v_mv + 62.0) / 12.0)
            )
            raw_rates.append((rate, k))
        raw_rates.sort(reverse=True)
        out = [0.0] * self.n_columns
        for r, k in raw_rates[: self.k_wta]:
            if r > 0.0:
                out[k] = r
        return out

    def observe_sequence(self, text: str, lr: float = 0.03) -> None:
        """Self-supervised next-token spiking prediction using Bellec et al. (2020) e-prop eligibility traces."""
        words = re.findall(r"[a-z0-9']+", (text or "").lower())
        if len(words) < 2:
            return
        if self._seeded_cols < self.n_columns:
            for w in words:
                if self._seeded_cols >= self.n_columns:
                    break
                self.weights[self._seeded_cols] = [0.25 * val for val in self.receptors.encode(w)]
                self._seeded_cols += 1
        for c in self.columns:
            c.soma.reset()
        elig: Dict[int, float] = {}
        stride = max(1, self.input_dim // self.n_columns)
        for wi in range(len(words) - 1):
            v_curr = self.receptors.encode(words[wi])
            v_next = self.receptors.encode(words[wi + 1])
            nz = [(i, val) for i, val in enumerate(v_curr) if val != 0.0]
            for i in list(elig.keys()):
                elig[i] *= 0.70
                if abs(elig[i]) < 1e-4:
                    del elig[i]
            for i, val in nz:
                elig[i] = elig.get(i, 0.0) + val
            sp_curr = self._spike_step(v_curr)
            for k in range(self.n_columns):
                t_val = 1.0 if sum(v_next[k::self.n_columns][:stride]) > 0.05 else 0.0
                e = t_val - sp_curr[k]
                if abs(e) > 1e-4:
                    wk = self.weights[k]
                    for i, e_val in elig.items():
                        wk[i] += lr * (e * e_val - 0.05 * sp_curr[k] * wk[i])

    def encode(self, text: str) -> List[float]:
        """Encodes text through biophysical spiking dynamics + optional L1 thalamic skip."""
        for c in self.columns:
            c.soma.reset()
        acc = [0.0] * self.n_columns
        for w in re.findall(r"[a-z0-9']+", (text or "").lower()):
            sp = self._spike_step(self.receptors.encode(w))
            for k in range(self.n_columns):
                acc[k] += sp[k]
        sp_norm = normalize(acc)
        if self.skip_weight <= 0.0:
            return sp_norm
        raw_q = self.receptors.encode(text)
        return normalize(
            [self.skip_weight * x for x in raw_q]
            + [(1.0 - self.skip_weight) * s for s in sp_norm]
        )


class SelfTaughtCorticalSystem:
    """End-to-end self-taught cortical network: Raw Text -> Receptors -> L4 -> L2/3 HumanCorticalLayer."""

    def __init__(
        self,
        num_classes: int = 0,
        receptor_dim: int = 512,
        n_l4_columns: int = 256,
        k_wta: int = 24,
        skip_weight: float = 0.5,
        use_flyhash: bool = False,
    ):
        self.receptors = SensoryReceptorBank(dim=receptor_dim)
        self.l4 = SelfTaughtL4Cortex(
            input_dim=receptor_dim,
            n_columns=n_l4_columns,
            k_wta=k_wta,
            skip_weight=skip_weight,
        )
        self.l23 = HumanCorticalLayer(
            num_neurons=num_classes,
            input_dim=self.l4.output_dim,
            k_active=1,
            use_flyhash=use_flyhash,
            use_centerer=False,
        )
        self.label_to_col: Dict[str, int] = {}
        self.col_to_label: Dict[int, str] = {}
        self._raw_syn_rate: List[float] = [0.0] * receptor_dim
        self._raw_syn_seen: int = 0
        self._hab_gains: List[float] = [1.0] * receptor_dim
        self._hab_l4_weights: List[List[float]] = []
        self._hab_dirty: bool = True
        self._working_memory: List[float] = []
        self._l5_trigram: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
        self._l5_bigram: Dict[str, Counter] = defaultdict(Counter)
        self._l5_col_bigram: Dict[Tuple[int, str], Counter] = defaultdict(Counter)
        self._col_usage: List[float] = []

    def reset_working_memory(self) -> None:
        """Resets persistent Kir2 UP-state working memory between unrelated episodes."""
        self._working_memory = []

    def step_episode(self, text: str, decay: float = 0.65) -> Optional[str]:
        """Processes a multi-turn stream with recurrent working memory + apical BAC context."""
        feat = self._encode_hab_feat(text)
        if not self._working_memory or len(self._working_memory) != len(feat):
            self._working_memory = list(feat)
        else:
            self._working_memory = normalize(
                [decay * w + (1.0 - decay) * f for w, f in zip(self._working_memory, feat)]
            )
        idx = self.l23.predict(self._working_memory)
        return self.col_to_label.get(idx) if idx is not None else None

    def learn_label(self, text: str, label: str, now_ts: Optional[float] = None) -> Dict[str, object]:
        """Open-world continual learning: births a new cortical column when an unseen label arrives."""
        if label not in self.label_to_col:
            idx = self.l23.add_column()
            self.label_to_col[label] = idx
            self.col_to_label[idx] = label
        return self.train_step(text, target_idx=self.label_to_col[label], now_ts=now_ts)

    def observe_and_discover(
        self,
        text: str,
        surprise_threshold: float = 0.85,
        max_columns: int = 16,
        bcm_penalty: float = 0.02,
        now_ts: Optional[float] = None,
    ) -> Dict[str, object]:
        """Unsupervised open-world concept discovery with habituation + BCM usage balancing (0 labels)."""
        raw = self.receptors.encode(text)
        self._raw_syn_seen += 1
        for i, val in enumerate(raw):
            if val != 0.0:
                self._raw_syn_rate[i] += abs(val)
        self.l4.observe(raw, epochs=1)
        feat = self.l4.encode(raw)
        self._hab_dirty = True

        while len(self._col_usage) < len(self.l23.neurons):
            self._col_usage.append(0.0)

        if not self.l23.neurons:
            idx = self.l23.add_column()
            self._col_usage.append(1.0)
            self.l23.train_step(feat, target_idx=idx, now_ts=now_ts)
            return {"column": idx, "born": True, "surprise": 1.0}

        # Evaluate habituated columns with BCM homeostatic usage penalty to prevent collapse
        self._rebuild_hab_cache()
        hab_feat = self._encode_hab_feat(text)
        scores = []
        for idx, n in enumerate(self.l23.neurons):
            if not n.centroid:
                continue
            sim = sum(a * b for a, b in zip(hab_feat, n.centroid))
            scores.append((sim - bcm_penalty * self._col_usage[idx], sim, idx))
        scores.sort(reverse=True)
        best_adj, best_sim, winner = scores[0] if scores else (0.0, 0.0, 0)
        surprise = max(0.0, 1.0 - best_sim)
        if surprise > surprise_threshold and len(self.l23.neurons) < max_columns:
            idx = self.l23.add_column()
            self._col_usage.append(1.0)
            self.l23.train_step(feat, target_idx=idx, now_ts=now_ts)
            return {"column": idx, "born": True, "surprise": round(surprise, 4)}

        self._col_usage[winner] = 0.95 * self._col_usage[winner] + 1.0
        self.l23.train_step(feat, target_idx=winner, now_ts=now_ts)
        return {"column": winner, "born": False, "surprise": round(surprise, 4)}

    def predict_label(self, text: str) -> Optional[str]:
        idx = self.predict(text)
        return self.col_to_label.get(idx) if idx is not None else None

    def predict_with_confidence(
        self, text: str, min_vigilance: float = 0.04
    ) -> Tuple[Optional[str], float]:
        """Self-calibrating ART vigilance OOD gate: compares familiarity against column's own baseline."""
        if not self.l23.neurons:
            return None, 0.0
        feat = self._encode_hab_feat(text)
        idx = self.l23.predict(feat)
        if idx is None:
            return None, 0.0
        gains = self.l23._cached_gains
        nz = [(i, feat[i] * gains[i]) for i in range(self.l23.input_dim) if feat[i] != 0.0]
        nv = math.sqrt(sum(v * v for _, v in nz)) or 1.0
        n = self.l23.neurons[idx]
        cent = n.centroid
        if cent and len(cent) == self.l23.input_dim:
            hab_c = [cent[i] * gains[i] for i in range(self.l23.input_dim)]
            nc = math.sqrt(sum(v * v for v in hab_c)) or 1.0
            raw_fam = sum((v / nv) * (hab_c[i] / nc) for i, v in nz)
            hab_bases = self.l23._cached_hab_baselines
            base = hab_bases[idx] if idx < len(hab_bases) else 0.1
            rel_fam = raw_fam / max(0.05, base)
        else:
            rel_fam = 0.0
        if rel_fam < min_vigilance:
            return None, round(rel_fam, 4)
        return self.col_to_label.get(idx), round(rel_fam, 4)

    def _rebuild_hab_cache(self) -> None:
        if not self._hab_dirty:
            return
        dim = self.receptors.dim
        hab = self.l23.syn_habituation
        if hab > 0.0 and self._raw_syn_seen > 0:
            gains = [
                1.0 / (1.0 + hab * 50.0 * (self._raw_syn_rate[i] / self._raw_syn_seen))
                for i in range(dim)
            ]
        else:
            gains = [1.0] * dim
        self._hab_gains = gains
        self._hab_l4_weights = [
            normalize([col[i] * gains[i] for i in range(dim)])
            for col in self.l4.weights
        ]
        self._hab_dirty = False

    def observe_unlabeled(self, texts: List[str], epochs: int = 3) -> None:
        """Learns L4 cortical features directly from raw unlabeled text."""
        vecs = [self.receptors.encode(t) for t in texts]
        self.l4.observe_batch(vecs, epochs=epochs)
        self._hab_dirty = True

    def train_step(self, text: str, target_idx: int, now_ts: Optional[float] = None) -> Dict[str, object]:
        raw = self.receptors.encode(text)
        self._raw_syn_seen += 1
        for i, val in enumerate(raw):
            if val != 0.0:
                self._raw_syn_rate[i] += abs(val)
        self.l4.observe(raw, epochs=1)
        feat = self.l4.encode(raw)
        self._hab_dirty = True
        toks = ["<s>", "<s>"] + re.findall(r"[a-z0-9']+", (text or "").lower()) + ["</s>"]
        for i in range(2, len(toks)):
            self._l5_bigram[toks[i - 1]][toks[i]] += 1
            self._l5_trigram[(toks[i - 2], toks[i - 1])][toks[i]] += 1
            self._l5_col_bigram[(target_idx, toks[i - 1])][toks[i]] += 1
        return self.l23.train_step(feat, target_idx=target_idx, now_ts=now_ts)

    def generate_rollout(self, prompt: str, max_tokens: int = 10) -> str:
        """L2/3 -> L5 Hebbian/STDP multi-step cortical rollout with M-current IOR & </s> stop."""
        col = self.predict(prompt)
        toks = ["<s>", "<s>"] + re.findall(r"[a-z0-9']+", (prompt or "").lower())
        m_fatigue: Dict[str, float] = defaultdict(float)
        generated: List[str] = []
        for _ in range(max_tokens):
            w2, w1 = toks[-2], toks[-1]
            scores: Counter = Counter()
            for w, cnt in self._l5_trigram.get((w2, w1), {}).items():
                scores[w] += 4.0 * cnt
            if col is not None:
                for w, cnt in self._l5_col_bigram.get((col, w1), {}).items():
                    scores[w] += 2.5 * cnt
            for w, cnt in self._l5_bigram.get(w1, {}).items():
                scores[w] += 1.0 * cnt
            if not scores:
                break
            next_w = max(scores.keys(), key=lambda w: scores[w] * math.exp(-1.5 * m_fatigue[w]))
            if next_w == "</s>":
                break
            generated.append(next_w)
            toks.append(next_w)
            for k in list(m_fatigue.keys()):
                m_fatigue[k] *= 0.7
            m_fatigue[next_w] += 1.0
        return " ".join(generated)

    def _encode_hab_feat(self, text: str) -> List[float]:
        self._rebuild_hab_cache()
        raw = self.receptors.encode(text)
        dim = self.receptors.dim
        gains = self._hab_gains
        nz = [(i, raw[i] * gains[i]) for i in range(dim) if raw[i] != 0.0]
        norm_raw = math.sqrt(sum(v * v for _, v in nz)) or 1.0
        nz_hab = [(i, v / norm_raw) for i, v in nz]
        l4_out = [0.0] * self.l4.n_columns
        if self._hab_l4_weights:
            for j, col in enumerate(self._hab_l4_weights):
                thr = self.l4.thresholds[j] if j < len(self.l4.thresholds) else (self.l4.local_threshold or 0.0)
                act = sum(col[i] * val for i, val in nz_hab) - thr
                if act > 0.0:
                    l4_out[j] = act
            if any(l4_out):
                l4_out = normalize(l4_out)
        if self.l4.skip_weight > 0.0:
            out = [0.0] * (dim + self.l4.n_columns)
            sw = self.l4.skip_weight
            for i, val in nz_hab:
                out[i] = sw * val
            lw = 1.0 - sw
            for j, val in enumerate(l4_out):
                if val != 0.0:
                    out[dim + j] = lw * val
            return normalize(out)
        return l4_out

    def forward(self, text: str, read_only: bool = True) -> LayerForwardResult:
        feat = self._encode_hab_feat(text) if read_only else self.l4.encode(self.receptors.encode(text))
        return self.l23.forward(feat, threshold_override=-1.0, read_only=read_only)

    def predict(self, text: str) -> Optional[int]:
        feat = self._encode_hab_feat(text)
        return self.l23.predict(feat)

    def sleep(self) -> Dict[str, int]:
        self._hab_dirty = True
        frozen_l4 = self.l4.consolidate()
        rep = self.l23.sleep()
        rep["frozen_l4_columns"] = frozen_l4
        return rep
