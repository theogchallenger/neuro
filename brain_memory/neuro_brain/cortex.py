"""
Pure-NumPy Neural Cortex (ENS-4: v5a, v5b, v5c, v6) + ColBERT IDF MaxSim.
Zero PyTorch, zero regexes, zero stopword lists, zero external LLM calls.
"""
import hashlib
import math
import os
import numpy as np


def tokenize_clean(text: str):
    """Alphanumeric tokenizer that strips possessive 's cleanly (zero regexes)."""
    s = text.lower().replace("\u2019", "'")
    out, buf = [], []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if ("a" <= ch <= "z") or ("0" <= ch <= "9"):
            buf.append(ch)
        elif ch == "'" and i + 1 < n and s[i + 1] == "s" and (
            i + 2 == n or not ("a" <= s[i + 2] <= "z" or "0" <= s[i + 2] <= "9")
        ):
            i += 1
        else:
            if buf:
                out.append("".join(buf))
                buf = []
        i += 1
    if buf:
        out.append("".join(buf))
    return out


def hash_idx(s: str, vocab: int) -> int:
    h = int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little")
    return (h % (vocab - 1)) + 1


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def tanh(x):
    return np.tanh(np.clip(x, -30.0, 30.0))


def softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def layernorm(x, w, b, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def softmax(x, axis=-1):
    z = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(np.clip(z, -40.0, 40.0))
    return e / np.sum(e, axis=axis, keepdims=True)


class CorticalColumn:
    """Single pure-NumPy encoder loaded from a quantized int8 .npz checkpoint."""

    def __init__(self, name: str, npz_path: str):
        self.name = name
        d = np.load(npz_path, allow_pickle=False)
        self.arch = str(d["arch"][0])
        self.vocab = int(d["vocab"][0])
        self.max_toks = int(d["max_toks"][0])
        self.emb = d["emb_q"].astype(np.float32) * float(d["emb_scale"][0])
        self.gw = d["gran_weights"].astype(np.float32)
        self.idf_alpha = float(d["idf_alpha"][0])
        self.idf_beta = float(d["idf_beta"][0])
        self.gate_w = d["gate_w"].astype(np.float32)[0]
        self.gate_b = float(d["gate_b"][0])
        self.ln1_w = d["ln1_w"].astype(np.float32)
        self.ln1_b = d["ln1_b"].astype(np.float32)
        self.fc1_w = d["fc1_w"].astype(np.float32)
        self.fc1_b = d["fc1_b"].astype(np.float32)
        self.fc2_w = d["fc2_w"].astype(np.float32)
        self.fc2_b = d["fc2_b"].astype(np.float32)
        self.idf_table = d["idf_table"].astype(np.float32)
        self.out_dim = int(self.fc2_w.shape[0])

        if self.arch == "bigru":
            self.ln_seq_w = d["ln_seq_w"].astype(np.float32)
            self.ln_seq_b = d["ln_seq_b"].astype(np.float32)
            self.w_ih_l0 = d["gru_weight_ih_l0"].astype(np.float32)
            self.w_hh_l0 = d["gru_weight_hh_l0"].astype(np.float32)
            self.b_ih_l0 = d["gru_bias_ih_l0"].astype(np.float32)
            self.b_hh_l0 = d["gru_bias_hh_l0"].astype(np.float32)
            self.w_ih_r0 = d["gru_weight_ih_l0_reverse"].astype(np.float32)
            self.w_hh_r0 = d["gru_weight_hh_l0_reverse"].astype(np.float32)
            self.b_ih_r0 = d["gru_bias_ih_l0_reverse"].astype(np.float32)
            self.b_hh_r0 = d["gru_bias_hh_l0_reverse"].astype(np.float32)

    def _run_gru_dir(self, x, w_ih, w_hh, b_ih, b_hh, reverse=False):
        T = x.shape[0]
        H = w_hh.shape[1]
        h = np.zeros(H, dtype=np.float32)
        out = np.zeros((T, H), dtype=np.float32)
        idxs = range(T - 1, -1, -1) if reverse else range(T)
        gi_all = x @ w_ih.T + b_ih
        for t in idxs:
            gi = gi_all[t]
            gh = h @ w_hh.T + b_hh
            r = sigmoid(gi[:H] + gh[:H])
            z = sigmoid(gi[H:2 * H] + gh[H:2 * H])
            n = tanh(gi[2 * H:] + r * gh[2 * H:])
            h = (1.0 - z) * n + z * h
            out[t] = h
        return out

    def encode(self, text: str) -> np.ndarray:
        toks = tokenize_clean(text)[:self.max_toks]
        if not toks:
            return np.zeros(self.out_dim, dtype=np.float32)
        T = len(toks)
        wi = np.zeros(T, dtype=np.int32)
        p3 = np.zeros(T, dtype=np.int32)
        p4 = np.zeros(T, dtype=np.int32)
        idfs = np.zeros(T, dtype=np.float32)
        for i, t in enumerate(toks):
            idx = hash_idx("w:" + t, self.vocab)
            wi[i] = idx
            idfs[i] = self.idf_table[idx]
            if len(t) >= 3:
                p3[i] = hash_idx("p3:" + t[:3], self.vocab)
            if len(t) >= 4:
                p4[i] = hash_idx("p4:" + t[:4], self.vocab)

        x = self.gw[0] * self.emb[wi] + self.gw[1] * self.emb[p3] + self.gw[2] * self.emb[p4]
        if self.arch == "bigru":
            fwd = self._run_gru_dir(x, self.w_ih_l0, self.w_hh_l0, self.b_ih_l0, self.b_hh_l0, False)
            bwd = self._run_gru_dir(x, self.w_ih_r0, self.w_hh_r0, self.b_ih_r0, self.b_hh_r0, True)
            h_seq = layernorm(x + np.concatenate([fwd, bwd], axis=-1), self.ln_seq_w, self.ln_seq_b)
            sal = (h_seq @ self.gate_w + self.gate_b) * 0.5
            att_w = softmax(self.idf_alpha * idfs + self.idf_beta + sal)
            pooled = (h_seq * att_w[:, None]).sum(axis=0)
        else:
            sal = (x @ self.gate_w + self.gate_b) * 0.5
            raw_w = softplus(self.idf_alpha * idfs + self.idf_beta + sal)
            pooled = (x * raw_w[:, None]).sum(axis=0) / max(float(raw_w.sum()), 1e-6)

        normed = layernorm(pooled, self.ln1_w, self.ln1_b)
        h = gelu(normed @ self.fc1_w.T + self.fc1_b)
        out = (pooled + h) @ self.fc2_w.T + self.fc2_b
        return out / max(float(np.linalg.norm(out)), 1e-8)


class NeuralCortex:
    """Unified 4-column cortex (ENS-4) + IDF-weighted ColBERT MaxSim comparator."""

    COLUMN_FILES = [
        ("v5a", "v5a_surprise_dense_reg.npz"),
        ("v5b", "v5b_surprise_hardneg_reg.npz"),
        ("v5c", "v5c_bigru_hopfield_reg.npz"),
        ("v6",  "neuro_frontier_v6.npz"),
    ]

    def __init__(self, weights_dir: str):
        self.columns = [
            CorticalColumn(name, os.path.join(weights_dir, fname))
            for name, fname in self.COLUMN_FILES
        ]
        # Primary shared embedding space (v5a) reused by BOTH MaxSim and PFC head!
        self.shared = self.columns[0]

    def encode_all(self, text: str) -> dict:
        return {col.name: col.encode(text) for col in self.columns}

    def similarity_matrix(self, q_embs: dict, mem_embs_by_col: dict) -> np.ndarray:
        """Equal 1/N mean cosine similarity across all cortical columns."""
        n = len(self.columns)
        total = None
        for col in self.columns:
            s = mem_embs_by_col[col.name] @ q_embs[col.name]
            total = s if total is None else total + s
        return total / n

    def _tok_vecs(self, text: str, max_toks: int = 36):
        toks = tokenize_clean(text)[:max_toks]
        if not toks:
            return np.zeros((0, self.shared.emb.shape[1]), dtype=np.float32), np.zeros(0, dtype=np.float32)
        vecs, idfs = [], []
        for t in toks:
            idx = hash_idx("w:" + t, self.shared.vocab)
            v = self.shared.emb[idx].copy()
            if len(t) >= 3:
                v += 0.35 * self.shared.emb[hash_idx("p3:" + t[:3], self.shared.vocab)]
            v /= max(float(np.linalg.norm(v)), 1e-8)
            vecs.append(v)
            idfs.append(float(self.shared.idf_table[idx]))
        return np.stack(vecs, axis=0), np.array(idfs, dtype=np.float32)

    def maxsim(self, q_text: str, m_text: str) -> float:
        """IDF-weighted ColBERT MaxSim using the shared v5a embedding space."""
        qv, qidf = self._tok_vecs(q_text)
        mv, _ = self._tok_vecs(m_text)
        if len(qv) == 0 or len(mv) == 0:
            return 0.0
        best_q = np.clip(np.max(qv @ mv.T, axis=1), 0.0, 1.0)
        w = np.maximum(qidf, 0.0) ** 2 + 1e-4
        w /= w.sum()
        return float(np.sum(w * best_q))
