"""
Shared PFC Cross-Interaction Checker Head (153 KB — ZERO duplicate embeddings!).
Reuses NeuralCortex.shared (v5a) token embeddings and IDF table directly.
"""
import numpy as np
from .cortex import gelu, hash_idx, layernorm, sigmoid, softmax, tokenize_clean


class SharedPFCHead:
    def __init__(self, head_npz_path: str, shared_column):
        self.shared = shared_column
        d = np.load(head_npz_path, allow_pickle=False)
        self.ip_w = d["in_proj_w"].astype(np.float32)
        self.ip_b = d["in_proj_b"].astype(np.float32)
        self.conv_w = d["conv_w"].astype(np.float32)
        self.conv_b = d["conv_b"].astype(np.float32)
        self.ln_w = d["ln_w"].astype(np.float32)
        self.ln_b = d["ln_b"].astype(np.float32)
        self.mlp0_w = d["mlp0_w"].astype(np.float32)
        self.mlp0_b = d["mlp0_b"].astype(np.float32)
        self.mlp3_w = d["mlp3_w"].astype(np.float32)
        self.mlp3_b = d["mlp3_b"].astype(np.float32)
        self.max_len = int(d["max_len"][0])

    def _encode_seq(self, text: str):
        toks = tokenize_clean(text)[:self.max_len]
        if not toks:
            return (
                np.zeros((1, 64), dtype=np.float32),
                np.zeros((1, 64), dtype=np.float32),
                np.zeros(1, dtype=np.float32),
            )
        wi = np.array([hash_idx("w:" + t, self.shared.vocab) for t in toks], dtype=np.int32)
        p3 = np.array(
            [hash_idx("p3:" + t[:3], self.shared.vocab) if len(t) >= 3 else 0 for t in toks],
            dtype=np.int32,
        )
        idf = self.shared.idf_table[wi]
        x = self.shared.emb[wi] + 0.35 * self.shared.emb[p3]
        xp = x @ self.ip_w.T + self.ip_b
        L = xp.shape[0]
        pad = np.pad(xp, ((1, 1), (0, 0)), mode="constant")
        xc = (
            pad[0:L] @ self.conv_w[:, :, 0].T
            + pad[1:L + 1] @ self.conv_w[:, :, 1].T
            + pad[2:L + 2] @ self.conv_w[:, :, 2].T
            + self.conv_b
        )
        h = layernorm(xp + gelu(xc), self.ln_w, self.ln_b)
        h_norm = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-8)
        return h_norm, h, idf

    def score_pair(self, query: str, memory_text: str) -> float:
        qn, qh, qidf = self._encode_seq(query)
        mn, mh, _ = self._encode_seq(memory_text)
        sim = qn @ mn.T
        qb = np.clip(np.max(sim, axis=1), -1.0, 1.0)
        pw = np.maximum(qidf, 0.0) ** 2 + 1e-4
        pw /= pw.sum()

        q_im = float(np.sum(pw * qb))
        q_ir = float(np.sum(pw * (1.0 - np.clip(qb, 0.0, 1.0)) ** 2))
        q_mn = float(np.mean(qb))
        q_mi = float(np.min(qb))
        m_cov = float(np.mean(np.clip(np.max(sim, axis=0), -1.0, 1.0)))
        stats = np.array([q_im, q_ir, q_mn, q_mi, m_cov], dtype=np.float32)

        att = softmax(sim * 8.0, axis=-1)
        m_pool = (att @ mh * pw[:, None]).sum(axis=0)
        q_pool = (qh * pw[:, None]).sum(axis=0)
        feat = np.concatenate([q_pool, m_pool, np.abs(q_pool - m_pool), q_pool * m_pool, stats])
        hid = gelu(feat @ self.mlp0_w.T + self.mlp0_b)
        return float(sigmoid((hid @ self.mlp3_w.T + self.mlp3_b)[0]))
