"""
Neuro v10 Engine — Split CA3/CA1 Biological Memory Converter & Recall
---------------------------------------------------------------------
Portable, offline, local CPU, pure Python stdlib.
  - ZERO regexes
  - ZERO hardcoded stopword/pronoun/verb/nickname lists
  - ZERO external NLP parsers
  - ZERO LLM tokens
"""
import json
import math
import os
from collections import Counter, defaultdict

MODULE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_STATE_PATH = os.path.join(MODULE_DIR, "neuro_lifetime_full.json")


def tokenize_clean(text: str):
    """Alphanumeric tokenizer that strips possessive 's cleanly (ZERO regexes)."""
    s = text.lower().replace("’", "'")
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


def char_prefix_match_fast(q_tok: str, mem_toks: set, prefix_map: dict) -> float:
    """Fast prefix-bucket morphology match (no dictionary, no stemmer rules)."""
    if q_tok in mem_toks:
        return 1.0
    lq = len(q_tok)
    if lq < 3:
        return 0.0
    cands = prefix_map.get(q_tok[:3])
    if not cands:
        return 0.0
    best = 0.0
    for mt in cands:
        lm = len(mt)
        p = 0
        lim = lq if lq < lm else lm
        while p < lim and q_tok[p] == mt[p]:
            p += 1
        if p >= 4 and (p / max(lq, lm)) >= 0.50:
            if 0.88 > best:
                best = 0.88
        elif p == 3 and min(lq, lm) == 3 and max(lq, lm) <= 7 and (q_tok == mt[:3] or mt == q_tok[:3]):
            if 0.78 > best:
                best = 0.78
    return best


class NeuroEngine:
    """
    Split CA3 / CA1 memory engine backed by persistent lifetime word familiarity:
      - CA3 Ranker: DUAL text (concise observation + linked raw turn) + BM25 len norm + local DF + prefix morph
      - CA1 Gate  : concise observation energy (imp^2 + imp^3) + tiny dual corroboration + lateral margin
    """
    def __init__(self, state_path: str = DEFAULT_STATE_PATH):
        with open(state_path, encoding="utf-8") as f:
            st = json.load(f)
        self.life_df = st["df"]
        self.life_n = st["n_docs"]

        self.packets = []
        self.local_df = Counter()
        self.pref_postings = defaultdict(set)
        self.total_dual_len = 0
        self.seen_dedup = set()
        self.filtered_dupes = 0

    def life_imp(self, w: str) -> float:
        d = self.life_df.get(w, 0)
        idf = math.log((self.life_n + 1.0) / (d + 1.0)) + 0.5
        return max(0.02, min(1.5, (idf / (math.log(self.life_n + 1.0) + 0.5)) * 1.4))

    def local_imp(self, w: str) -> float:
        n = max(len(self.packets), 2)
        return math.log((n + 1.0) / (self.local_df.get(w, 0) + 1.0)) + 0.5

    def ingest_packet(self, text: str, speaker="", date_time="", raw_context="", dia_ids=None, conv_id=""):
        clean_raw = text.strip()
        if not clean_raw or not tokenize_clean(clean_raw):
            return False
        dkey = (conv_id, date_time, speaker, clean_raw.lower())
        if dkey in self.seen_dedup:
            self.filtered_dupes += 1
            return False
        self.seen_dedup.add(dkey)

        prefix = " ".join(([f"[{date_time}]"] if date_time else []) + ([f"{speaker}:"] if speaker else []))
        obs_txt = (prefix + " " + clean_raw).strip()
        dual_txt = obs_txt + (" || " + raw_context.strip() if raw_context.strip() else "")

        obs_tset = set(tokenize_clean(obs_txt))
        obs_pmap = defaultdict(list)
        for tok in obs_tset:
            if len(tok) >= 3:
                obs_pmap[tok[:3]].append(tok)

        dual_toks_list = tokenize_clean(dual_txt)
        dual_tf = Counter(dual_toks_list)
        dual_tset = set(dual_tf.keys())
        dual_pmap = defaultdict(list)
        for tok in dual_tset:
            if len(tok) >= 3:
                dual_pmap[tok[:3]].append(tok)
            self.local_df[tok] += 1

        pid = len(self.packets)
        self.total_dual_len += len(dual_toks_list)
        self.packets.append({
            "id": pid,
            "order": pid,
            "conv_id": conv_id,
            "date_time": date_time,
            "speaker": speaker,
            "text": obs_txt,
            "raw": clean_raw,
            "dia_ids": dia_ids or [],
            "obs_tset": obs_tset,
            "obs_pmap": obs_pmap,
            "dual_tset": dual_tset,
            "dual_tf": dual_tf,
            "dual_len": len(dual_toks_list),
            "dual_pmap": dual_pmap,
        })
        for p3 in dual_pmap.keys():
            self.pref_postings[p3].add(pid)
        for tok in dual_tset:
            if len(tok) < 3:
                self.pref_postings[tok].add(pid)
        return True

    def recall(self, query: str, conv_id=None, top_k=5, thresh=0.65, mode="auto"):
        qt = list(dict.fromkeys(tokenize_clean(query)))
        if not qt:
            return None, [], 0.0

        qw = {t: self.life_imp(t) for t in qt}
        qw2 = {t: v * v for t, v in qw.items()}
        qw3 = {t: v * v * v for t, v in qw.items()}
        q_lin_tot = max(sum(qw.values()), 1e-9)
        q2_tot = max(sum(qw2.values()), 1e-9)
        q3_tot = max(sum(qw3.values()), 1e-9)
        qloc = {t: self.local_imp(t) for t in qt}
        qloc_tot = max(sum(qloc.values()), 1e-9)
        avg_len = self.total_dual_len / max(len(self.packets), 1)

        cand_ids = set()
        for t in qt:
            ids = self.pref_postings.get(t[:3] if len(t) >= 3 else t)
            if ids:
                cand_ids |= ids
        if not cand_ids:
            return None, [], 0.0

        scored = []
        k1, b = 1.2, 0.35
        for pid in cand_ids:
            p = self.packets[pid]
            if conv_id is not None and p["conv_id"] != conv_id:
                continue

            dmw = {}
            for t in qt:
                s = char_prefix_match_fast(t, p["dual_tset"], p["dual_pmap"])
                if s > 0.0:
                    dmw[t] = s
            if not dmw:
                continue

            norm_f = 1.0 - b + b * (p["dual_len"] / max(avg_len, 1.0))
            bm_num = 0.0
            for t, ms in dmw.items():
                fv = p["dual_tf"].get(t, 1) * ms
                bm_num += qw[t] * ((fv * (k1 + 1.0)) / (fv + k1 * norm_f))
            r_loc = sum(qloc[t] * ms for t, ms in dmw.items()) / qloc_tot
            r_quad = sum(qw2[t] * ms for t, ms in dmw.items()) / q2_tot
            rank_score = 0.45 * (bm_num / q_lin_tot) + 0.35 * r_loc + 0.20 * r_quad

            omw = {}
            for t in qt:
                s = char_prefix_match_fast(t, p["obs_tset"], p["obs_pmap"])
                if s > 0.0:
                    omw[t] = s
            g_obs_quad = sum(qw2[t] * ms for t, ms in omw.items()) / q2_tot
            g_obs_cub = sum(qw3[t] * ms for t, ms in omw.items()) / q3_tot
            scored.append((rank_score, g_obs_quad, g_obs_cub, r_quad, p["order"], p))

        if not scored:
            return None, [], 0.0

        scored.sort(key=lambda x: x[0], reverse=True)
        best = scored[0]
        second_r = scored[1][0] if len(scored) > 1 else 0.0
        margin = max(0.0, best[0] - second_r)

        conf = 0.45 * best[1] + 0.40 * best[2] + 0.05 * best[3] + 0.12 * margin
        accepted = conf >= thresh

        if mode in ("latest", "earliest") and accepted:
            floor = best[1] * 0.90
            close = [r for r in scored if r[1] >= floor and r[1] >= 0.50]
            if close:
                close.sort(key=lambda x: x[4], reverse=(mode == "latest"))
                return [r[5] for r in close[:top_k]], [r[5] for r in close[:top_k]], conf

        top_packets = [r[5] for r in scored[:top_k]]
        return (top_packets if accepted else None), top_packets, conf
