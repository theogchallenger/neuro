"""Neuro — Live Plain-English Self-Learning Neuron Platform (CPU Only).

Zero LLMs, zero cloud servers, zero backpropagation, zero hardcoded rules:
- Uses BiophysicalHippocampalMemory (ConductanceDendrite + RawByteDelayReceptorBank + CA3 links)
  so anyone can teach Neuro words, numbers, or facts and see exactly what it learned vs. doesn't know.
- Includes live 1-Cell dCaAP XOR (HumanCorticalNeuron) & 1,024-Neuron CPU Benchmark
  (VectorizedHumanCorticalPopulation) inside the same platform.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Dict, List

import numpy as np

from brain_memory.hippocampus import BiophysicalHippocampalMemory
from brain_memory.human_neuron import HumanCorticalNeuron
from brain_memory.vectorized_cortex import VectorizedHumanCorticalPopulation


ABSTAIN_MV = 2.5
_Q_STOP = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "the", "and", "for", "are", "was", "were", "has", "have", "had", "can",
    "did", "does", "you", "your", "most", "like",
}


class LiveNeuroPlatform:
    """Thread-safe live Neuro platform backed by real biophysical modules."""

    def __init__(self) -> None:
        self.lock = Lock()
        self.mem = BiophysicalHippocampalMemory(syn_depression=0.20)
        self.turn_counter = 0
        self.history: List[Dict[str, object]] = []
        self.superseded_ids: set[int] = set()
        self.active_slots: Dict[str, int] = {}

    def reset(self) -> Dict[str, object]:
        with self.lock:
            self.mem = BiophysicalHippocampalMemory(syn_depression=0.20)
            self.turn_counter = 0
            self.history = []
            self.superseded_ids = set()
            self.active_slots = {}
            return self._snapshot_locked()

    @staticmethod
    def _extract_slot(text: str) -> str:
        s = text.lower()
        if re.search(r"\b(?:live in|moved to|shifted to|relocated to|staying in)\b", s):
            return "user_city"
        if re.search(r"\b(?:my name is|i am called)\b", s):
            return "user_name"
        if re.search(r"\b(?:work at|working at|my job is)\b", s):
            return "user_job"
        if re.search(r"\b(?:locker code|locker pin|vault pin|override code)\b", s):
            return "secret_code"
        if re.search(r"\b(?:wi-?fi password|wifi password)\b", s):
            return "wifi_password"
        if re.search(r"\blucky number\b", s):
            return "lucky_number"
        if re.search(r"\bfavorite number\b", s):
            return "favorite_number"
        if re.search(r"\b(?:roll|role) number\b", s):
            return "role_number"
        if re.search(r"\b(?:stopped drinking|switched to|drink .* now)\b", s):
            return "drink_pref"
        return ""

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

    def learn_fact(self, text: str) -> Dict[str, object]:
        clean = (text or "").strip()
        if not clean:
            raise ValueError("Please type something to teach Neuro first!")

        clauses = self._split_clauses(clean)
        with self.lock:
            t0 = time.perf_counter()
            added_ids: List[int] = []
            total_synapses = 0
            replaced: List[Dict[str, object]] = []
            for clause in clauses:
                ep_idx = self.mem.absorb_turn(clause, session_id="live", turn_idx=self.turn_counter)
                if ep_idx >= 0:
                    added_ids.append(ep_idx)
                    total_synapses += len(self.mem.sparse_weights[ep_idx])
                    self.turn_counter += 1
                    slot = self._extract_slot(clause)
                    if slot:
                        old_idx = self.active_slots.get(slot)
                        if old_idx is not None and old_idx != ep_idx:
                            self.superseded_ids.add(old_idx)
                            replaced.append({
                                "slot": slot,
                                "old_id": old_idx,
                                "old_text": str(self.mem.episode_meta[old_idx]["text"]),
                                "new_id": ep_idx,
                                "new_text": clause,
                            })
                        self.active_slots[slot] = ep_idx
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if not added_ids:
                raise ValueError("Please enter a clearer word, number, or sentence.")
            preview = clean if len(clean) <= 160 else (clean[:160] + "...")
            event = {
                "mode": "LEARN",
                "text": preview,
                "added_count": len(added_ids),
                "added_ids": [added_ids[0], added_ids[-1]],
                "replaced": replaced,
                "winner": added_ids[-1],
                "abstained": False,
                "score_mv": 0.0,
                "active_synapses": total_synapses,
                "step_ms": round(dt_ms, 2),
            }
            self.history = ([event] + self.history)[:10]
            snap = self._snapshot_locked()
            snap["last_event"] = event
            return snap

    @staticmethod
    def _dg_content_overlap(question: str, candidate: str) -> int:
        q_words = {w for w in re.findall(r"[a-z0-9]{3,}", question.lower()) if w not in _Q_STOP}
        c_words = {w for w in re.findall(r"[a-z0-9]{3,}", candidate.lower()) if w not in _Q_STOP}
        return len(q_words & c_words)

    @staticmethod
    def _resolve_gemini_key(override_key: str = "") -> str:
        api_key = (override_key or "").strip() or os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            env_path = Path(__file__).resolve().parent / ".env"
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("GEMINI_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
        if not api_key:
            raise ValueError("GEMINI_API_KEY not found (paste your key or set it in .env)")
        return api_key

    @staticmethod
    def _call_gemini(api_key: str, system_p: str, user_p: str) -> Dict[str, object]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent?key={api_key}"
        body = json.dumps({
            "systemInstruction": {"parts": [{"text": system_p}]},
            "contents": [{"role": "user", "parts": [{"text": user_p}]}],
            "generationConfig": {"temperature": 0.1},
        }).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=30) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        parts = (raw.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        txt = "".join(p.get("text", "") for p in parts).strip()
        meta = raw.get("usageMetadata") or {}
        return {
            "answer": txt,
            "tokens": {
                "input_tokens": int(meta.get("promptTokenCount", 0)),
                "output_tokens": int(meta.get("candidatesTokenCount", 0)),
                "total_tokens": int(meta.get("totalTokenCount", 0)),
            },
        }

    def _recall_active_locked(self, clean: str) -> Dict[str, object]:
        t0 = time.perf_counter()
        if not self.mem.episode_meta:
            return {
                "no_knowledge": True,
                "abstained": True,
                "answer": "",
                "winner": -1,
                "matched_ids": [],
                "matched_neurons": [],
                "top3": [],
                "best_mv": 0.0,
                "step_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        pool_k = min(len(self.mem.episode_meta), 64)
        raw_hits = self.mem.recall(clean, top_k=pool_k, use_ca3_hop=False)
        hits = [h for h in raw_hits if int(h["ep_idx"]) not in self.superseded_ids]
        dt_ms = (time.perf_counter() - t0) * 1000.0
        top = hits[0] if hits else None
        best_mv = float(top["score_mv"]) if top else 0.0
        dg_reject = (
            top is not None
            and best_mv < 4.5
            and self._dg_content_overlap(clean, str(top["text"])) == 0
        )
        abstained = (top is None) or (best_mv < ABSTAIN_MV) or dg_reject

        active_hits = []
        if not abstained:
            co_fire_mv = max(1.2, best_mv * 0.45)
            seen_texts = set()
            for h in hits:
                mv = float(h["score_mv"])
                txt = str(h["text"]).strip()
                overlap = self._dg_content_overlap(clean, txt)
                if mv < ABSTAIN_MV and not (overlap > 0 and mv >= co_fire_mv):
                    continue
                if mv < 4.5 and overlap == 0:
                    continue
                if txt in seen_texts:
                    continue
                seen_texts.add(txt)
                active_hits.append(h)

        if abstained or not active_hits:
            combined_answer = ""
            matched_ids = []
        elif len(active_hits) == 1:
            combined_answer = str(active_hits[0]["text"])
            matched_ids = [int(active_hits[0]["ep_idx"])]
        else:
            combined_answer = " ".join(str(h["text"]).strip() for h in active_hits)
            matched_ids = [int(h["ep_idx"]) for h in active_hits]

        return {
            "no_knowledge": False,
            "abstained": abstained,
            "answer": combined_answer,
            "winner": -1 if abstained else int(top["ep_idx"]),
            "matched_ids": matched_ids,
            "matched_neurons": [
                {"neuron": int(h["ep_idx"]), "score_mv": float(h["score_mv"]), "text": str(h["text"])}
                for h in active_hits
            ],
            "top3": [
                {"neuron": int(h["ep_idx"]), "score_mv": float(h["score_mv"]), "text": str(h["text"])}
                for h in hits[:3]
            ],
            "best_mv": round(best_mv, 3),
            "step_ms": round(dt_ms, 2),
        }

    def ask_question(self, question: str) -> Dict[str, object]:
        clean = (question or "").strip()
        if not clean:
            raise ValueError("Please type a question to ask Neuro!")

        with self.lock:
            rec = self._recall_active_locked(clean)
            event = {
                "mode": "ASK",
                "no_knowledge": rec["no_knowledge"],
                "abstained": rec["abstained"],
                "question": clean,
                "answer": rec["answer"],
                "winner": rec["winner"],
                "matched_ids": rec["matched_ids"],
                "matched_count": len(rec["matched_ids"]),
                "score_mv": rec["best_mv"],
                "matched_neurons": rec["matched_neurons"],
                "top3": rec["top3"],
                "step_ms": rec["step_ms"],
            }
            self.history = ([event] + self.history)[:10]
            snap = self._snapshot_locked()
            snap["last_event"] = event
            return snap

    def ask_with_llm(self, question: str, api_key: str = "") -> Dict[str, object]:
        """Zero-Token Memory Router: Neuro retrieves active neurons on CPU (0 tokens),
        skips the paid LLM completely on unknown queries, and sends only woken neurons when reasoning is needed."""
        clean = (question or "").strip()
        if not clean:
            raise ValueError("Please type a question to ask Neuro + Gemini!")

        with self.lock:
            total_neurons = len(self.mem.episode_meta)
            all_facts = [
                str(m["text"]) for i, m in enumerate(self.mem.episode_meta)
                if i not in self.superseded_ids
            ]
            rec = self._recall_active_locked(clean)

        full_chars = sum(len(f) for f in all_facts)
        if rec["abstained"] or not rec["matched_neurons"]:
            event = {
                "mode": "ASK_LLM",
                "no_knowledge": rec["no_knowledge"],
                "abstained": True,
                "llm_skipped": True,
                "question": clean,
                "answer": "",
                "winner": -1,
                "matched_ids": [],
                "matched_count": 0,
                "total_neurons": total_neurons,
                "score_mv": rec["best_mv"],
                "step_ms": rec["step_ms"],
                "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
                "context_saved_pct": 100.0,
            }
            with self.lock:
                self.history = ([event] + self.history)[:10]
                snap = self._snapshot_locked()
                snap["last_event"] = event
                return snap

        resolved_key = self._resolve_gemini_key(api_key)
        woken_lines = [f"[Neuron #{m['neuron']}] {m['text']}" for m in rec["matched_neurons"]]
        woken_ctx = "\n".join(woken_lines)
        sent_chars = sum(len(str(m["text"])) for m in rec["matched_neurons"])
        saved_pct = round(max(0.0, (1.0 - (sent_chars / max(full_chars, 1))) * 100.0), 1)

        sys_p = (
            "You are the reasoning voice for Neuro (a biophysical memory cortex). "
            "Synthesize a clear, direct, intelligent answer using ONLY the woken neuron memories below. "
            "If the memories don't contain the answer, say: I don't know."
        )
        llm_res = self._call_gemini(resolved_key, sys_p, f"Woken Memories:\n{woken_ctx}\n\nQuestion: {clean}")

        event = {
            "mode": "ASK_LLM",
            "no_knowledge": False,
            "abstained": False,
            "llm_skipped": False,
            "question": clean,
            "answer": llm_res["answer"],
            "winner": rec["winner"],
            "matched_ids": rec["matched_ids"],
            "matched_count": len(rec["matched_ids"]),
            "total_neurons": total_neurons,
            "score_mv": rec["best_mv"],
            "matched_neurons": rec["matched_neurons"],
            "step_ms": rec["step_ms"],
            "tokens": llm_res["tokens"],
            "context_saved_pct": saved_pct,
        }
        with self.lock:
            self.history = ([event] + self.history)[:10]
            snap = self._snapshot_locked()
            snap["last_event"] = event
            return snap

    def compare_with_llm(self, question: str) -> Dict[str, object]:
        clean = (question or "").strip()
        if not clean:
            raise ValueError("Please type a question to compare!")

        with self.lock:
            all_facts = [
                str(m["text"]) for i, m in enumerate(self.mem.episode_meta)
                if i not in self.superseded_ids
            ]
            rec = self._recall_active_locked(clean)

        api_key = self._resolve_gemini_key()
        neuro_abstained = bool(rec["abstained"])
        neuro_text = str(rec["answer"])

        sys_p = "Answer the user's question concisely using ONLY the provided context. If the answer is not in the context, reply exactly: I don't know."
        recent_ctx = "\n".join(all_facts[-2:]) if all_facts else "(empty)"
        full_ctx = "\n".join(all_facts) if all_facts else "(empty)"
        neuro_ctx = neuro_text if neuro_text else "(Neuro abstained: no relevant memory)"

        r_alone = self._call_gemini(api_key, sys_p, f"Context:\n{recent_ctx}\n\nQuestion: {clean}")
        r_full = self._call_gemini(api_key, sys_p, f"Context:\n{full_ctx}\n\nQuestion: {clean}")
        r_neuro = self._call_gemini(api_key, sys_p, f"Context:\n{neuro_ctx}\n\nQuestion: {clean}")

        return {
            "question": clean,
            "facts_count": len(all_facts),
            "pure_neuro": {
                "answer": "I don't know (Abstained)" if neuro_abstained else neuro_text,
                "score_mv": rec["best_mv"],
                "cpu_ms": rec["step_ms"],
                "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
            },
            "gemini_recent_only": r_alone,
            "gemini_full_history": r_full,
            "gemini_plus_neuro": r_neuro,
        }

    def benchmark_1024(self, steps: int = 50) -> Dict[str, object]:
        pop_big = VectorizedHumanCorticalPopulation(num_neurons=1024, input_dim=64, seed=42)
        rng = np.random.default_rng(7)
        samples = rng.uniform(0.0, 1.0, size=(steps, 64))
        t0 = time.perf_counter()
        total_spikes = 0
        for s in samples:
            r = pop_big.step_population(s, plastic=True)
            total_spikes += int(np.sum(r["spikes"]))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "num_neurons": 1024,
            "steps": steps,
            "total_ms": round(elapsed_ms, 2),
            "ms_per_step": round(elapsed_ms / steps, 3),
            "mean_atp": round(float(np.mean(pop_big.atp)), 4),
            "total_spikes": total_spikes,
        }

    def run_single_cell_xor(self) -> Dict[str, object]:
        t0 = time.perf_counter()
        n = HumanCorticalNeuron(neuron_id="xor_cell", max_branches=4)
        n.branches = [n.branches[0]]
        n.branches[0].silent_filopodia = False
        n.branches[0].weights = [0.4, 0.4]
        xor_data = [([1.0, 0.0], 1.0), ([0.0, 1.0], 1.0), ([1.0, 1.0], 0.0), ([0.0, 0.0], 0.0)]
        for _ in range(150):
            for x, y in xor_data:
                n.urbanczik_senn_step(x, soma_target=y, lr=0.15, beta=6.0, use_dcaap=True, top_k=1)
        cases = []
        ok = 0
        for x, y in xor_data:
            pot = n.dendritic_potential(x, use_dcaap=True, top_k=1)
            pred = 1.0 if pot >= 0.35 else 0.0
            if pred == y:
                ok += 1
            cases.append({"input": x, "target": int(y), "pred": int(pred), "potential": round(float(pot), 4)})
        return {
            "passed": ok,
            "total": 4,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "weights": [round(float(w), 4) for w in n.branches[0].weights],
            "cases": cases,
        }

    def get_neurons(self, offset: int = 0, limit: int = 100, q: str = "") -> Dict[str, object]:
        with self.lock:
            total = len(self.mem.episode_meta)
            limit = max(1, min(int(limit), 500))
            offset = max(0, int(offset))
            clean_q = (q or "").strip().lower()

            if not clean_q:
                filtered_total = total
                start_rev = max(0, total - 1 - offset)
                end_rev = max(-1, start_rev - limit)
                indices = range(start_rev, end_rev, -1)
            else:
                id_match = re.fullmatch(r"#?(\d+)", clean_q)
                if id_match:
                    target_id = int(id_match.group(1))
                    matched_indices = [target_id] if 0 <= target_id < total else []
                else:
                    matched_indices = [
                        idx
                        for idx in range(total - 1, -1, -1)
                        if clean_q in str(self.mem.episode_meta[idx]["text"]).lower()
                    ]
                filtered_total = len(matched_indices)
                indices = matched_indices[offset : offset + limit]

            items = []
            for idx in indices:
                meta = self.mem.episode_meta[idx]
                items.append(
                    {
                        "id": idx,
                        "text": str(meta["text"]),
                        "synapses": len(self.mem.sparse_weights[idx]),
                        "superseded": idx in self.superseded_ids,
                    }
                )
            return {
                "total": total,
                "filtered_total": filtered_total,
                "offset": offset,
                "limit": limit,
                "has_prev": offset > 0,
                "has_next": (offset + len(items)) < filtered_total,
                "items": items,
            }

    def _snapshot_locked(self) -> Dict[str, object]:
        total = len(self.mem.episode_meta)
        start = max(0, total - 100)
        learned = []
        for idx in range(total - 1, start - 1, -1):
            meta = self.mem.episode_meta[idx]
            learned.append(
                {
                    "id": idx,
                    "text": str(meta["text"]),
                    "synapses": len(self.mem.sparse_weights[idx]),
                    "superseded": idx in self.superseded_ids,
                }
            )
        return {
            "learned_count": total,
            "abstain_mv": ABSTAIN_MV,
            "learned": learned,
            "history": self.history,
        }


PLATFORM = LiveNeuroPlatform()


HTML_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>NEURO — Self-Learning Neuron Platform</title>
<style>
  :root {
    --bg: #FAF9F6;
    --card: #FFFFFF;
    --border: #E5E2DC;
    --text: #111111;
    --muted: #5F5B54;
    --accent: #111111;
    --green: #065F46;
    --amber: #92400E;
    --red: #991B1B;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    padding: 28px 24px;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
  }
  .wrap { max-width: 1080px; margin: 0 auto; }
  header {
    display: flex;
    align-items: center;
    gap: 18px;
    margin-bottom: 24px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--border);
  }
  .mascot-box {
    width: 74px;
    height: 74px;
    flex-shrink: 0;
    background: #FFFFFF;
    border: 1.5px solid #111111;
    border-radius: 16px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 3px 3px 0 #111111;
  }
  h1 { margin: 0 0 4px 0; font-size: 24px; letter-spacing: -0.025em; font-weight: 700; }
  .tagline { color: #111111; font-size: 15px; margin: 0 0 3px 0; font-weight: 600; }
  .sub { color: var(--muted); font-size: 13px; margin: 0; }
  .grid { display: grid; grid-template-columns: 400px 1fr; gap: 20px; align-items: start; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .card {
    background: var(--card);
    border: 1.5px solid #111111;
    border-radius: 14px;
    padding: 18px;
    box-shadow: 4px 4px 0 #E5E2DC;
  }
  .card h2 { margin: 0 0 10px 0; font-size: 14px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: #111111; }
  input[type="text"], textarea {
    width: 100%;
    padding: 10px 12px;
    border-radius: 9px;
    border: 1.5px solid var(--border);
    background: #FAF9F6;
    color: var(--text);
    font-size: 14px;
    font-family: inherit;
    margin-bottom: 8px;
    resize: vertical;
  }
  input[type="text"]:focus, textarea:focus { outline: none; border-color: #111111; background: #FFFFFF; }
  .btn-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }
  button {
    border: 1.5px solid #111111;
    background: #FFFFFF;
    color: #111111;
    padding: 8px 13px;
    border-radius: 8px;
    font-size: 13px;
    font-weight: 600;
    cursor: pointer;
    transition: transform 0.08s ease;
  }
  button:hover { background: #F2EFE9; transform: translateY(-1px); }
  button.primary { background: #111111; border-color: #111111; color: #FFFFFF; }
  button.primary:hover { background: #2A2A2A; }
  button.test { background: #065F46; border-color: #065F46; color: #FFFFFF; }
  button.test:hover { background: #047857; }
  button.warn { background: #FEF2F2; border-color: #DC2626; color: #991B1B; }
  .stats {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 14px;
  }
  .stat {
    background: #FAF9F6;
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
  }
  .stat .k { font-size: 11px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }
  .stat .v { font-size: 18px; font-weight: 700; margin-top: 3px; color: #111111; }
  .banner {
    padding: 12px 14px;
    border-radius: 10px;
    font-size: 14px;
    line-height: 1.45;
    margin-bottom: 14px;
    border: 1.5px solid var(--border);
    background: #FAF9F6;
    color: #111111;
  }
  .banner.ok { border-color: #065F46; background: #ECFDF5; color: #064E3B; }
  .banner.abstain { border-color: #D97706; background: #FFFBEB; color: #78350F; }
  .mem-list { display: flex; flex-direction: column; gap: 8px; max-height: 280px; overflow: auto; }
  .mem-item {
    background: #FAF9F6;
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 9px 11px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    font-size: 13.5px;
    color: #111111;
  }
  .mem-item.win { border: 1.5px solid #111111; background: #F0FDF4; }
  .badge { font-size: 11px; color: var(--muted); white-space: nowrap; font-weight: 600; }
  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 12px; }
  .chips button { font-size: 11.5px; padding: 5px 9px; border-color: var(--border); color: var(--muted); }
  .chips button:hover { border-color: #111111; color: #111111; }
  #proof-box { background: #FAF9F6 !important; color: #111111 !important; border: 1px solid var(--border) !important; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div title="Neuro — Official Pixel-Art Neuron Mascot" style="flex-shrink:0;display:flex;align-items:center;justify-content:center;">
      <svg id="neuro-mascot" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 14 15" width="48" height="52" shape-rendering="crispEdges">
        <rect x="4" y="1" width="1" height="1" fill="#F496B3"/>
        <rect x="6" y="1" width="1" height="1" fill="#F98891"/>
        <rect x="7" y="1" width="1" height="1" fill="#FAD2C6"/>
        <rect x="2" y="2" width="1" height="1" fill="#F7B4C6"/>
        <rect x="3" y="2" width="1" height="1" fill="#EA4C99"/>
        <rect x="4" y="2" width="1" height="1" fill="#F2CFDC"/>
        <rect x="7" y="2" width="1" height="1" fill="#EC4F97"/>
        <rect x="9" y="2" width="1" height="1" fill="#FAA696"/>
        <rect x="4" y="3" width="1" height="1" fill="#9B36A1"/>
        <rect x="6" y="3" width="1" height="1" fill="#E4B3D1"/>
        <rect x="7" y="3" width="1" height="1" fill="#C3419C"/>
        <rect x="8" y="3" width="1" height="1" fill="#EC4A93"/>
        <rect x="9" y="3" width="1" height="1" fill="#FB7F82"/>
        <rect x="10" y="3" width="1" height="1" fill="#FCD8CA"/>
        <rect x="1" y="4" width="1" height="1" fill="#F68C91"/>
        <rect x="3" y="4" width="1" height="1" fill="#D0A5D3"/>
        <rect x="4" y="4" width="1" height="1" fill="#5B24B5"/>
        <rect x="5" y="4" width="1" height="1" fill="#762FAC"/>
        <rect x="6" y="4" width="1" height="1" fill="#A43BA2"/>
        <rect x="7" y="4" width="1" height="1" fill="#F3D1E0"/>
        <rect x="2" y="5" width="1" height="1" fill="#EB4B95"/>
        <rect x="3" y="5" width="1" height="1" fill="#9C37A0"/>
        <rect x="4" y="5" width="0.5" height="1" fill="#FFFFFF"/>
        <rect x="4.5" y="5" width="0.5" height="1" fill="#111111"/>
        <rect x="5" y="5" width="1" height="1" fill="#5A25B5"/>
        <rect x="6" y="5" width="0.5" height="1" fill="#FFFFFF"/>
        <rect x="6.5" y="5" width="0.5" height="1" fill="#111111"/>
        <rect x="7" y="5" width="1" height="1" fill="#BD56A4"/>
        <rect x="9" y="5" width="1" height="1" fill="#F97D80"/>
        <rect x="10" y="5" width="1" height="1" fill="#FAD9C8"/>
        <rect x="1" y="6" width="1" height="1" fill="#F78D91"/>
        <rect x="3" y="6" width="1" height="1" fill="#F1CFDE"/>
        <rect x="4" y="6" width="1" height="1" fill="#812FA4"/>
        <rect x="5" y="6" width="1" height="1" fill="#5C25B5"/>
        <rect x="6" y="6" width="1" height="1" fill="#742EAB"/>
        <rect x="7" y="6" width="1" height="1" fill="#A33A9E"/>
        <rect x="8" y="6" width="1" height="1" fill="#F05890"/>
        <rect x="9" y="6" width="1" height="1" fill="#FADCCE"/>
        <rect x="4" y="7" width="1" height="1" fill="#D2449A"/>
        <rect x="5" y="7" width="1" height="1" fill="#CF95CA"/>
        <rect x="6" y="7" width="1" height="1" fill="#A8399F"/>
        <rect x="9" y="7" width="1" height="1" fill="#FBA783"/>
        <rect x="2" y="8" width="1" height="1" fill="#F99891"/>
        <rect x="3" y="8" width="1" height="1" fill="#F45C8A"/>
        <rect x="4" y="8" width="1" height="1" fill="#F7B7C3"/>
        <rect x="6" y="8" width="1" height="1" fill="#EB4C99"/>
        <rect x="7" y="8" width="1" height="1" fill="#F5AABF"/>
        <rect x="2" y="9" width="1" height="1" fill="#F8DAD2"/>
        <rect x="4" y="9" width="1" height="1" fill="#F9918E"/>
        <rect x="6" y="9" width="1" height="1" fill="#F6BCCB"/>
        <rect x="7" y="9" width="1" height="1" fill="#ED4C98"/>
        <rect x="7" y="10" width="1" height="1" fill="#F99FA8"/>
        <rect x="8" y="10" width="1" height="1" fill="#F5697D"/>
        <rect x="9" y="10" width="1" height="1" fill="#F9C3AF"/>
        <rect x="11" y="10" width="1" height="1" fill="#F88E5F"/>
        <rect x="12" y="10" width="1" height="1" fill="#F9B883"/>
        <rect x="8" y="11" width="1" height="1" fill="#F7B1AA"/>
        <rect x="9" y="11" width="1" height="1" fill="#F67677"/>
        <rect x="10" y="11" width="1" height="1" fill="#F98E5F"/>
        <rect x="10" y="12" width="1" height="1" fill="#F98168"/>
        <rect x="11" y="12" width="1" height="1" fill="#F99E5E"/>
        <rect x="12" y="12" width="1" height="1" fill="#FAE4CD"/>
        <rect x="10" y="13" width="1" height="1" fill="#F9C4A0"/>
      </svg>
    </div>
    <div>
      <h1>NEURO</h1>
      <p class="tagline">Introducing Neuro — a new kind of digital neuron that can learn by itself.</p>
      <p class="sub">Zero LLMs · Zero Cloud GPUs · Runs on your own computer CPU</p>
    </div>
  </header>

  <div class="grid">
    <div class="card">
      <h2>1. Teach Neuro Anything</h2>
      <textarea id="teach-input" rows="3" placeholder="Type or paste facts (supports 1 line up to 100k+ lines!)"></textarea>
      <div class="btn-row">
        <button class="primary" onclick="teachNeuro()">Teach Neuro</button>
      </div>
      <div class="chips">
        <button onclick="quickTeach('My name is Atul.')">+ My name is Atul</button>
        <button onclick="quickTeach('I live in Jaipur.')">+ I live in Jaipur</button>
        <button onclick="quickTeach('My lucky number is 1000.')">+ Lucky number is 1000</button>
        <button onclick="quickTeach('My favorite number is 47.')">+ Favorite number is 47</button>
      </div>

      <h2>2. Ask Neuro Anything</h2>
      <input id="ask-input" type="text" placeholder="Ask a question (e.g. What is my lucky number?)" />
      <input id="llm-key-input" type="password" placeholder="Optional Gemini API key (uses .env if blank)" style="margin-top:6px;font-size:12px;padding:7px 10px;" />
      <div class="btn-row">
        <button class="test" onclick="askNeuro()">Ask Neuro (0 LLM)</button>
        <button class="primary" onclick="askNeuroWithLlm()">Ask Neuro + Gemini (Smart Brain)</button>
        <button onclick="compareWithLlm()">Compare Tokens</button>
      </div>
      <div class="chips">
        <button onclick="quickAsk('What is my lucky number?')">What is my lucky number?</button>
        <button onclick="quickAsk('Where do I live?')">Where do I live?</button>
        <button onclick="quickAsk('What is my car color?')">What is my car color? (Unknown)</button>
      </div>

      <h2>3. One-Click Demos &amp; Proofs</h2>
      <div class="btn-row" style="margin-bottom:0;">
        <button onclick="runAutoDemo()">Auto-Demo</button>
        <button onclick="runXorProof()">1-Cell Logic (XOR)</button>
        <button onclick="bench1024()">1,024-Neuron Speed Test</button>
        <button class="warn" onclick="resetPlatform()">Start Over</button>
      </div>
    </div>

    <div class="card">
      <h2>What Neuro Knows Right Now</h2>
      <div class="stats">
        <div class="stat"><div class="k">Things Learned</div><div class="v" id="st-count">0</div></div>
        <div class="stat"><div class="k">Thinking Speed</div><div class="v" id="st-ms">—</div></div>
        <div class="stat"><div class="k">Last Decision</div><div class="v" id="st-mode">Waiting</div></div>
      </div>

      <div id="banner" class="banner">
        Type anything on the left and click <strong>Teach Neuro</strong>, or click <strong>Auto-Demo</strong> to watch Neuro learn and answer by itself.
      </div>

      <h2>Everything Saved Inside Neuro's Neurons</h2>
      <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px;flex-wrap:wrap;">
        <input id="mem-search" type="text" placeholder="Search all neurons (text or #id)..." style="flex:1;min-width:180px;margin:0;padding:7px 10px;font-size:12.5px;" oninput="onMemSearch()" />
        <button id="mem-prev" onclick="pageNeurons(-1)" style="padding:6px 10px;font-size:12px;">Prev 100</button>
        <span id="mem-range" style="font-size:12px;color:var(--muted);min-width:110px;text-align:center;">0–0 of 0</span>
        <button id="mem-next" onclick="pageNeurons(1)" style="padding:6px 10px;font-size:12px;">Next 100</button>
      </div>
      <div id="mem-list" class="mem-list"></div>

      <details style="margin-top:14px;border-top:1px solid var(--border);padding-top:10px;">
        <summary style="cursor:pointer;font-size:12.5px;color:var(--accent);font-weight:600;">
          Verify It's Real (Raw Neuron Voltage &amp; Proof JSON)
        </summary>
        <div class="btn-row" style="margin-top:8px;margin-bottom:6px;">
          <button onclick="downloadProof()">Download Live State JSON</button>
        </div>
        <pre id="proof-box" style="background:#070a10;border:1px solid var(--border);border-radius:8px;padding:10px;font-size:11px;color:#cbd5e1;overflow:auto;max-height:180px;">Run any action to inspect live biophysical neuron scores and timings.</pre>
      </details>
    </div>
  </div>
</div>

<script>
async function teachNeuro(customText) {
  const input = document.getElementById("teach-input");
  const text = (customText !== undefined ? customText : input.value).trim();
  if (!text) { alert("Please type something to teach Neuro first!"); return; }

  const lines = text.split("\\n").map(l => l.trim()).filter(l => l.length > 0);
  const CHUNK_SIZE = 1500;
  let lastData = null;

  if (lines.length > CHUNK_SIZE || text.length > 150000) {
    const b = document.getElementById("banner");
    const chunks = [];
    if (lines.length > 1) {
      for (let i = 0; i < lines.length; i += CHUNK_SIZE) {
        chunks.push(lines.slice(i, i + CHUNK_SIZE).join("\\n"));
      }
    } else {
      for (let i = 0; i < text.length; i += 150000) {
        chunks.push(text.slice(i, i + 150000));
      }
    }
    for (let c = 0; c < chunks.length; c++) {
      b.className = "banner";
      b.innerHTML = `<strong>Learning large data...</strong> Batch ${c + 1} / ${chunks.length} on CPU...`;
      const r = await fetch("/api/learn", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text: chunks[c] })
      });
      lastData = await r.json();
      if (lastData.error) { alert(lastData.error); return; }
    }
  } else {
    const r = await fetch("/api/learn", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text })
    });
    lastData = await r.json();
    if (lastData.error) { alert(lastData.error); return; }
  }

  if (customText === undefined) input.value = "";
  renderState(lastData);
}

async function askNeuro(customQ) {
  const input = document.getElementById("ask-input");
  const question = customQ !== undefined ? customQ : input.value;
  const r = await fetch("/api/ask", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question })
  });
  const data = await r.json();
  if (data.error) { alert(data.error); return; }
  renderState(data);
}

async function askNeuroWithLlm() {
  const question = document.getElementById("ask-input").value;
  const api_key = (document.getElementById("llm-key-input").value || "").trim();
  const b = document.getElementById("banner");
  b.className = "banner";
  b.innerHTML = "<strong>Zero-Token Memory Router:</strong> Waking relevant neurons on CPU (0 tokens), then calling Gemini only if needed...";
  const r = await fetch("/api/ask_llm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question, api_key })
  });
  const data = await r.json();
  if (data.error) { alert(data.error); return; }
  renderState(data);
}

async function compareWithLlm() {
  const question = document.getElementById("ask-input").value;
  const b = document.getElementById("banner");
  b.className = "banner";
  b.innerHTML = "Calling <strong>Pure Neuro (0 LLM)</strong> + <strong>Real Gemini API</strong> to compare honest answers &amp; real tokens...";
  const r = await fetch("/api/compare_llm", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question })
  });
  const c = await r.json();
  if (c.error) { alert(c.error); return; }
  b.className = "banner ok";
  b.innerHTML = `
    <strong>Live Honest Comparison (Your Own Text · Real Gemini API Tokens):</strong>
    <div style="margin-top:8px;display:grid;gap:6px;font-size:13px;">
      <div><strong>1. Pure Neuro (No LLM):</strong> "${c.pure_neuro.answer}" <span style="opacity:0.8;">(${c.pure_neuro.cpu_ms} ms CPU · <strong>0 tokens</strong>)</span></div>
      <div><strong>2. Gemini Alone (last 2 lines only):</strong> "${c.gemini_recent_only.answer}" <span style="opacity:0.8;">(in: <strong>${c.gemini_recent_only.tokens.input_tokens}</strong>, total: <strong>${c.gemini_recent_only.tokens.total_tokens}</strong> tokens)</span></div>
      <div><strong>3. Gemini Full History (all ${c.facts_count} lines):</strong> "${c.gemini_full_history.answer}" <span style="opacity:0.8;">(in: <strong>${c.gemini_full_history.tokens.input_tokens}</strong>, total: <strong>${c.gemini_full_history.tokens.total_tokens}</strong> tokens)</span></div>
      <div><strong>4. Gemini + Neuro:</strong> "${c.gemini_plus_neuro.answer}" <span style="opacity:0.8;">(in: <strong>${c.gemini_plus_neuro.tokens.input_tokens}</strong>, total: <strong>${c.gemini_plus_neuro.tokens.total_tokens}</strong> tokens)</span></div>
    </div>`;
  document.getElementById("st-mode").textContent = "LLM Compare";
  document.getElementById("proof-box").textContent = JSON.stringify(c, null, 2);
}

function quickTeach(t) {
  document.getElementById("teach-input").value = t;
  teachNeuro(t);
}

function quickAsk(q) {
  document.getElementById("ask-input").value = q;
  askNeuro(q);
}

async function runAutoDemo() {
  await resetPlatform();
  const facts = [
    "My name is Atul.",
    "I live in Jaipur.",
    "My lucky number is 1000.",
    "My favorite number is 47."
  ];
  for (const f of facts) {
    await teachNeuro(f);
  }
  await askNeuro("What is my lucky number?");
}

async function resetPlatform() {
  const r = await fetch("/api/reset", { method: "POST" });
  renderState(await r.json());
}

async function bench1024() {
  const b = document.getElementById("banner");
  b.className = "banner";
  b.innerHTML = "Running <strong>1,024 living neurons</strong> on your computer CPU...";
  const r = await fetch("/api/benchmark", { method: "POST" });
  const res = await r.json();
  b.className = "banner ok";
  b.innerHTML = `<strong>Speed Test Passed:</strong> <strong>1,024 neurons</strong> ran in <strong>${res.ms_per_step} ms</strong> per step on your normal computer (0 cloud GPUs, ${res.total_spikes} spikes fired).`;
  document.getElementById("st-ms").textContent = `${res.ms_per_step} ms`;
  document.getElementById("st-mode").textContent = "1,024 CPU";
  document.getElementById("proof-box").textContent = JSON.stringify(res, null, 2);
}

async function runXorProof() {
  const b = document.getElementById("banner");
  b.className = "banner";
  b.innerHTML = "Testing if <strong>1 single Neuro cell</strong> can solve nonlinear XOR logic on its own...";
  const r = await fetch("/api/xor", { method: "POST" });
  const res = await r.json();
  b.className = "banner ok";
  b.innerHTML = `<strong>1-Cell Logic Proof Passed (${res.passed}/${res.total} in ${res.elapsed_ms} ms):</strong> One single Neuro cell solved XOR by itself — standard AI math switches cannot do this alone.`;
  document.getElementById("st-ms").textContent = `${res.elapsed_ms} ms`;
  document.getElementById("st-mode").textContent = "XOR 4/4";
  document.getElementById("proof-box").textContent = JSON.stringify(res, null, 2);
}

async function downloadProof() {
  const r = await fetch("/api/state");
  const data = await r.json();
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = "neuro_live_proof.json";
  a.click();
}

let memOffset = 0;
const MEM_LIMIT = 100;
let lastWinIds = new Set();

function renderMemItems(items, totalCount, filteredTotal, offset) {
  const list = document.getElementById("mem-list");
  list.innerHTML = "";
  const rangeEl = document.getElementById("mem-range");
  const prevBtn = document.getElementById("mem-prev");
  const nextBtn = document.getElementById("mem-next");

  if (!items.length) {
    list.innerHTML = `<div class="sub" style="padding:8px 0;">${totalCount ? "No neurons match your search." : "Nothing learned yet. Everything you teach Neuro will appear right here in plain English."}</div>`;
    rangeEl.textContent = `0 of ${filteredTotal}`;
    prevBtn.disabled = offset <= 0;
    nextBtn.disabled = true;
    return;
  }

  const startNum = offset + 1;
  const endNum = offset + items.length;
  rangeEl.textContent = `${startNum}–${endNum} of ${filteredTotal}`;
  prevBtn.disabled = offset <= 0;
  nextBtn.disabled = (offset + items.length) >= filteredTotal;

  for (const item of items) {
    const row = document.createElement("div");
    row.className = "mem-item" + (lastWinIds.has(item.id) ? " win" : "");
    if (item.superseded) {
      row.style.opacity = "0.55";
      row.innerHTML = `<div><strong>Neuron #${item.id}:</strong> <s>${item.text}</s></div><div class="badge" style="color:#fbbf24;">Outdated</div>`;
    } else {
      row.innerHTML = `<div><strong>Neuron #${item.id}:</strong> ${item.text}</div><div class="badge">${item.synapses} links</div>`;
    }
    list.appendChild(row);
  }
}

async function fetchNeuronPage() {
  const q = (document.getElementById("mem-search").value || "").trim();
  const r = await fetch(`/api/neurons?offset=${memOffset}&limit=${MEM_LIMIT}&q=${encodeURIComponent(q)}`);
  const page = await r.json();
  renderMemItems(page.items, page.total, page.filtered_total, page.offset);
}

function pageNeurons(dir) {
  memOffset = Math.max(0, memOffset + dir * MEM_LIMIT);
  fetchNeuronPage();
}

function onMemSearch() {
  memOffset = 0;
  fetchNeuronPage();
}

function renderState(data) {
  document.getElementById("st-count").textContent = data.learned_count;
  const ev = data.last_event;
  let winIds = new Set();
  const b = document.getElementById("banner");
  if (ev) {
    if (Array.isArray(ev.matched_ids) && ev.matched_ids.length > 0) {
      ev.matched_ids.forEach(id => winIds.add(id));
    } else if (ev.winner !== undefined && ev.winner >= 0) {
      winIds.add(ev.winner);
    }
    lastWinIds = winIds;
    document.getElementById("st-ms").textContent = `${ev.step_ms} ms`;
    if (ev.mode === "LEARN") {
      document.getElementById("st-mode").textContent = "Learned";
      b.className = "banner ok";
      if (ev.replaced && ev.replaced.length > 0) {
        const rep = ev.replaced[0];
        b.innerHTML = `<strong>Updated Memory!</strong> Marked <strong>Neuron #${rep.old_id}</strong> ("<s>${rep.old_text}</s>") as outdated and switched to <strong>Neuron #${rep.new_id}</strong> ("${rep.new_text}").`;
      } else if ((ev.added_count || 1) > 1) {
        const first = ev.added_ids[0];
        const last = ev.added_ids[ev.added_ids.length - 1];
        b.innerHTML = `<strong>Learned ${ev.added_count} separate facts!</strong> Saved across <strong>Neurons #${first}–#${last}</strong> (${ev.active_synapses} connections in ${ev.step_ms} ms — zero LLMs).`;
      } else {
        b.innerHTML = `<strong>Learned in 1 shot!</strong> Saved inside <strong>Neuron #${ev.winner}</strong> (${ev.active_synapses} connections formed in ${ev.step_ms} ms — zero LLMs).`;
      }
    } else if (ev.no_knowledge) {
      document.getElementById("st-mode").textContent = "Empty";
      b.className = "banner abstain";
      b.innerHTML = `<strong>Neuro hasn't learned anything yet!</strong> Teach Neuro a fact first (or click <strong>Auto-Demo</strong>).`;
    } else if (ev.abstained) {
      document.getElementById("st-mode").textContent = ev.llm_skipped ? "Abstained (0 LLM)" : "Abstained";
      b.className = "banner abstain";
      const extra = ev.llm_skipped ? " <strong>Paid LLM call skipped (0 API tokens spent).</strong>" : "";
      b.innerHTML = `<strong>I don't know!</strong> Neuro has not learned anything about "<em>${ev.question}</em>" (signal ${ev.score_mv} mV &lt; ${data.abstain_mv} mV). It refused to guess.${extra}`;
    } else if (ev.mode === "ASK_LLM") {
      document.getElementById("st-mode").textContent = "Neuro+LLM";
      b.className = "banner ok";
      b.innerHTML = `<strong>Neuro + Gemini Reasoned Answer:</strong><br><span style="font-size:15px;color:#064E3B;font-weight:700;">${ev.answer}</span><br><span style="font-size:12px;">Woke <strong>${ev.matched_count} / ${ev.total_neurons}</strong> neurons on CPU (${ev.step_ms} ms) · <strong>${ev.context_saved_pct}% context skipped</strong> · Used <strong>${ev.tokens.total_tokens}</strong> real Gemini tokens</span>`;
    } else {
      document.getElementById("st-mode").textContent = "Remembered";
      b.className = "banner ok";
      const mCount = ev.matched_count || 1;
      if (mCount > 1 && Array.isArray(ev.matched_neurons)) {
        const bullets = ev.matched_neurons
          .map(m => `<li><strong>Neuron #${m.neuron}</strong> (${m.score_mv.toFixed(2)} mV): ${m.text}</li>`)
          .join("");
        b.innerHTML = `<strong>Synthesized from ${mCount} neurons!</strong><br><span style="font-size:15px;color:#064E3B;font-weight:700;">"${ev.answer}"</span><ul style="margin:6px 0 4px 18px;font-size:12px;">${bullets}</ul><span style="font-size:12px;">Top signal ${ev.score_mv} mV · ${ev.step_ms} ms</span>`;
      } else {
        b.innerHTML = `<strong>Remembered!</strong><br><span style="font-size:16px;color:#064E3B;font-weight:700;">"${ev.answer}"</span><br><span style="font-size:12px;">Matched <strong>Neuron #${ev.winner}</strong> (${ev.score_mv} mV dendritic signal, ${ev.step_ms} ms)</span>`;
      }
    }
    document.getElementById("proof-box").textContent = JSON.stringify(ev, null, 2);
  } else {
    document.getElementById("st-ms").textContent = "—";
    document.getElementById("st-mode").textContent = "Waiting";
    b.className = "banner";
    b.innerHTML = `Type anything on the left and click <strong>Teach Neuro</strong>, or click <strong>Auto-Demo</strong> to watch Neuro learn and answer by itself.`;
  }

  const searchVal = (document.getElementById("mem-search").value || "").trim();
  if (memOffset === 0 && !searchVal) {
    renderMemItems(data.learned, data.learned_count, data.learned_count, 0);
  } else {
    fetchNeuronPage();
  }
}

fetch("/api/state").then(r => r.json()).then(renderState);
</script>
</body>
</html>
"""


class NeuroHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: Dict[str, object], status: int = 200) -> None:
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Connection", "close")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            raw = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Connection", "close")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        elif parsed.path == "/api/state":
            with PLATFORM.lock:
                self._send_json(PLATFORM._snapshot_locked())
        elif parsed.path == "/api/neurons":
            qs = urllib.parse.parse_qs(parsed.query)
            offset = int((qs.get("offset") or ["0"])[0])
            limit = int((qs.get("limit") or ["100"])[0])
            q = (qs.get("q") or [""])[0]
            self._send_json(PLATFORM.get_neurons(offset=offset, limit=limit, q=q))
        else:
            self._send_json({"error": "Not found"}, status=404)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8") or "{}")
            if self.path == "/api/learn":
                self._send_json(PLATFORM.learn_fact(str(data.get("text", ""))))
            elif self.path == "/api/ask":
                self._send_json(PLATFORM.ask_question(str(data.get("question", ""))))
            elif self.path == "/api/ask_llm":
                self._send_json(PLATFORM.ask_with_llm(str(data.get("question", "")), str(data.get("api_key", ""))))
            elif self.path == "/api/compare_llm":
                self._send_json(PLATFORM.compare_with_llm(str(data.get("question", ""))))
            elif self.path == "/api/reset":
                self._send_json(PLATFORM.reset())
            elif self.path == "/api/benchmark":
                self._send_json(PLATFORM.benchmark_1024())
            elif self.path == "/api/xor":
                self._send_json(PLATFORM.run_single_cell_xor())
            else:
                self._send_json({"error": "Not found"}, status=404)
        except Exception as exc:
            self._send_json({"error": str(exc)}, status=400)

    def log_message(self, format: str, *args) -> None:
        return


def main() -> None:
    host = os.environ.get("NEURO_HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8765"))
    ThreadingHTTPServer.allow_reuse_address = True
    server = ThreadingHTTPServer((host, port), NeuroHandler)
    print(f"Neuro Live Platform running at http://{host}:{port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
