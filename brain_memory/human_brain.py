"""HumanBrain v3: Cognitive circuit integrating HumanCorticalNeuron assemblies."""

from __future__ import annotations

import json
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

from .embedder import BaseEmbedder
from .human_neuron import DendriticBranch, HumanCorticalNeuron, HumanFireResult
from .living_neuron import FlyHash


_VEN_RISK_TERMS = ("rm -rf", "drop table", "delete database", "format disk", "wipe production")
_LOW_SALIENCE_FILLERS = {
    "ok", "okay", "thanks", "thank you", "got it", "sounds good",
    "sure", "yes", "no", "hello", "hi", "hey", "cool", "nice", "great", "alright", "bye",
}
_ENTITY_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "why", "how",
    "this", "that", "these", "those", "there", "here", "with", "from", "into",
    "about", "have", "been", "were", "will", "would", "could", "should", "your",
    "they", "them", "their", "just", "some", "many", "much", "more", "most",
    "very", "also", "then", "than", "only", "user", "assistant", "help", "please",
    "tell", "know", "think", "make", "take", "want", "need", "like", "good",
    "time", "week", "weeks", "month", "months", "year", "years", "today", "name",
}


@dataclass
class EpisodicChunk:
    """#165/#166/#171 Boundary-segmented episode with ordered TimeCell trace."""

    episode_id: int
    context_tag: str
    concepts: List[str] = field(default_factory=list)
    ordered_steps: List[Tuple[int, str]] = field(default_factory=list)


@dataclass
class HumanWakeResult:
    """Transparent X-Ray decision of HumanBrain.wake()."""

    prompt: str
    context_tag: str
    trn_passed: bool
    ven_risk_flagged: bool
    boundary_fired: bool
    lc_network_reset: bool
    fired_neurons: List[HumanFireResult]
    abstained_neurons: List[HumanFireResult]
    vetoed_neurons: List[HumanFireResult]
    active_constraints: List[str]
    verification_budget: int
    reason: str
    neurons_scanned: int = 0
    similarity_ops: int = 0
    flyhash_skipped: int = 0
    query_entities: List[str] = field(default_factory=list)
    conflicts: List[str] = field(default_factory=list)


class HumanBrain:
    """Multi-neuron human-like cortical circuit with cognitive & glial control."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        max_neurons: int = 128,
        db_path: Optional[str] = None,
    ):
        self.embedder = embedder
        self.max_neurons = max_neurons
        self.db_path = db_path
        self.neurons: Dict[str, HumanCorticalNeuron] = {}
        self.episodes: List[EpisodicChunk] = []
        self._current_episode: Optional[EpisodicChunk] = None
        self._next_ep_id = 0
        self._time_step = 0
        self._learn_seq = 0
        self.active_constraints: List[str] = []
        self.verification_budget: int = 1  # #168 pre-SMA -> dACC PES budget
        self.entity_index: Dict[str, List[Tuple[str, int]]] = {}
        self._flyhash: Optional[FlyHash] = None
        self._last_recalled: List[Tuple[str, int]] = []
        self._last_query: str = ""
        self._astro_abstention_ema: float = 0.20
        if self.db_path:
            self._init_db()
            self._load_state()

    def _init_db(self) -> None:
        if not self.db_path:
            return
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS neurons ("
                    "neuron_id TEXT PRIMARY KEY, role TEXT NOT NULL, state_json TEXT NOT NULL)"
                )
        finally:
            conn.close()

    def _save_state(self, neuron_ids: Optional[List[str]] = None) -> None:
        if not self.db_path:
            return
        conn = sqlite3.connect(self.db_path)
        try:
            with conn:
                meta_rows = [
                    ("_learn_seq", json.dumps(self._learn_seq)),
                    ("_next_ep_id", json.dumps(self._next_ep_id)),
                    ("active_constraints", json.dumps(self.active_constraints)),
                    ("episodes", json.dumps([asdict(ep) for ep in self.episodes[-50:]])),
                ]
                conn.executemany(
                    "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", meta_rows
                )
                target_ids = list(self.neurons.keys()) if neuron_ids is None else neuron_ids
                if neuron_ids is None:
                    conn.execute("DELETE FROM neurons")
                neuron_rows = []
                for nid in target_ids:
                    neuron = self.neurons.get(nid)
                    if neuron is None:
                        continue
                    state = {
                        "atp": neuron.atp,
                        "kir2_state": neuron.kir2_state,
                        "m_current": neuron.m_current,
                        "recent_firing_rate": neuron.recent_firing_rate,
                        "_next_branch_id": neuron._next_branch_id,
                        "centroid": neuron.centroid,
                        "hebbian_links": neuron.hebbian_links,
                        "branches": [asdict(b) for b in neuron.branches],
                    }
                    neuron_rows.append((nid, neuron.role, json.dumps(state)))
                if neuron_rows:
                    conn.executemany(
                        "INSERT OR REPLACE INTO neurons (neuron_id, role, state_json) VALUES (?, ?, ?)",
                        neuron_rows,
                    )
        finally:
            conn.close()

    def _load_state(self) -> None:
        if not self.db_path:
            return
        conn = sqlite3.connect(self.db_path)
        try:
            meta = dict(conn.execute("SELECT key, value FROM meta").fetchall())
            if "_learn_seq" in meta:
                self._learn_seq = int(json.loads(meta["_learn_seq"]))
            if "_next_ep_id" in meta:
                self._next_ep_id = int(json.loads(meta["_next_ep_id"]))
            if "active_constraints" in meta:
                self.active_constraints = list(json.loads(meta["active_constraints"]))
            if "episodes" in meta:
                self.episodes = [EpisodicChunk(**ep_dict) for ep_dict in json.loads(meta["episodes"])]

            rows = conn.execute("SELECT neuron_id, role, state_json FROM neurons").fetchall()
            for nid, role, state_json in rows:
                state = json.loads(state_json)
                neuron = HumanCorticalNeuron(neuron_id=nid, role=role)
                neuron.atp = float(state.get("atp", 1.0))
                neuron.kir2_state = str(state.get("kir2_state", "DOWN"))
                neuron.m_current = float(state.get("m_current", 0.0))
                neuron.recent_firing_rate = float(state.get("recent_firing_rate", 0.0))
                neuron._next_branch_id = int(state.get("_next_branch_id", 0))
                neuron.hebbian_links = {str(k): float(v) for k, v in state.get("hebbian_links", {}).items()}
                neuron.branches = [DendriticBranch(**b_dict) for b_dict in state.get("branches", [])]
                loaded_centroid = state.get("centroid")
                if loaded_centroid:
                    neuron.centroid = [float(x) for x in loaded_centroid]
                else:
                    neuron.update_centroid()
                for b in neuron.branches:
                    if not b.silent_filopodia and b.weights and b.fly_mask == 0:
                        b.fly_mask = self._compute_fly_mask(b.weights)
                self.neurons[nid] = neuron
            self._rebuild_entity_index()
        finally:
            conn.close()

    def _compute_fly_mask(self, vec: List[float]) -> int:
        """Encodes dense vector into a sparse binary Kenyon-cell bitmask via FlyHash."""
        if not vec:
            return 0
        dim = len(vec)
        if self._flyhash is None or self._flyhash.input_dim != dim:
            expand_dim = 512 if dim >= 16 else 32
            top_k = 24 if dim >= 16 else 6
            self._flyhash = FlyHash(input_dim=dim, expand_dim=expand_dim, top_k_bits=top_k, seed=42)
        bits = self._flyhash.encode(vec)
        mask = 0
        for idx in bits:
            mask |= 1 << idx
        return mask

    @staticmethod
    def _extract_entities(text: str, event_date: str = "", proper_only: bool = False) -> List[str]:
        """Zero-LLM hippocampal entity, proper-noun, and date-key extractor."""
        cleaned = text.strip()
        if cleaned.startswith("["):
            bracket_end = cleaned.find("]")
            if bracket_end != -1:
                cleaned = cleaned[bracket_end + 1 :].strip()

        entities: List[str] = []
        seen: set = set()

        def _add(tok: str) -> None:
            k = tok.strip().lower()
            if k and k not in seen and k not in _ENTITY_STOPWORDS:
                seen.add(k)
                entities.append(k)

        # Multi-word capitalized phrases (e.g., "Star Wars", "Marvel Cinematic Universe") + adjacent bigrams
        for m in re.finditer(r"\b([A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)+)\b", cleaned):
            phrase = m.group(1)
            _add(phrase)
            words = phrase.split()
            if len(words) > 2:
                for i in range(len(words) - 1):
                    _add(f"{words[i]} {words[i + 1]}")
        # Single capitalized words or acronyms (e.g., "MCU", "Python", "Bangalore")
        for m in re.finditer(r"\b([A-Z][a-zA-Z0-9]{1,20})\b", cleaned):
            _add(m.group(1))
        # Date keys from event_date (e.g. "2023/08")
        if event_date:
            dm = re.search(r"(\d{4}[/-]\d{2})", event_date)
            if dm:
                _add(dm.group(1).replace("-", "/"))
        # Specific content nouns/tokens >= 4 chars (skipped when proper_only=True)
        if not proper_only:
            for m in re.finditer(r"\b([a-zA-Z]{4,20})\b", cleaned.lower()):
                _add(m.group(1))

        return entities[:24]

    def _index_branch(self, neuron_id: str, branch: DendriticBranch) -> None:
        if branch.superseded or branch.silent_filopodia:
            return
        for ent in self._extract_entities(branch.payload_text, branch.event_date):
            bucket = self.entity_index.setdefault(ent, [])
            key = (neuron_id, branch.branch_id)
            if key not in bucket:
                bucket.append(key)

    def _rebuild_entity_index(self) -> None:
        self.entity_index.clear()
        for nid, neuron in self.neurons.items():
            for b in neuron._active_branches():
                self._index_branch(nid, b)

    def _get_or_spawn(self, neuron_id: str, role: str = "general") -> HumanCorticalNeuron:
        if neuron_id not in self.neurons:
            self.neurons[neuron_id] = HumanCorticalNeuron(
                neuron_id=neuron_id,
                role=role,
                max_branches=256,
            )
        return self.neurons[neuron_id]

    def _trn_spotlight(self, text: str) -> bool:
        """#118 TRN front-door filter blocks empty/trivial noise."""
        cleaned = text.strip()
        return len(cleaned) >= 3 and any(ch.isalnum() for ch in cleaned)

    def _ven_fast_lane(self, text: str) -> bool:
        """#86 Von Economo Spindle fast-lane flags high-risk / destructive prompts."""
        lower = text.lower()
        return any(term in lower for term in _VEN_RISK_TERMS)

    def _update_episodic_boundary(self, context_tag: str, text: str) -> bool:
        """#165/#166/#171 Boundary + Concept + TimeCell segmentation."""
        boundary_fired = (
            self._current_episode is not None and self._current_episode.context_tag != context_tag
        )
        if boundary_fired and self._current_episode is not None:
            self.episodes.append(self._current_episode)
            self._current_episode = None

        if self._current_episode is None:
            self._current_episode = EpisodicChunk(
                episode_id=self._next_ep_id,
                context_tag=context_tag,
            )
            self._next_ep_id += 1

        tokens = [t.strip(".,!?:;\"'").lower() for t in text.split() if len(t) >= 4]
        for tok in tokens[:5]:
            if tok not in self._current_episode.concepts:
                self._current_episode.concepts.append(tok)
        self._current_episode.ordered_steps.append((self._time_step, text[:80]))
        self._time_step += 1
        return boundary_fired

    def add_constraint(self, constraint: str) -> None:
        if constraint not in self.active_constraints:
            self.active_constraints.append(constraint)
            self._save_state()

    def lc_ne_network_reset(self, new_context_tag: Optional[str] = None) -> None:
        """#172 Locus Coeruleus phasic Noradrenaline wipes stale Kir2 latches."""
        for n in self.neurons.values():
            n.kir2_state = "DOWN"
            n.m_current = 0.0
        if new_context_tag and self._current_episode is not None:
            self.episodes.append(self._current_episode)
            self._current_episode = EpisodicChunk(
                episode_id=self._next_ep_id,
                context_tag=new_context_tag,
            )
            self._next_ep_id += 1
        self._save_state()

    def preplay_action(self, intended_action: str) -> Dict[str, object]:
        """#169 Preplay + #168 pre-SMA -> dACC self-error check before acting."""
        violation = (
            intended_action == "edit_code" and "research_only" in self.active_constraints
        ) or (
            intended_action == "destructive_cmd" and "safety_lock" in self.active_constraints
        )
        if violation:
            self.verification_budget = 3  # Post-Error Slowing (PES)
            return {
                "allowed": False,
                "iern_fired": True,
                "verification_budget": self.verification_budget,
                "reason": "PREPLAY_CONSTRAINT_VIOLATION",
            }
        return {
            "allowed": True,
            "iern_fired": False,
            "verification_budget": self.verification_budget,
            "reason": "PREPLAY_OK",
        }

    @staticmethod
    def _salience_gate(text: str) -> bool:
        """Zero-power pre-embedding filter: rejects short chatter and AI boilerplate."""
        cleaned = text.strip()
        if len(cleaned) < 12:
            return False
        normalized = cleaned.lower().strip(".!?,;:")
        if normalized in _LOW_SALIENCE_FILLERS:
            return False
        if normalized.startswith(("as an ai language model", "as an ai,")):
            return False
        return True

    @staticmethod
    def classify_ach_mode(text: str) -> str:
        """Hasselmo ACh switch: High-ACh ENCODING for personal statements, Low-ACh RETRIEVAL for queries."""
        cleaned = text.strip()
        low = cleaned.lower()
        question_starts = (
            "what ", "where ", "when ", "who ", "whom ", "whose ", "why ", "how ",
            "can you", "could you", "would you", "do i", "did i", "am i", "is ", "are ",
            "tell me", "remind me", "show ", "list ",
        )
        if not cleaned or cleaned.endswith("?") or low.startswith(question_starts):
            return "RETRIEVAL"
        if HumanBrain._salience_gate(cleaned) and re.search(r"\b(i|i'm|i've|my|we|our)\b", low):
            return "ENCODING"
        return "RETRIEVAL"

    def correct_last_recall(self, correction_text: str = "", context_tag: str = "chat") -> Dict[str, object]:
        """Retrieval-triggered reconsolidation: erases/supersedes last recalled trace and stores correction."""
        erased = 0
        dirty_nids = set()
        for nid, bid in self._last_recalled[:1]:
            neuron = self.neurons.get(nid)
            if neuron is None:
                continue
            neuron.apply_dopamine(-1.0)
            for b in neuron.branches:
                if b.branch_id == bid and not b.superseded:
                    b.superseded = True
                    b.pka_calcineurin_tag = "LTD_ERASE"
                    b.kibra_locked = False
                    erased += 1
                    dirty_nids.add(nid)
        if dirty_nids:
            self._rebuild_entity_index()
            for nid in dirty_nids:
                self.neurons[nid].update_centroid()
            self._save_state(neuron_ids=list(dirty_nids))
        self._last_recalled = []

        learned = None
        if correction_text.strip():
            learned = self.learn(correction_text.strip(), context_tag=context_tag, force=True)
        return {"erased_last": erased, "learned": learned}

    @staticmethod
    def _has_change_or_negation_cue(text: str) -> bool:
        """Detects life/habit/preference change cues beyond fixed regex slots."""
        cleaned = text.strip()
        if not cleaned or "?" in cleaned:
            return False
        if cleaned.startswith("[") and "[assistant" in cleaned[:20].lower():
            return False
        return bool(
            re.search(
                r"\b(?:no longer|stopped|quit|gave up|used to|not anymore|switched to|instead of|changed from)\b",
                cleaned.lower(),
            )
        )

    @staticmethod
    def _extract_auto_slot(text: str) -> str:
        """Zero-LLM pattern extractor for common personal-fact update slots."""
        cleaned = text.strip()
        if not cleaned or "?" in cleaned:
            return ""
        # Strip optional "[user | date] " prefix
        if cleaned.startswith("["):
            bracket_end = cleaned.find("]")
            if bracket_end != -1:
                prefix = cleaned[1:bracket_end].lower()
                if prefix.startswith("assistant"):
                    return ""
                cleaned = cleaned[bracket_end + 1 :].strip()
        low = cleaned.lower()
        if not re.search(r"\b(i|i'm|i've|my)\b", low):
            return ""
        if re.search(r"\b(?:moved to|relocated to|live in|living in|based in)\b", low):
            return "user_city"
        if re.search(r"\b(?:work as|working as|my job is|joined as|promoted to|work at|working at)\b", low):
            return "user_job"
        if re.search(r"\b(?:my name is|call me)\b", low):
            return "user_name"
        if re.search(r"\bmy\s+(?:dog|cat|pet)(?:'s)?\s+name\s+is\b|\bhave\s+a\s+(?:dog|cat|pet)\s+named\b", low):
            return "user_pet"
        rel_m = re.search(r"\bmy\s+(sister|brother|mother|father|mom|dad|friend|wife|husband)(?:'s)?\s+name\s+is\b", low)
        if rel_m:
            return f"rel_{rel_m.group(1)}_name"
        fav_m = re.search(r"\bmy\s+favorite\s+([a-z]{2,18})\s+is\b", low)
        if fav_m:
            return f"fav_{fav_m.group(1)}"
        if re.search(r"\b(?:i'm|i\s+am)\s+allergic\s+to\b|\bhave\s+an\s+allergy\s+to\b", low):
            return "user_allergy"
        freq_m = re.search(
            r"\b([a-z]{3,15})\s+(?:classes?|practice|workouts?|sessions?)\b.*\b(?:times?\s+a\s+week|daily|every\s+day|once\s+a\s+week|twice\s+a\s+week)\b",
            low,
        )
        if freq_m:
            return f"freq_{freq_m.group(1)}"
        return ""

    @staticmethod
    def _extract_query_slot(prompt: str) -> str:
        """Maps common personal questions to canonical memory slots for zero-LLM slot recall."""
        low = prompt.lower()
        if re.search(r"\b(?:where\s+(?:do|am)\s+i\s+(?:live|living|based|stay)|what\s+city\s+do\s+i\s+live)\b", low):
            return "user_city"
        if re.search(r"\b(?:what\s+(?:is|was)\s+my\s+job|where\s+do\s+i\s+work|what\s+do\s+i\s+do\s+for\s+work)\b", low):
            return "user_job"
        if re.search(r"\b(?:what\s+is\s+my\s+name|who\s+am\s+i)\b", low):
            return "user_name"
        if re.search(r"\bwhat\s+is\s+my\s+(?:dog|cat|pet)(?:'s)?\s+name\b", low):
            return "user_pet"
        rel_m = re.search(r"\bwhat\s+is\s+my\s+(sister|brother|mother|father|mom|dad|friend|wife|husband)(?:'s)?\s+name\b", low)
        if rel_m:
            return f"rel_{rel_m.group(1)}_name"
        fav_m = re.search(r"\bwhat(?:'s|\s+is)\s+my\s+favorite\s+([a-z]{2,18})\b", low)
        if fav_m:
            return f"fav_{fav_m.group(1)}"
        if re.search(r"\bwhat\s+am\s+i\s+allergic\s+to\b", low):
            return "user_allergy"
        return ""

    @staticmethod
    def _extract_date_cues(prompt: str) -> List[str]:
        """Extracts lightweight year/month tokens from query for temporal date matching."""
        months = {
            "january": "/01", "february": "/02", "march": "/03", "april": "/04",
            "may": "/05", "june": "/06", "july": "/07", "august": "/08",
            "september": "/09", "october": "/10", "november": "/11", "december": "/12",
        }
        low = prompt.lower()
        cues = re.findall(r"\b(20\d{2})\b", low)
        for m_name, m_num in months.items():
            if re.search(rf"\b{m_name}\b", low):
                cues.append(m_num)
        return cues

    @staticmethod
    def _token_jaccard(a: str, b: str) -> float:
        ta = {w.strip(".,!?:;\"'") for w in a.lower().split() if len(w) >= 2}
        tb = {w.strip(".,!?:;\"'") for w in b.lower().split() if len(w) >= 2}
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    @staticmethod
    def chunk_text(text: str, max_chunk_chars: int = 450, min_chunk_chars: int = 120) -> List[str]:
        """Splits long turns into proposition chunks at paragraph/sentence boundaries, preserving [role | date] prefix."""
        cleaned = text.strip()
        if len(cleaned) <= max_chunk_chars:
            return [cleaned] if cleaned else []
        prefix = ""
        body = cleaned
        if body.startswith("["):
            end = body.find("]")
            if end != -1:
                prefix = body[: end + 1] + " "
                body = body[end + 1 :].strip()
        budget = max(120, max_chunk_chars - len(prefix))
        raw_parts: List[str] = []
        for para in re.split(r"\n+", body):
            p = para.strip()
            if not p:
                continue
            for sent in re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?])\s+", p):
                s = sent.strip()
                if not s:
                    continue
                while len(s) > budget:
                    cut = s.rfind(" ", 0, budget)
                    if cut < min_chunk_chars:
                        cut = budget
                    raw_parts.append(s[:cut].strip())
                    s = s[cut:].strip()
                if s:
                    raw_parts.append(s)
        chunks: List[str] = []
        cur = ""
        for part in raw_parts:
            cand = f"{cur} {part}".strip() if cur else part
            if len(cand) <= budget:
                cur = cand
            else:
                if cur:
                    chunks.append(f"{prefix}{cur}".strip())
                cur = part
        if cur:
            chunks.append(f"{prefix}{cur}".strip())
        return chunks or [cleaned]

    def learn(
        self,
        text: str,
        context_tag: str = "general",
        neuron_id: Optional[str] = None,
        outcome: float = 1.0,
        d_serine: bool = True,
        event_date: str = "",
        raw_vec: Optional[List[float]] = None,
        slot: str = "",
        force: bool = False,
        chunk_long: bool = True,
    ) -> Dict[str, object]:
        """Encodes experience into target or newly spawned HumanCorticalNeuron."""
        if not force and raw_vec is None and not self._salience_gate(text):
            return {
                "updated": False,
                "mode": "SKIPPED_LOW_SALIENCE",
                "reason": "TRN_SALIENCE_GATE",
            }
        if chunk_long and raw_vec is None and outcome >= 0.0 and not slot and len(text.strip()) > 520:
            chunks = self.chunk_text(text, max_chunk_chars=450)
            if len(chunks) > 1:
                vecs = self.embedder.embed_batch(chunks)
                branch_ids = []
                last_nid = neuron_id or f"cluster_{context_tag}"
                for chunk, vec in zip(chunks, vecs):
                    r = self.learn(
                        chunk,
                        context_tag=context_tag,
                        neuron_id=neuron_id,
                        outcome=outcome,
                        d_serine=d_serine,
                        event_date=event_date,
                        raw_vec=vec,
                        slot="",
                        force=force,
                        chunk_long=False,
                    )
                    if r.get("branch_id") is not None:
                        branch_ids.append(r["branch_id"])
                    if r.get("neuron_id"):
                        last_nid = str(r["neuron_id"])
                return {
                    "updated": bool(branch_ids),
                    "mode": "STORED_CHUNKED",
                    "chunks": len(chunks),
                    "branch_ids": branch_ids,
                    "neuron_id": last_nid,
                }
        emb = raw_vec if raw_vec is not None else self.embedder.embed(text)
        target_id = neuron_id or f"cluster_{context_tag}"
        if target_id not in self.neurons and len(self.neurons) >= self.max_neurons:
            target_id = min(self.neurons.values(), key=lambda n: n.recent_firing_rate).neuron_id
        neuron = self._get_or_spawn(target_id, role=context_tag)
        if not d_serine or not neuron.d_serine_enabled:
            return {
                "updated": False,
                "mode": "DENIED_NO_D_SERINE",
                "reason": "GLIAL_D_SERINE_DISABLED",
            }
        self._update_episodic_boundary(context_tag, text)

        from .embedder import cosine_similarity

        effective_slot = slot or self._extract_auto_slot(text)

        # Real Calcineurin LTD erasure when negative outcome (< 0) is signaled
        if outcome < 0:
            erased = 0
            dirty_ltd = set()
            for existing_neuron in self.neurons.values():
                for existing in existing_neuron._active_branches():
                    if existing.superseded:
                        continue
                    if (effective_slot and existing.slot == effective_slot) or (
                        cosine_similarity(emb, existing.weights) >= 0.86
                        and self._token_jaccard(text, existing.payload_text) >= 0.35
                    ):
                        existing.pka_calcineurin_tag = "LTD_ERASE"
                        existing.kibra_locked = False
                        existing.superseded = True
                        erased += 1
                        dirty_ltd.add(existing_neuron.neuron_id)
            if erased > 0:
                self._rebuild_entity_index()
                for nid in dirty_ltd:
                    self.neurons[nid].update_centroid()
                self._save_state(neuron_ids=list(dirty_ltd))
            return {
                "updated": erased > 0,
                "mode": "LTD_ERASED",
                "erased_count": erased,
                "neuron_id": neuron.neuron_id,
            }

        # Write-time predictive surprise & deduplication (Rao & Ballard):
        # If an active branch already predicts this input (high sim + lexical overlap + no slot update), reinforce it.
        for existing in neuron._active_branches():
            if existing.superseded:
                continue
            sim_existing = cosine_similarity(emb, existing.weights)
            jacc = self._token_jaccard(text, existing.payload_text)
            is_exact_dup = sim_existing >= 0.94 and jacc >= 0.70
            is_predicted = (not effective_slot) and 0.88 <= sim_existing < 0.94 and jacc >= 0.50
            if is_exact_dup or is_predicted:
                existing.confirmations += 1
                existing.trapped_ampa = round(min(1.0, existing.trapped_ampa + 0.15), 3)
                existing.kibra_locked = True  # Reinforced memory captures PRPs -> long-term KIBRA lock
                existing.distance = float(self._learn_seq)
                # Gentle Hebbian dendritic weight adaptation toward confirming input (lr=0.08)
                if len(existing.weights) == len(emb):
                    from .embedder import normalize
                    existing.weights = normalize([0.92 * w + 0.08 * e for w, e in zip(existing.weights, emb)])
                    existing.fly_mask = self._compute_fly_mask(existing.weights)
                if effective_slot and not existing.slot:
                    existing.slot = effective_slot
                self._learn_seq += 1
                neuron.update_centroid()
                self._save_state(neuron_ids=[neuron.neuron_id])
                return {
                    "updated": True,
                    "mode": "RECONSOLIDATED_REINFORCE" if is_exact_dup else "PREDICTED_REINFORCE",
                    "branch_id": existing.branch_id,
                    "neuron_id": neuron.neuron_id,
                    "superseded_count": 0,
                }

        superseded_count = 0
        dirty_neurons = {neuron.neuron_id}
        if effective_slot:
            for existing_neuron in self.neurons.values():
                for b in existing_neuron.branches:
                    if not b.superseded and b.slot == effective_slot:
                        b.superseded = True
                        superseded_count += 1
                        dirty_neurons.add(existing_neuron.neuron_id)
        elif self._has_change_or_negation_cue(text):
            # Semantic negation/change reconsolidation without hardcoded regex slots
            change_ents = set(self._extract_entities(text))
            for existing_neuron in self.neurons.values():
                for b in existing_neuron._active_branches():
                    if b.superseded:
                        continue
                    b_ents = set(self._extract_entities(b.payload_text))
                    if (change_ents & b_ents) and cosine_similarity(emb, b.weights) >= 0.45:
                        b.superseded = True
                        superseded_count += 1
                        dirty_neurons.add(existing_neuron.neuron_id)
        elif "?" not in text and not text.strip().lower().startswith("[assistant"):
            # Pure-semantic + entity/number-diff update detection (beyond regex)
            in_ents = set(self._extract_entities(text))
            in_proper = set(self._extract_entities(text, proper_only=True))
            in_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", text))
            if in_proper or in_nums:
                for existing_neuron in self.neurons.values():
                    same_neuron = existing_neuron.neuron_id == neuron.neuron_id
                    for b in existing_neuron._active_branches():
                        if b.superseded or b.slot:
                            continue
                        if same_neuron and event_date and b.event_date == event_date:
                            continue
                        sim_b = cosine_similarity(emb, b.weights)
                        if not (0.72 <= sim_b < 0.88):
                            continue
                        b_ents = set(self._extract_entities(b.payload_text))
                        if len(in_ents & b_ents) < 2:
                            continue
                        b_proper = set(self._extract_entities(b.payload_text, proper_only=True))
                        b_nums = set(re.findall(r"\b\d+(?:\.\d+)?\b", b.payload_text))
                        proper_swap = (
                            bool(in_proper and b_proper)
                            and not (b_proper <= in_proper)
                            and not (in_proper <= b_proper)
                            and len(b_proper ^ in_proper) == 2
                        )
                        num_swap = len(in_nums) == 1 and len(b_nums) == 1 and in_nums != b_nums
                        if proper_swap or num_swap:
                            b.superseded = True
                            superseded_count += 1
                            dirty_neurons.add(existing_neuron.neuron_id)

        # Synaptic Tagging & Capture (Frey & Morris): slot/forced facts lock immediately and
        # rescue recent labile tags in the same neuron; routine turns start labile until reinforced.
        is_salient_lock = bool(effective_slot or force or outcome >= 1.2)
        if is_salient_lock:
            for existing in neuron._active_branches():
                if not existing.kibra_locked and not existing.superseded:
                    existing.kibra_locked = True
                    existing.trapped_ampa = round(min(1.0, existing.trapped_ampa + 0.10), 3)

        # Store turn cleanly without BTSP vector distortion; track sequence order for supersede boost
        branch = DendriticBranch(
            branch_id=neuron._alloc_id(),
            context_tag=context_tag,
            weights=list(emb),
            raw_weights=list(emb),
            payload_text=text,
            event_date=event_date,
            distance=float(self._learn_seq),
            slot=effective_slot,
            fly_mask=self._compute_fly_mask(emb),
            trapped_ampa=0.55 if is_salient_lock else 0.45,
            rab11_reserve=0.50,
            kibra_locked=is_salient_lock,
            pka_calcineurin_tag="LTP_CAPTURE",
        )
        self._learn_seq += 1
        neuron.branches.append(branch)
        self._index_branch(neuron.neuron_id, branch)
        if superseded_count > 0:
            self._rebuild_entity_index()
        for nid in dirty_neurons:
            self.neurons[nid].update_centroid()
            self.neurons[nid].centroid_fly_mask = self._compute_fly_mask(self.neurons[nid].centroid)
        self._save_state(neuron_ids=list(dirty_neurons))
        return {
            "updated": True,
            "mode": "STORED_TURN",
            "branch_id": branch.branch_id,
            "neuron_id": neuron.neuron_id,
            "superseded_count": superseded_count,
        }

    @staticmethod
    def _is_multi_session_query(prompt: str) -> bool:
        """Detects aggregation/counting queries that require gathering facts across many sessions."""
        low = prompt.lower()
        if re.search(r"\b(previous\s+conversation|previous\s+chat|you\s+(?:told|mentioned|recommended|suggested))\b", low):
            return False
        return bool(
            re.search(
                r"\b(how\s+many|how\s+much|total|combined|altogether|different|all\s+the|every|sum\s+of)\b",
                low,
            )
        )

    @staticmethod
    def _is_preference_query(prompt: str) -> bool:
        """Detects recommendation/advice queries that benefit from user preference & setup recall."""
        return bool(
            re.search(
                r"\b(recommend|recommendations|suggest|suggestions|any\s+tips|any\s+advice|any\s+ideas|what\s+should\s+i)\b",
                prompt.lower(),
            )
        )

    @staticmethod
    def _is_temporal_query(prompt: str) -> bool:
        """Detects temporal-ordering, elapsed-time, and relative-date queries."""
        return bool(
            re.search(
                r"\b(days?\s+ago|weeks?\s+ago|months?\s+ago|years?\s+ago|days?\s+(?:had\s+)?passed|"
                r"weeks?\s+(?:had\s+)?passed|months?\s+(?:had\s+)?passed|which\s+event\s+happened|"
                r"order\s+of\s+(?:the\s+)?|earliest\s+to\s+latest|between\s+the\s+day|how\s+long\s+ago|"
                r"day\s+before|day\s+after|night\s+before|night\s+after|"
                r"since\s+i\s+(?:last|finished|started|attended|bought))\b",
                prompt.lower(),
            )
        )

    def wake(
        self,
        prompt: str,
        context_tag: str = "general",
        rule_shift: bool = False,
        now_ts: Optional[float] = None,
        raw_vec: Optional[List[float]] = None,
        kwta_margin: float = 0.06,
        top_k: int = 5,
        min_score: float = 0.18,
        min_top1_score: float = 0.30,
        top_neurons: int = 8,
        max_per_neuron: int = 3,
        use_flyhash: bool = True,
        min_fly_overlap: int = 2,
        dg_specificity: bool = True,
    ) -> HumanWakeResult:
        """Evaluates prompt through TRN, VEN, Boundary, LC-NE, and Double-Bouquet isolation."""
        if not self._trn_spotlight(prompt):
            return HumanWakeResult(
                prompt=prompt,
                context_tag=context_tag,
                trn_passed=False,
                ven_risk_flagged=False,
                boundary_fired=False,
                lc_network_reset=False,
                fired_neurons=[],
                abstained_neurons=[],
                vetoed_neurons=[],
                active_constraints=list(self.active_constraints),
                verification_budget=self.verification_budget,
                reason="TRN_FILTERED_NOISE",
            )

        ven_risk = self._ven_fast_lane(prompt)
        boundary = self._update_episodic_boundary(context_tag, prompt)
        if rule_shift:
            self.lc_ne_network_reset()

        # PFC Working Memory: expand ambiguous pronoun/follow-up queries using last recalled topic
        effective_prompt = prompt
        if (
            raw_vec is None
            and self._last_recalled
            and re.search(r"\b(it|that|this|they|them|more about|elaborate)\b", prompt.lower())
            and len(prompt.split()) <= 8
        ):
            nid0, bid0 = self._last_recalled[0]
            n0 = self.neurons.get(nid0)
            b0 = next((b for b in n0.branches if b.branch_id == bid0), None) if n0 else None
            if b0 is not None:
                effective_prompt = f"{prompt} ({b0.payload_text[:120]})"

        q_emb = raw_vec if raw_vec is not None else self.embedder.embed(effective_prompt)
        from .embedder import cosine_similarity

        # Dynamic Multi-Session, Temporal, & Preference Working Memory
        is_multi = self._is_multi_session_query(effective_prompt)
        is_temp = self._is_temporal_query(effective_prompt)
        is_pref = (not is_multi) and (not is_temp) and self._is_preference_query(effective_prompt)
        eff_top_k = max(top_k, 7) if (is_multi or is_temp) else (max(top_k, 6) if is_pref else top_k)
        eff_top_neurons = (
            max(top_neurons, 24)
            if is_temp
            else (max(top_neurons, 18) if is_multi else (max(top_neurons, 14) if is_pref else top_neurons))
        )
        eff_max_per_neuron = 1 if (((is_multi or is_temp) and len(self.neurons) >= 5) or len(self.neurons) >= 10) else max_per_neuron
        eff_min_top1 = min(min_top1_score, 0.28) if (is_multi or is_temp) else min_top1_score

        # Low-power sparse routing + hippocampal entity spreading activation
        total_seq = max(1, self._learn_seq)
        query_slot = self._extract_query_slot(effective_prompt)
        date_cues = self._extract_date_cues(effective_prompt)
        query_entities = self._extract_entities(effective_prompt)
        for qe in list(query_entities):
            if qe.endswith("s") and len(qe) >= 5 and qe[:-1] not in query_entities:
                query_entities.append(qe[:-1])
        proper_entities = set(self._extract_entities(effective_prompt, proper_only=True))
        branch_entity_hits: Dict[Tuple[str, int], List[str]] = {}
        entity_woken_nids: set = set()
        max_df = max(6, len(self.neurons) // 3)
        for ent in query_entities:
            postings = self.entity_index.get(ent, [])
            if postings and len(postings) <= max_df:
                for nid, bid in postings:
                    branch_entity_hits.setdefault((nid, bid), []).append(ent)
                    # Wake extra neurons for specific proper/date entities (or rare temporal entities)
                    if (ent in proper_entities and len(postings) <= 4) or (is_temp and len(postings) <= max_df):
                        entity_woken_nids.add(nid)

        scored_branches: List[Tuple[float, HumanCorticalNeuron, object, List[str]]] = []
        vetoed: List[HumanFireResult] = []
        candidates: List[HumanCorticalNeuron] = []
        similarity_ops = 0
        flyhash_skipped = 0
        q_mask = self._compute_fly_mask(q_emb) if use_flyhash else 0

        for neuron in self.neurons.values():
            if (is_multi or is_temp) and neuron.neuron_id == "neocortex_semantic":
                continue
            if neuron.chandelier_veto:
                vetoed.append(
                    HumanFireResult(
                        neuron_id=neuron.neuron_id, fired=False, abstained=False, vetoed=True,
                        kir2_state="DOWN", drive=0.0, threshold=0.0, matched_branch=None,
                        conflict_detected=False, surprise=0.0, burst_mode=False,
                        d_serine_allowed=neuron.d_serine_enabled, m_brake=0.0, atp=round(neuron.atp, 3),
                        reason="CHANDELIER_AIS_VETO",
                    )
                )
                continue
            if neuron.atp < 0.12:
                vetoed.append(
                    HumanFireResult(
                        neuron_id=neuron.neuron_id, fired=False, abstained=True, vetoed=False,
                        kir2_state=neuron.kir2_state, drive=0.0, threshold=0.0, matched_branch=None,
                        conflict_detected=False, surprise=0.0, burst_mode=False,
                        d_serine_allowed=neuron.d_serine_enabled, m_brake=round(neuron.m_current, 3),
                        atp=round(neuron.atp, 3), reason="ATP_EXHAUSTED",
                    )
                )
                continue
            candidates.append(neuron)

        if eff_top_neurons > 0 and len(candidates) > eff_top_neurons:
            centroid_scored: List[Tuple[float, HumanCorticalNeuron]] = []
            for n in candidates:
                if n.centroid:
                    if use_flyhash and q_mask and n.centroid_fly_mask and (q_mask & n.centroid_fly_mask) == 0 and n.neuron_id not in entity_woken_nids:
                        flyhash_skipped += 1
                        continue
                    similarity_ops += 1
                    centroid_scored.append((cosine_similarity(q_emb, n.centroid), n))
                else:
                    centroid_scored.append((0.0, n))
            centroid_scored.sort(key=lambda item: item[0], reverse=True)
            selected_neurons = [n for _, n in centroid_scored[:eff_top_neurons]]
            selected_ids = {n.neuron_id for n in selected_neurons}
            # Hippocampal spreading activation wakes entity-linked neurons even if centroid missed
            for n in candidates:
                if n.neuron_id in entity_woken_nids and n.neuron_id not in selected_ids:
                    selected_neurons.append(n)
                    selected_ids.add(n.neuron_id)
            if is_pref and "neocortex_semantic" not in selected_ids:
                neo = self.neurons.get("neocortex_semantic")
                if neo is not None and not neo.chandelier_veto and neo.atp >= 0.12:
                    selected_neurons.append(neo)
                    selected_ids.add("neocortex_semantic")
            # Hebbian associative spread: top-2 neurons wake strongly wired peer neurons
            for seed_n in list(selected_neurons[:2]):
                for peer_id, link_w in seed_n.hebbian_links.items():
                    if link_w >= 0.25 and peer_id not in selected_ids:
                        peer = self.neurons.get(peer_id)
                        if peer is not None and not peer.chandelier_veto and peer.atp >= 0.12:
                            selected_neurons.append(peer)
                            selected_ids.add(peer_id)
        else:
            selected_neurons = candidates

        hebbian_boosts: Dict[str, float] = {}
        for seed_n in selected_neurons[:2]:
            for peer_id, link_w in seed_n.hebbian_links.items():
                if link_w > hebbian_boosts.get(peer_id, 0.0):
                    hebbian_boosts[peer_id] = link_w

        # Temporal order bias: "originally/first" favors earliest traces; "latest/currently" favors newest
        low_q = prompt.lower()
        prefer_earliest = bool(re.search(r"\b(first|originally|initially|earliest)\b", low_q))
        prefer_latest = bool(re.search(r"\b(currently|latest|now|most recent)\b", low_q))
        apply_flyhash = len(self.neurons) > eff_top_neurons

        eff_fly_overlap = 3 if (len(q_emb) >= 16 and min_fly_overlap == 2 and not (is_multi or is_temp)) else min_fly_overlap
        for neuron in selected_neurons:
            n_scored, n_ops, n_skip = neuron.evaluate_branches(
                query_vec=q_emb,
                total_seq=total_seq,
                branch_entity_hits=branch_entity_hits,
                query_slot=query_slot,
                date_cues=date_cues,
                hebbian_boost=hebbian_boosts.get(neuron.neuron_id, 0.0),
                prefer_earliest=prefer_earliest,
                prefer_latest=prefer_latest,
                q_mask=q_mask,
                use_flyhash=use_flyhash,
                min_fly_overlap=eff_fly_overlap,
                apply_flyhash=apply_flyhash,
                min_score=min_score,
            )
            similarity_ops += n_ops
            flyhash_skipped += n_skip
            scored_branches.extend(n_scored)

        scored_branches.sort(key=lambda item: item[0], reverse=True)
        top1_score = scored_branches[0][0] if scored_branches else 0.0
        # Dynamic Astrocytic E/I Meta-Regulator: gently adapts effective top-1 threshold within ±0.02
        astro_offset = 0.02 * (0.20 - self._astro_abstention_ema)
        effective_min_top1 = (
            max(0.05, eff_min_top1 + max(-0.02, min(0.02, astro_offset)))
            if eff_min_top1 > 0.0
            else 0.0
        )
        abstained_low_conf = bool(scored_branches) and top1_score < effective_min_top1
        # PV Lateral-Inhibition Standout Peak: in borderline band [0.30, 0.42) with >= 4 hits,
        # suppress flat uniform background noise unless top-1 stands out, matches an entity, or is multi-session.
        if (
            not abstained_low_conf
            and not is_pref
            and len(scored_branches) >= 4
            and eff_min_top1 <= top1_score < (0.40 if (is_multi or is_temp) else 0.42)
            and not scored_branches[0][3]
        ):
            tail_mean = sum(item[0] for item in scored_branches[1:5]) / min(4, len(scored_branches) - 1)
            if (top1_score - tail_mean) < 0.055:
                abstained_low_conf = True
        abstained_dg = False
        if (
            not abstained_low_conf
            and not is_multi
            and not is_temp
            and dg_specificity
            and scored_branches
            and proper_entities
            and scored_branches[0][0] < 0.56
        ):
            top_texts = " ".join(b.payload_text.lower() for _, _, b, _ in scored_branches[:eff_top_k])
            if not any(ent in top_texts for ent in proper_entities):
                abstained_dg = True

        if abstained_low_conf or abstained_dg:
            fired_candidates = []
        elif eff_max_per_neuron > 0:
            fired_candidates = []
            overflow = []
            per_neuron_counts: Dict[str, int] = {}
            for item in scored_branches:
                nid = item[1].neuron_id
                cnt = per_neuron_counts.get(nid, 0)
                if cnt < eff_max_per_neuron:
                    fired_candidates.append(item)
                    per_neuron_counts[nid] = cnt + 1
                    if len(fired_candidates) >= eff_top_k:
                        break
                else:
                    overflow.append(item)
            if not (is_multi or is_temp) and len(fired_candidates) < eff_top_k and overflow:
                fired_candidates.extend(overflow[: eff_top_k - len(fired_candidates)])
        else:
            fired_candidates = scored_branches[:eff_top_k]

        # 2-Hop Hippocampal Associative Bridging:
        # Extract rare proper entities from top-2 fired hits and bridge to linked sessions in O(1).
        if fired_candidates and not abstained_low_conf and not abstained_dg:
            fired_keys = {(n.neuron_id, b.branch_id) for _, n, b, _ in fired_candidates}
            fired_nid_set = {n.neuron_id for _, n, _, _ in fired_candidates}
            q_ent_set = set(query_entities)
            bridge_hits: List[Tuple[float, HumanCorticalNeuron, DendriticBranch, List[str]]] = []
            for base_score, _, b_hit, _ in fired_candidates[:2]:
                hop1_ents = self._extract_entities(b_hit.payload_text, proper_only=True)
                for ent in hop1_ents:
                    if ent in q_ent_set:
                        continue
                    postings = self.entity_index.get(ent, [])
                    if not postings or len(postings) > 3:
                        continue
                    for nid2, bid2 in postings:
                        if nid2 in fired_nid_set or (nid2, bid2) in fired_keys:
                            continue
                        if (is_multi or is_temp) and nid2 == "neocortex_semantic":
                            continue
                        n2 = self.neurons.get(nid2)
                        if n2 is None or n2.chandelier_veto or n2.atp < 0.12:
                            continue
                        b2 = next((x for x in n2._active_branches() if x.branch_id == bid2 and not x.superseded and not x.shunted), None)
                        if b2 is None:
                            continue
                        bridge_score = round(max(effective_min_top1, base_score * 0.85), 3)
                        bridge_hits.append((bridge_score, n2, b2, [f"2hop:{ent}"]))
                        fired_keys.add((nid2, bid2))
            if bridge_hits:
                bridge_hits.sort(key=lambda item: item[0], reverse=True)
                if len(fired_candidates) < top_k:
                    fired_candidates.extend(bridge_hits[: top_k - len(fired_candidates)])
                elif len(fired_candidates) >= 2:
                    fired_candidates = fired_candidates[:-1] + [bridge_hits[0]]
        fired: List[HumanFireResult] = []
        fired_nids: set = set()
        for score, neuron, b, matched_ents in fired_candidates:
            burst = score >= 0.65
            neuron.record_fire(b, burst=burst, query_vec=q_emb)
            if burst:
                b.fly_mask = self._compute_fly_mask(b.weights)
            fired_nids.add(neuron.neuron_id)
            fired.append(
                HumanFireResult(
                    neuron_id=neuron.neuron_id,
                    fired=True,
                    abstained=False,
                    vetoed=False,
                    kir2_state=neuron.kir2_state,
                    drive=round(score, 3),
                    threshold=0.0,
                    matched_branch=b.branch_id,
                    conflict_detected=False,
                    surprise=round(max(0.0, 1.0 - score), 3),
                    burst_mode=burst,
                    d_serine_allowed=neuron.d_serine_enabled,
                    m_brake=round(neuron.m_current, 3),
                    atp=neuron.atp,
                    reason="PER_TURN_SUPERSEDE_RECALL",
                    recalled_payload=b.payload_text,
                    recalled_date=b.event_date,
                    activated_entities=matched_ents,
                )
            )
        for neuron in self.neurons.values():
            if neuron.neuron_id not in fired_nids:
                neuron.recent_firing_rate = round(0.90 * neuron.recent_firing_rate, 3)

        self._last_recalled = [(f.neuron_id, f.matched_branch) for f in fired if f.matched_branch is not None]
        self._last_query = prompt
        self._astro_abstention_ema = round(
            0.85 * self._astro_abstention_ema + (0.15 if not fired else 0.0), 4
        )

        # Hebbian associative wiring: "Neurons that fire together, wire together"
        if len(fired_nids) >= 2:
            fired_list = sorted(fired_nids)
            for i, nid_a in enumerate(fired_list):
                na = self.neurons[nid_a]
                for nid_b in fired_list[i + 1 :]:
                    nb = self.neurons[nid_b]
                    na.hebbian_links[nid_b] = round(min(1.0, na.hebbian_links.get(nid_b, 0.0) + 0.25), 3)
                    nb.hebbian_links[nid_a] = round(min(1.0, nb.hebbian_links.get(nid_a, 0.0) + 0.25), 3)
        abstained: List[HumanFireResult] = []
        conflicts: List[str] = []
        if len(fired_candidates) >= 2:
            # Symbolic / dCaAP conflict check across active fired branches
            seen_slots: Dict[str, object] = {}
            for _, _, b, _ in fired_candidates:
                b_slot = b.slot or self._extract_auto_slot(b.payload_text)
                if b_slot:
                    prev_b = seen_slots.get(b_slot)
                    norm_cur = b.payload_text.replace("[Semantic Memory]", "").strip().lower()
                    if prev_b is not None:
                        norm_prev = prev_b.payload_text.replace("[Semantic Memory]", "").strip().lower()
                        if norm_prev != norm_cur:
                            conflicts.append(
                                f"CONFLICT({b_slot}): [{prev_b.event_date or 'undated'}] {prev_b.payload_text[:50]} "
                                f"vs [{b.event_date or 'undated'}] {b.payload_text[:50]}"
                            )
                            # Automatic Rosehip L1 branch-level shunt on the older conflicting branch
                            stale_b = prev_b if prev_b.distance <= b.distance else b
                            stale_b.shunted = True
                    else:
                        seen_slots[b_slot] = b

        if ven_risk:
            reason = "VEN_RISK_FLAGGED"
        elif abstained_dg:
            reason = "ABSTAINED_DG_PATTERN_SEPARATION"
        elif fired:
            reason = "RECALLED"
        elif abstained_low_conf or abstained:
            reason = "ABSTAINED_LOW_CONFIDENCE"
        else:
            reason = "NO_MATCH_SILENT"

        return HumanWakeResult(
            prompt=prompt,
            context_tag=context_tag,
            trn_passed=True,
            ven_risk_flagged=ven_risk,
            boundary_fired=boundary,
            lc_network_reset=rule_shift,
            fired_neurons=fired,
            abstained_neurons=abstained,
            vetoed_neurons=vetoed,
            active_constraints=list(self.active_constraints),
            verification_budget=self.verification_budget,
            reason=reason,
            neurons_scanned=len(selected_neurons),
            similarity_ops=similarity_ops,
            flyhash_skipped=flyhash_skipped,
            query_entities=query_entities,
            conflicts=conflicts,
        )

    def build_context(
        self,
        wake_result: HumanWakeResult,
        expand_neighbors: int = 1,
        expand_top_n: int = 2,
        max_chars: int = 2800,
    ) -> str:
        """Formats recalled memories with selective O(1) neighbor expansion and chronological order."""
        if not wake_result.fired_neurons:
            return "(No relevant memories found.)"

        collected: List[Tuple[float, str, str, str, str]] = []  # (seq, marker, date, text, nid)
        seen: set = set()

        is_multi_ctx = self._is_multi_session_query(wake_result.prompt)
        is_temp_ctx = self._is_temporal_query(wake_result.prompt)
        is_pref_ctx = (not is_multi_ctx) and (not is_temp_ctx) and self._is_preference_query(wake_result.prompt)
        top0_n = self.neurons.get(wake_result.fired_neurons[0].neuron_id)
        has_long_top0 = top0_n is not None and len(top0_n._active_branches()) >= 4
        eff_max_chars = (
            max(max_chars, 3600)
            if (is_multi_ctx or is_temp_ctx)
            else (max(max_chars, 3800) if is_pref_ctx else (max(max_chars, 3000) if has_long_top0 else max_chars))
        )
        q_ents_lower = {e.lower() for e in wake_result.query_entities if len(e) >= 4}
        q_terms_lower = q_ents_lower | {
            w for w in re.findall(r"[a-z]{4,}", wake_result.prompt.lower())
            if w not in {"what", "when", "where", "which", "that", "this", "with", "from", "have", "been", "were", "many", "much", "days", "weeks", "months", "years", "passed", "between", "order", "three", "before", "after", "since", "last", "first", "about"}
        }
        temp_cue_re = re.compile(
            r"\b(today|yesterday|tomorrow|last\s+\w+|ago|week|month|year|day|morning|evening|night|"
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|"
            r"january|february|march|april|may|june|july|august|september|october|november|december)\b",
            re.IGNORECASE,
        )

        def _compress_for_multi(text: str, is_primary: bool) -> str:
            if not (is_multi_ctx or is_temp_ctx):
                return text
            prefix = ""
            body = text
            if body.startswith("["):
                end = body.find("]")
                if end != -1:
                    prefix = body[: end + 1] + " "
                    body = body[end + 1 :].strip()
            sents = re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?])\s+", body)
            kept = []
            for s in sents:
                has_num_or_ent = bool(re.search(r"(\d|\$|€|£)", s)) or any(ent in s.lower() for ent in q_terms_lower)
                has_temp_cue = bool(temp_cue_re.search(s)) if is_temp_ctx else False
                if "?" in s and not has_num_or_ent and not has_temp_cue:
                    continue
                if has_num_or_ent or has_temp_cue or re.search(r"\b[A-Z][a-z]{2,}\b", s.lstrip()[1:] if len(s.lstrip()) > 1 else ""):
                    kept.append(s)
            if not kept:
                return f"{prefix}{body[:180]}" if is_primary else ""
            return f"{prefix}{' '.join(kept)}"

        for idx, fired in enumerate(wake_result.fired_neurons):
            neuron = self.neurons.get(fired.neuron_id)
            branches_to_emit = []
            promoted_prim_id = None
            if (
                ((is_multi_ctx or is_temp_ctx) and neuron is not None and idx < 7)
                or (is_pref_ctx and neuron is not None and neuron.neuron_id != "neocortex_semantic" and idx < 5)
            ):
                # Session-level episodic recall: emit salient [user] turns in top matched sessions
                all_active = [
                    b for b in neuron._active_branches()
                    if not b.superseded and not b.shunted
                ]
                active = [
                    b for b in all_active
                    if not b.payload_text.lstrip().lower().startswith("[assistant")
                ]
                if idx == 0 and is_multi_ctx and q_terms_lower:
                    asst_hits = [
                        b for b in all_active
                        if b.payload_text.lstrip().lower().startswith("[assistant")
                        and sum(1 for qt in q_terms_lower if qt in b.payload_text.lower()) >= 2
                    ]
                    active.extend(asst_hits[:2])
                branches_to_emit = active
                if active and not any(b.branch_id == fired.matched_branch for b in active):
                    matched_b = next((b for b in neuron.branches if b.branch_id == fired.matched_branch), None)
                    target_dist = matched_b.distance if matched_b is not None else active[0].distance
                    promoted_prim_id = min(active, key=lambda b: abs(b.distance - target_dist)).branch_id
            else:
                # VIP -> SOM Disinhibitory Gate: keep neighbor expansion closed (0 extra tokens)
                # unless VIP salience opens the gate (burst_mode or entity-linked recall).
                do_expand = (
                    neuron is not None
                    and expand_neighbors > 0
                    and idx < expand_top_n
                    and (fired.burst_mode or bool(fired.activated_entities))
                )
                if do_expand:
                    active = [b for b in neuron._active_branches() if not b.superseded]
                    pos = next((i for i, b in enumerate(active) if b.branch_id == fired.matched_branch), None)
                    if pos is not None:
                        lo = max(0, pos - expand_neighbors)
                        hi = min(len(active), pos + expand_neighbors + 1)
                        # Problem #4: if expanding into an [assistant] chunked reply, include up to 3 contiguous chunks
                        if idx == 0 and hi < len(active) and active[min(pos + 1, len(active) - 1)].payload_text.lstrip().lower().startswith("[assistant"):
                            k = pos + 1
                            while k < len(active) and k < pos + 4 and active[k].payload_text.lstrip().lower().startswith("[assistant"):
                                k += 1
                            hi = max(hi, k)
                        branches_to_emit = active[lo:hi]
                        if idx == 0 and q_ents_lower:
                            emitted_ids = {b.branch_id for b in branches_to_emit}
                            extra = [
                                b for b in active
                                if b.branch_id not in emitted_ids and any(qe in b.payload_text.lower() for qe in q_ents_lower)
                            ]
                            branches_to_emit.extend(extra[:2])

            if not branches_to_emit:
                key = (fired.neuron_id, fired.matched_branch)
                if key not in seen:
                    seen.add(key)
                    seq = float(idx)
                    if neuron is not None:
                        matched = next((b for b in neuron.branches if b.branch_id == fired.matched_branch), None)
                        if matched is not None:
                            seq = matched.distance
                    collected.append((seq, "*", fired.recalled_date, fired.recalled_payload, fired.neuron_id))
                continue

            for b in branches_to_emit:
                key = (fired.neuron_id, b.branch_id)
                if key in seen:
                    continue
                seen.add(key)
                is_prim = (b.branch_id == fired.matched_branch) or (b.branch_id == promoted_prim_id)
                text_out = _compress_for_multi(b.payload_text, is_prim)
                if not text_out:
                    continue
                marker = "*" if is_prim else " "
                collected.append((b.distance, marker, b.event_date, text_out, fired.neuron_id))

        # Prioritize direct * matched hits first so long neighbors never crowd out core memories,
        # then add neighbor context within remaining budget, and emit chronologically.
        primaries = [item for item in collected if item[1] == "*"]
        neighbors = [item for item in collected if item[1] != "*"]

        selected_items: List[Tuple[float, str, str, str, str]] = []
        total_chars = 0
        chars_per_sess: Dict[str, int] = {}
        max_per_sess = (
            max(720, eff_max_chars // 7)
            if (is_multi_ctx or is_temp_ctx)
            else (max(1300, eff_max_chars // 3) if is_pref_ctx else eff_max_chars)
        )

        def _format_entry(marker: str, date_str: str, text: str) -> str:
            t = text
            if marker != "*" and t.lower().startswith("[assistant"):
                t = t[:480] + ("..." if len(t) > 480 else "")
            if is_multi_ctx or is_temp_ctx:
                t = re.sub(r"\[(user|assistant)\s*\|\s*[^\]]+\]\s*", lambda m: "[u] " if m.group(1).lower() == "user" else "[a] ", t, count=1)
                return f"{marker} {t}"
            if date_str and date_str not in t[:60]:
                return f"{marker} [{date_str}] {t}"
            return f"{marker} {t}"

        for item in primaries:
            entry = _format_entry(item[1], item[2], item[3])
            if total_chars + len(entry) > eff_max_chars and selected_items:
                break
            selected_items.append((item[0], item[1], item[2], entry, item[4]))
            total_chars += len(entry)
            chars_per_sess[item[4]] = chars_per_sess.get(item[4], 0) + len(entry)

        if (is_multi_ctx or is_temp_ctx or is_pref_ctx) and neighbors:
            # Round-robin across sessions so no single noisy session starves others
            by_nid: Dict[str, List[Tuple[float, str, str, str, str]]] = {}
            nid_order: List[str] = []
            for item in neighbors:
                if item[4] not in by_nid:
                    by_nid[item[4]] = []
                    nid_order.append(item[4])
                by_nid[item[4]].append(item)
            if is_temp_ctx:
                _event_re = re.compile(r"\b(just\s+(?:finished|started|got|went|attended|bought|baked|saw|visited)|ago|yesterday|today|last\s+\w+)\b", re.IGNORECASE)
                for nid in nid_order:
                    by_nid[nid].sort(key=lambda it: (0 if (_event_re.search(it[3]) or temp_cue_re.search(it[3])) else 1, it[0]))
            ordered_neighbors: List[Tuple[float, str, str, str, str]] = []
            pos = 0
            while True:
                added = False
                for nid in nid_order:
                    if pos < len(by_nid[nid]):
                        ordered_neighbors.append(by_nid[nid][pos])
                        added = True
                if not added:
                    break
                pos += 1
        else:
            ordered_neighbors = neighbors

        deferred_neighbors: List[Tuple[float, str, str, str, str]] = []
        for item in ordered_neighbors:
            entry = _format_entry(item[1], item[2], item[3])
            if total_chars + len(entry) > eff_max_chars:
                continue
            if (is_multi_ctx or is_temp_ctx or is_pref_ctx) and chars_per_sess.get(item[4], 0) + len(entry) > max_per_sess:
                deferred_neighbors.append((item[0], item[1], item[2], entry, item[4]))
                continue
            selected_items.append((item[0], item[1], item[2], entry, item[4]))
            total_chars += len(entry)
            chars_per_sess[item[4]] = chars_per_sess.get(item[4], 0) + len(entry)

        # Pass 2: use any remaining budget after fair per-session allocation
        for seq_i, mk_i, dt_i, entry_i, nid_i in deferred_neighbors:
            if total_chars + len(entry_i) > eff_max_chars:
                continue
            selected_items.append((seq_i, mk_i, dt_i, entry_i, nid_i))
            total_chars += len(entry_i)

        # Chronological order so newer updates appear last; group by session in multi-session mode
        selected_items.sort(key=lambda item: item[0])
        if (is_multi_ctx or is_temp_ctx) and selected_items:
            lines: List[str] = []
            by_sess: Dict[str, List[str]] = {}
            sess_dates: Dict[str, str] = {}
            sess_order: List[str] = []
            for _, _, date_str, entry, nid in selected_items:
                if nid not in by_sess:
                    by_sess[nid] = []
                    sess_dates[nid] = date_str
                    sess_order.append(nid)
                by_sess[nid].append(entry)
            for s_idx, nid in enumerate(sess_order, 1):
                d_str = sess_dates.get(nid)
                if not d_str:
                    # Recover date from original branch if event_date wasn't passed separately
                    n_obj = self.neurons.get(nid)
                    if n_obj is not None:
                        for br in n_obj._active_branches():
                            m_d = re.search(r"\[(?:user|assistant)\s*\|\s*([^\]]+)\]", br.payload_text, re.IGNORECASE)
                            if m_d:
                                d_str = m_d.group(1).strip()
                                break
                d_hdr = f" | {d_str}" if d_str else ""
                lines.append(f"[Session {s_idx}: {nid}{d_hdr}]")
                lines.extend(by_sess[nid])
        else:
            lines = [item[3] for item in selected_items]
        if wake_result.conflicts:
            lines.append("Note: Conflicting memories detected -> " + "; ".join(wake_result.conflicts))

        return "\n".join(lines) if lines else "(No relevant memories found.)"

    @staticmethod
    def _distill_semantic_gist(text: str) -> Optional[Tuple[str, str]]:
        """CLS Sleep Replay: distills declarative user preferences/habits into (slot, concise_gist)."""
        cleaned = text.strip()
        if not cleaned:
            return None
        if cleaned.startswith("["):
            end = cleaned.find("]")
            if end != -1:
                if cleaned[1:end].lower().startswith("assistant"):
                    return None
                cleaned = cleaned[end + 1 :].strip()
        pref_cues = (
            "i'm interested in ", "i am interested in ", "i prefer ", "i love ",
            "i like ", "my favorite ", "i've been ", "i moved to ", "i live in ",
            "i recently ", "i just got ", "i bought ", "i'm considering ",
            "i found that ", "i use ", "i'm trying to ",
        )
        sents = re.split(r"(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)(?<=[.!?])\s+", cleaned)
        matched_sents: List[str] = []
        for s in sents:
            s_clean = s.strip()
            if not s_clean or "?" in s_clean or len(s_clean) < 12:
                continue
            s_low = s_clean.lower()
            if any(cue in s_low for cue in pref_cues):
                matched_sents.append(s_clean)
        if not matched_sents:
            return None
        gist = " ".join(matched_sents[:2])[:260].strip()
        slot = HumanBrain._extract_auto_slot(gist) or "user_preference"
        return slot, f"[Semantic Memory] {gist}"

    def sleep_all(self) -> Dict[str, object]:
        """Runs glial & CLS sleep consolidation: distills episodic gists, prunes weak/superseded, resets fatigue."""
        distilled_items: List[Tuple[DendriticBranch, str, str]] = []
        existing_neo = self.neurons.get("neocortex_semantic")
        existing_gists = (
            {b.payload_text.lower() for b in existing_neo._active_branches() if not b.superseded}
            if existing_neo is not None
            else set()
        )

        for nid, neuron in list(self.neurons.items()):
            if nid == "neocortex_semantic":
                continue
            for b in neuron._active_branches():
                if b.superseded or not b.weights or b.slot:
                    continue
                distilled = self._distill_semantic_gist(b.payload_text)
                if distilled is not None:
                    slot_name, gist_text = distilled
                    if gist_text.lower() not in existing_gists:
                        distilled_items.append((b, slot_name, gist_text))
                        existing_gists.add(gist_text.lower())

        if distilled_items:
            neocortex = self._get_or_spawn("neocortex_semantic", role="semantic")
            for b, slot_name, gist_text in distilled_items:
                neocortex.branches.append(
                    DendriticBranch(
                        branch_id=neocortex._alloc_id(),
                        context_tag="semantic",
                        weights=list(b.weights),
                        raw_weights=list(b.weights),
                        payload_text=gist_text,
                        event_date=b.event_date,
                        distance=b.distance,
                        slot=slot_name if slot_name != "user_preference" else "",
                        fly_mask=b.fly_mask,
                        trapped_ampa=0.70,
                        rab11_reserve=0.60,
                        kibra_locked=True,
                        pka_calcineurin_tag="LTP_CAPTURE",
                    )
                )

        reports = {nid: n.sleep_consolidate() for nid, n in self.neurons.items()}

        # Sharp-Wave Ripple (SWR) Sleep Replay: strengthen Hebbian links between neurons
        # that hold strongly confirmed memories in the same context/episode.
        confirmed_nids = [
            nid
            for nid, n in self.neurons.items()
            if any(b.kibra_locked and not b.superseded and not b.shunted for b in n._active_branches())
        ]
        swr_replays = 0
        for i, nid_a in enumerate(confirmed_nids[:8]):
            for nid_b in confirmed_nids[i + 1 : 8]:
                na, nb = self.neurons[nid_a], self.neurons[nid_b]
                if na.role == nb.role and na.role != "general":
                    na.hebbian_links[nid_b] = round(min(1.0, na.hebbian_links.get(nid_b, 0.0) + 0.10), 3)
                    nb.hebbian_links[nid_a] = round(min(1.0, nb.hebbian_links.get(nid_a, 0.0) + 0.10), 3)
                    swr_replays += 1

        if "neocortex_semantic" in self.neurons:
            self.neurons["neocortex_semantic"].update_centroid()
        self._rebuild_entity_index()
        self._save_state()
        return {
            "neurons_slept": len(reports),
            "distilled_semantic": len(distilled_items),
            "swr_replays": swr_replays,
            "reports": reports,
        }
