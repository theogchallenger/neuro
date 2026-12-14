"""Multi-Neuron DigitalBrain: SQLite persistence, Spreading Activation, kWTA, and Hebbian wiring."""

import json
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .embedder import BaseEmbedder
from .neuron import DigitalNeuron

CONSOLIDATOR_PROMPT = """You are the Hippocampus memory extractor for a DigitalBrain.
Given a user's message and any currently active memory neurons, decide if there are DURABLE facts, preferences, goals, or state updates worth saving as ATOMIC 1-fact neurons.

Rules:
- If the message is chatter, a pure question, or a temporary one-off reminder already covered (e.g. "hi", "where do I live?", "keep your answer brief" when format preference is already known), return {"save": false}.
- Split multi-part statements into SEPARATE atomic neurons (e.g., frontend vs database) so updating one NEVER deletes the other!
- Use specific slots like "city", "frontend", "database", "backend", "response_format", "project", or "" for unique events.
- For each neuron, include "cues": 4-6 short natural trigger concepts (e.g. for city: "home, location, city, address, near me, local"; for frontend: "frontend framework, UI, web app, Next.js"; for database: "database, DB, storage, SQL").

Return ONLY valid JSON:
{
  "save": true,
  "neurons": [
    {
      "neuron_id": "short_snake_case_id",
      "content": "Concise 1-line fact in third person",
      "cues": "comma-separated related concepts",
      "slot": "specific_slot_or_empty",
      "link_to": ["optional_related_neuron_id"]
    }
  ]
}"""


@dataclass
class BrainWakeResult:
    """Observable result of stimulating the entire DigitalBrain with one message."""

    query: str
    active_neurons: List[DigitalNeuron]
    suppressed_count: int
    total_neurons: int
    scores: Dict[str, float] = field(default_factory=dict)
    trace: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class AbsorbResult:
    """Transparent audit of what absorb() learned or superseded."""

    saved: bool
    neuron: Optional[DigitalNeuron] = None
    superseded: List[str] = field(default_factory=list)
    reason: str = ""


class DigitalBrain:
    """Sparse, stateful multi-neuron memory with kWTA competition and temporal versioning."""

    def __init__(
        self,
        embedder: BaseEmbedder,
        db_path: str = ".digital_brain.db",
        top_k: int = 3,
        fire_threshold: float = 0.45,
    ):
        self.embedder = embedder
        self.db_path = db_path
        self.top_k = max(1, top_k)
        self.fire_threshold = fire_threshold
        self.conn = sqlite3.connect(self.db_path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def _init_db(self) -> None:
        with self.conn:
            self.conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS neurons (
                    neuron_id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    slot TEXT DEFAULT '',
                    superseded INTEGER DEFAULT 0,
                    weights_json TEXT NOT NULL,
                    synapses_json TEXT NOT NULL,
                    energy REAL DEFAULT 0.0,
                    threshold REAL DEFAULT 0.65,
                    leak_rate REAL DEFAULT 0.25,
                    baseline_sim REAL DEFAULT 0.76,
                    strength REAL DEFAULT 1.0,
                    fire_count INTEGER DEFAULT 0,
                    learn_count INTEGER DEFAULT 0,
                    last_fired_at REAL
                );
                """
            )

    def _save_neuron(self, n: DigitalNeuron, slot: str = "", superseded: bool = False) -> None:
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO neurons (
                    neuron_id, content, slot, superseded, weights_json, synapses_json,
                    energy, threshold, leak_rate, baseline_sim, strength,
                    fire_count, learn_count, last_fired_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(neuron_id) DO UPDATE SET
                    content=excluded.content,
                    slot=excluded.slot,
                    superseded=excluded.superseded,
                    weights_json=excluded.weights_json,
                    synapses_json=excluded.synapses_json,
                    energy=excluded.energy,
                    strength=excluded.strength,
                    fire_count=excluded.fire_count,
                    learn_count=excluded.learn_count,
                    last_fired_at=excluded.last_fired_at
                """,
                (
                    n.neuron_id,
                    n.content,
                    slot,
                    1 if superseded else 0,
                    json.dumps(n.weights),
                    json.dumps(n.synapses),
                    n.energy,
                    n.threshold,
                    n.leak_rate,
                    n.baseline_sim,
                    n.strength,
                    n.fire_count,
                    n.learn_count,
                    n.last_fired_at,
                ),
            )

    def _load_active_neurons(self) -> List[DigitalNeuron]:
        rows = self.conn.execute(
            "SELECT * FROM neurons WHERE superseded = 0"
        ).fetchall()
        neurons: List[DigitalNeuron] = []
        for r in rows:
            neurons.append(
                DigitalNeuron(
                    neuron_id=r["neuron_id"],
                    content=r["content"],
                    weights=json.loads(r["weights_json"]),
                    synapses=json.loads(r["synapses_json"]),
                    energy=r["energy"],
                    threshold=r["threshold"],
                    leak_rate=r["leak_rate"],
                    baseline_sim=r["baseline_sim"],
                    strength=r["strength"],
                    fire_count=r["fire_count"],
                    learn_count=r["learn_count"],
                    last_fired_at=r["last_fired_at"] or time.time(),
                )
            )
        return neurons

    def remember(
        self,
        neuron_id: str,
        content: str,
        seed_text: Optional[str] = None,
        slot: str = "",
        link_to: Optional[List[str]] = None,
        baseline_sim: float = 0.76,
    ) -> DigitalNeuron:
        """Create/update a DigitalNeuron; if slot is set, supersede older neurons in that slot."""
        if slot:
            with self.conn:
                self.conn.execute(
                    "UPDATE neurons SET superseded = 1 WHERE slot = ? AND neuron_id != ?",
                    (slot, neuron_id),
                )

        n = DigitalNeuron(
            neuron_id=neuron_id,
            content=content,
            threshold=self.fire_threshold,
            baseline_sim=baseline_sim,
        )
        vec = self.embedder.embed(seed_text or content)
        n.learn(vec, reward=1.0)
        for target_id in (link_to or []):
            n.wire_to(target_id, boost=0.5)
        self._save_neuron(n, slot=slot, superseded=False)
        return n

    def think(self, query: str) -> BrainWakeResult:
        """Stimulate all active neurons, spread activation (+/-), apply kWTA + Hebbian wiring."""
        neurons = self._load_active_neurons()
        if not neurons:
            return BrainWakeResult(query=query, active_neurons=[], suppressed_count=0, total_neurons=0)

        now = time.time()
        for n in neurons:
            elapsed_hrs = (now - n.last_fired_at) / 3600.0
            if elapsed_hrs >= 1.0:
                n.apply_decay(elapsed_hrs)

        by_id = {n.neuron_id: n for n in neurons}
        q_vec = self.embedder.embed(query)

        # Pass 1: Direct stimulation using honest calibrated charge (never clamped to 1.0).
        scores: Dict[str, float] = {}
        raw_sims: Dict[str, float] = {}
        charges: Dict[str, float] = {}
        synaptic_inbox: Dict[str, float] = {}
        for n in neurons:
            res = n.stimulate(q_vec)
            raw_sims[n.neuron_id] = res.similarity
            charges[n.neuron_id] = res.charge
            scores[n.neuron_id] = round(res.charge, 4)
            if res.fired:
                for target_id, sig in res.emitted_signals.items():
                    synaptic_inbox[target_id] = synaptic_inbox.get(target_id, 0.0) + sig

        # Pass 2: Spreading Activation (excitatory '+' wakes neighbors; inhibitory '-' suppresses).
        syn_boosts: Dict[str, float] = {}
        for target_id, incoming in synaptic_inbox.items():
            if target_id in by_id and incoming != 0:
                target_n = by_id[target_id]
                boost = round(incoming * 0.7, 4)
                syn_boosts[target_id] = boost
                res2 = target_n.stimulate(q_vec, incoming_signal=boost)
                if incoming < 0 and not res2.fired:
                    scores[target_id] = round(max(0.0, scores.get(target_id, 0.0) + boost), 4)
                elif res2.fired:
                    scores[target_id] = round(min(1.0, max(scores.get(target_id, 0.0), charges.get(target_id, 0.0) + boost)), 4)

        # Pass 3: k-Winner-Take-All (kWTA) + Lateral Inhibition.
        candidates = [
            (nid, sc) for nid, sc in scores.items() if sc >= self.fire_threshold
        ]
        candidates.sort(key=lambda item: item[1], reverse=True)
        winners = candidates[: self.top_k]
        winner_ids = {nid for nid, _ in winners}

        # Lateral Inhibition: clamp all non-winners to 0.0 energy.
        for n in neurons:
            if n.neuron_id not in winner_ids:
                n.energy = 0.0

        # Hebbian Co-Firing: strengthen links among winners that fired together.
        winner_list = [by_id[nid] for nid, _ in winners]
        for i, n_a in enumerate(winner_list):
            for n_b in winner_list[i + 1 :]:
                n_a.wire_to(n_b.neuron_id, boost=0.1)
                n_b.wire_to(n_a.neuron_id, boost=0.1)

        # Persist updated states and build full X-Ray trace.
        trace: List[Dict[str, Any]] = []
        for n in neurons:
            nid = n.neuron_id
            sc = scores.get(nid, 0.0)
            if nid in winner_ids:
                status = "FIRED"
            elif sc >= self.fire_threshold:
                status = "SUPPRESSED_KWTA"
            else:
                status = "ASLEEP"
            trace.append({
                "neuron_id": nid,
                "content": n.content,
                "raw_sim": raw_sims.get(nid, 0.0),
                "charge": charges.get(nid, 0.0),
                "synaptic_boost": syn_boosts.get(nid, 0.0),
                "final_score": sc,
                "status": status,
            })
            row = self.conn.execute(
                "SELECT slot FROM neurons WHERE neuron_id = ?", (nid,)
            ).fetchone()
            slot = row["slot"] if row else ""
            self._save_neuron(n, slot=slot, superseded=False)

        trace.sort(key=lambda item: float(item["final_score"]), reverse=True)
        return BrainWakeResult(
            query=query,
            active_neurons=winner_list,
            suppressed_count=len(neurons) - len(winner_list),
            total_neurons=len(neurons),
            scores={nid: sc for nid, sc in winners},
            trace=trace,
        )

    def absorb_with_audit(
        self,
        message: str,
        llm_provider: Any,
        active_neurons: Optional[List[DigitalNeuron]] = None,
    ) -> AbsorbResult:
        """Autonomously extract & store/update atomic DigitalNeurons with a full audit."""
        all_active = self._load_active_neurons()
        existing_summary = [f"{n.neuron_id}: {n.content}" for n in all_active[:15]]
        active_ids = [n.neuron_id for n in (active_neurons or [])]
        prompt = (
            f"Existing Brain Memories: {existing_summary}\n"
            f"Currently Awake Neurons: {active_ids}\n"
            f"User Message: {message}"
        )
        resp = llm_provider.complete(CONSOLIDATOR_PROMPT, prompt, json_mode=True)
        raw = resp.text.strip()
        fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", raw, re.DOTALL)
        if fence:
            raw = fence.group(1)
        data = json.loads(raw)
        if not data.get("save"):
            return AbsorbResult(saved=False, reason="No durable fact/preference detected (chatter or query).")

        raw_items = data.get("neurons")
        if not isinstance(raw_items, list):
            raw_items = [data]

        superseded_contents: List[str] = []
        created_neurons: List[DigitalNeuron] = []
        all_known_ids = {n.neuron_id for n in all_active}

        for item in raw_items:
            nid = str(item.get("neuron_id") or f"mem_{int(time.time())}").strip()
            content = str(item.get("content") or message).strip()
            cues = str(item.get("cues") or "").strip()
            slot = str(item.get("slot") or "").strip().lower()
            links = [str(x) for x in (item.get("link_to") or []) if str(x) in all_known_ids or str(x) in {c.neuron_id for c in created_neurons}]

            if slot:
                old_rows = self.conn.execute(
                    "SELECT neuron_id, content FROM neurons WHERE slot = ? AND superseded = 0",
                    (slot,),
                ).fetchall()
                superseded_contents.extend(
                    f"{r['neuron_id']}: {r['content']}" for r in old_rows if r["content"] != content
                )
            else:
                existing = self.conn.execute(
                    "SELECT content FROM neurons WHERE neuron_id = ? AND superseded = 0",
                    (nid,),
                ).fetchone()
                if existing and existing["content"] != content:
                    superseded_contents.append(f"{nid}: {existing['content']}")

            seed = f"{content} ({cues})" if cues else content
            neuron = self.remember(
                neuron_id=nid,
                content=content,
                seed_text=seed,
                slot=slot,
                link_to=links,
            )
            created_neurons.append(neuron)
            all_known_ids.add(nid)

        # Wire all newly co-created cell-assembly neurons together.
        for i, n_a in enumerate(created_neurons):
            for n_b in created_neurons[i + 1 :]:
                n_a.wire_to(n_b.neuron_id, boost=0.4)
                n_b.wire_to(n_a.neuron_id, boost=0.4)
                self._save_neuron(n_a, slot=self.conn.execute("SELECT slot FROM neurons WHERE neuron_id=?", (n_a.neuron_id,)).fetchone()["slot"])
                self._save_neuron(n_b, slot=self.conn.execute("SELECT slot FROM neurons WHERE neuron_id=?", (n_b.neuron_id,)).fetchone()["slot"])

        summary_reason = ", ".join(n.neuron_id for n in created_neurons)
        return AbsorbResult(
            saved=True,
            neuron=created_neurons[0] if created_neurons else None,
            superseded=superseded_contents,
            reason=f"Saved [{summary_reason}]",
        )

    def absorb(
        self,
        message: str,
        llm_provider: Any,
        active_neurons: Optional[List[DigitalNeuron]] = None,
    ) -> Optional[DigitalNeuron]:
        """Autonomously extract & store/update a DigitalNeuron from natural text."""
        return self.absorb_with_audit(message, llm_provider, active_neurons).neuron

    def inspect_all(self) -> List[Dict[str, Any]]:
        """Return every neuron in SQLite (active and superseded) for full transparency."""
        rows = self.conn.execute(
            "SELECT neuron_id, content, slot, superseded, fire_count, strength FROM neurons"
        ).fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        self.conn.close()
