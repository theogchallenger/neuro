"""Bounded-RAM SQLite WAL + FTS5 persistent backend for Neuro MCP.

Keeps 10M+ (crore-scale) episodes on disk with O(1) incremental writes,
rare-token-first FTS5 candidate retrieval, and constant-RAM biophysical
reranking (0 LLMs, 0 pretrained models, Python stdlib sqlite3 only).
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .biophysics import ConductanceDendrite
from .sensory_cortex import RawByteDelayReceptorBank

_STOP_WORDS = frozenset({
    "what", "where", "when", "who", "whom", "whose", "which", "how", "why",
    "is", "are", "was", "were", "am", "be", "been", "being", "do", "does",
    "did", "can", "could", "will", "would", "shall", "should", "may", "might",
    "the", "a", "an", "in", "on", "at", "to", "of", "for", "from", "with",
    "by", "as", "and", "or", "but", "if", "not", "no", "my", "our", "your",
    "their", "his", "her", "its", "this", "that", "these", "those", "i", "me",
})


def _chmod_private(path: Path, mode: int = 0o600) -> None:
    try:
        os.chmod(path, mode)
    except OSError:
        pass


def _fts_tokens(text: str) -> List[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() else " " for ch in text)
    toks: List[str] = []
    seen: set[str] = set()
    for t in cleaned.split():
        if len(t) >= 2 and t not in _STOP_WORDS and t not in seen:
            seen.add(t)
            toks.append(t)
    if not toks:
        for t in cleaned.split():
            if t and t not in seen:
                seen.add(t)
                toks.append(t)
    return toks[:12]


class SQLiteNeuroStore:
    """SQLite WAL + FTS5 store with bounded-RAM biophysical reranking."""

    def __init__(self, store_path: Path, input_dim: int = 16384, syn_depression: float = 1.0) -> None:
        self.store_path = store_path
        self.input_dim = input_dim
        self.syn_depression = syn_depression
        self.receptor = RawByteDelayReceptorBank(dim=input_dim)
        self._syn_rate: Dict[int, float] = {}
        self._syn_seen: int = 0
        self._total_count: int = 0
        self._superseded_count: int = 0
        self._neg_count: int = 0
        self._in_batch: bool = False
        self.last_corrupt_backup: Optional[str] = None
        self._legacy_episodes_to_import: List[Tuple[str, str, bool]] = []
        self._con: Optional[sqlite3.Connection] = None

    def _ensure_open(self) -> sqlite3.Connection:
        if self._con is not None:
            return self._con

        if self.store_path.is_symlink():
            raise ValueError(f"Refusing symlink store path: {self.store_path}")
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.store_path.parent, 0o700)

        self._handle_existing_file_before_open()

        con = sqlite3.connect(str(self.store_path), timeout=10.0)
        _chmod_private(self.store_path, 0o600)
        try:
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA busy_timeout=5000")
            con.execute("PRAGMA temp_store=MEMORY")
            con.execute("PRAGMA cache_size=-32000")
            self._init_schema(con)
        except sqlite3.DatabaseError:
            con.close()
            self._backup_corrupt_unlocked()
            con = sqlite3.connect(str(self.store_path), timeout=10.0)
            _chmod_private(self.store_path, 0o600)
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.execute("PRAGMA busy_timeout=5000")
            con.execute("PRAGMA temp_store=MEMORY")
            con.execute("PRAGMA cache_size=-32000")
            self._init_schema(con)

        self._chmod_sidecars()
        self._con = con
        self._load_syn_stats()
        return con

    def _chmod_sidecars(self) -> None:
        _chmod_private(self.store_path, 0o600)
        for suffix in ("-wal", "-shm"):
            p = Path(str(self.store_path) + suffix)
            if p.exists():
                _chmod_private(p, 0o600)

    def _backup_corrupt_unlocked(self) -> None:
        if self.store_path.exists():
            backup_path = self.store_path.with_name(
                f"{self.store_path.name}.corrupt.{int(time.time() * 1000)}"
            )
            self.store_path.replace(backup_path)
            _chmod_private(backup_path, 0o600)
            self.last_corrupt_backup = str(backup_path)
        for suffix in ("-wal", "-shm"):
            p = Path(str(self.store_path) + suffix)
            if p.exists():
                p.unlink()

    def _handle_existing_file_before_open(self) -> None:
        if not self.store_path.exists():
            return
        with open(self.store_path, "rb") as f:
            head = f.read(16)
        if not head or head.startswith(b"SQLite format 3"):
            return

        # Either a legacy JSON v1 file or a corrupted store file
        try:
            raw_text = self.store_path.read_text(encoding="utf-8")
            data = json.loads(raw_text)
            if not isinstance(data, dict) or not isinstance(data.get("episodes"), list):
                raise ValueError("Invalid Neuro JSON store schema")
            imported: List[Tuple[str, str, bool]] = []
            for item in data["episodes"]:
                if not isinstance(item, dict):
                    continue
                txt = str(item.get("text", "")).strip()
                if txt:
                    imported.append((
                        txt,
                        str(item.get("session_id", "antigravity")),
                        bool(item.get("superseded", False)),
                    ))
            bak = self.store_path.with_name(f"{self.store_path.name}.v1.bak.{int(time.time() * 1000)}")
            self.store_path.replace(bak)
            _chmod_private(bak, 0o600)
            self._legacy_episodes_to_import = imported
        except Exception:
            self._backup_corrupt_unlocked()

    @staticmethod
    def _init_schema(con: sqlite3.Connection) -> None:
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                text TEXT NOT NULL,
                text_norm TEXT NOT NULL,
                session_id TEXT NOT NULL DEFAULT 'antigravity',
                turn_idx INTEGER NOT NULL DEFAULT 0,
                superseded INTEGER NOT NULL DEFAULT 0,
                superseded_by_id INTEGER,
                slot_key TEXT,
                neg INTEGER NOT NULL DEFAULT 0,
                seq_json TEXT NOT NULL,
                ents_json TEXT NOT NULL,
                core_tokens_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        # Safe migration for existing v0.2 SQLite DBs created before superseded_by_id
        cols = {row[1] for row in con.execute("PRAGMA table_info(episodes)").fetchall()}
        if "superseded_by_id" not in cols:
            con.execute("ALTER TABLE episodes ADD COLUMN superseded_by_id INTEGER")
        con.execute("CREATE INDEX IF NOT EXISTS idx_episodes_text_norm ON episodes(text_norm)")
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_episodes_slot_active ON episodes(slot_key, superseded) "
            "WHERE slot_key IS NOT NULL"
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS episode_sem_tags (
                tag TEXT NOT NULL,
                ep_id INTEGER NOT NULL
            )
            """
        )
        con.execute("CREATE INDEX IF NOT EXISTS idx_sem_tags_tag ON episode_sem_tags(tag, ep_id)")
        con.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts USING fts5(
                text,
                content='episodes',
                content_rowid='id',
                tokenize='unicode61'
            )
            """
        )
        con.execute(
            """
            CREATE TRIGGER IF NOT EXISTS episodes_ai AFTER INSERT ON episodes BEGIN
                INSERT INTO episodes_fts(rowid, text) VALUES (new.id, new.text);
            END
            """
        )
        con.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS episodes_fts_vocab
            USING fts5vocab(episodes_fts, row)
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS syn_stats (
                syn_idx INTEGER PRIMARY KEY,
                rate REAL NOT NULL
            )
            """
        )
        con.execute(
            """
            CREATE TABLE IF NOT EXISTS meta_kv (
                k TEXT PRIMARY KEY,
                v TEXT NOT NULL
            )
            """
        )
        con.commit()

    def _load_syn_stats(self) -> None:
        con = self._ensure_open()
        kv = dict(con.execute("SELECT k, v FROM meta_kv").fetchall())
        self._syn_seen = int(kv.get("syn_seen", 0))
        if "total_count" in kv:
            self._total_count = int(kv["total_count"])
            self._superseded_count = int(kv.get("superseded_count", 0))
            self._neg_count = int(kv.get("neg_count", 0))
        else:
            self._total_count = int(con.execute("SELECT COUNT(*) FROM episodes").fetchone()[0])
            self._superseded_count = int(con.execute("SELECT COUNT(*) FROM episodes WHERE superseded = 1").fetchone()[0])
            self._neg_count = int(con.execute("SELECT COUNT(*) FROM episodes WHERE neg = 1 AND superseded = 0").fetchone()[0])
        self._syn_rate = {
            int(idx): float(rate)
            for idx, rate in con.execute("SELECT syn_idx, rate FROM syn_stats").fetchall()
        }

    def begin_batch(self) -> None:
        self._ensure_open()
        self._in_batch = True

    def end_batch(self) -> None:
        if self._in_batch and self._con is not None:
            self._con.execute(
                """
                INSERT INTO meta_kv(k, v) VALUES
                    ('syn_seen', ?),
                    ('total_count', ?),
                    ('superseded_count', ?),
                    ('neg_count', ?)
                ON CONFLICT(k) DO UPDATE SET v = excluded.v
                """,
                (str(self._syn_seen), str(self._total_count), str(self._superseded_count), str(self._neg_count)),
            )
            self._con.commit()
            self._chmod_sidecars()
        self._in_batch = False

    def refresh_syn_stats(self) -> None:
        self._load_syn_stats()

    def pop_legacy_episodes(self) -> List[Tuple[str, str, bool]]:
        items = self._legacy_episodes_to_import
        self._legacy_episodes_to_import = []
        return items

    def has_text(self, text: str) -> bool:
        con = self._ensure_open()
        row = con.execute("SELECT 1 FROM episodes WHERE text_norm = ? LIMIT 1", (text,)).fetchone()
        return row is not None

    def counts(self) -> Tuple[int, int]:
        self._ensure_open()
        return self._total_count, self._superseded_count

    def has_active_negations(self) -> bool:
        self._ensure_open()
        return self._neg_count > 0

    def insert_episode(
        self,
        text: str,
        session_id: str,
        superseded: bool,
        slot_key: Optional[str],
        neg: bool,
        seq: List[str],
        ents: set[str],
        core_tokens: set[str],
        sem_tags: set[str],
    ) -> int:
        con = self._ensure_open()
        nz = self.receptor.encode_sparse(text)
        if not nz:
            return -1

        self._syn_seen += 1
        syn_updates: List[Tuple[int, float]] = []
        for i, v in nz:
            av = abs(v)
            self._syn_rate[i] = self._syn_rate.get(i, 0.0) + av
            syn_updates.append((i, av))

        turn_idx = self._total_count
        cur = con.execute(
            """
            INSERT INTO episodes(
                text, text_norm, session_id, turn_idx, superseded,
                slot_key, neg, seq_json, ents_json, core_tokens_json, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                text,
                text,
                session_id,
                turn_idx,
                1 if superseded else 0,
                slot_key,
                1 if neg else 0,
                json.dumps(seq),
                json.dumps(sorted(ents)),
                json.dumps(sorted(core_tokens)),
                time.time(),
            ),
        )
        ep_id = int(cur.lastrowid)
        self._total_count += 1
        if superseded:
            self._superseded_count += 1
        elif neg:
            self._neg_count += 1

        if not superseded and sem_tags:
            con.executemany(
                "INSERT INTO episode_sem_tags(tag, ep_id) VALUES (?, ?)",
                [(tag, ep_id) for tag in sem_tags],
            )

        con.executemany(
            """
            INSERT INTO syn_stats(syn_idx, rate) VALUES (?, ?)
            ON CONFLICT(syn_idx) DO UPDATE SET rate = rate + excluded.rate
            """,
            syn_updates,
        )
        if not self._in_batch:
            con.execute(
                """
                INSERT INTO meta_kv(k, v) VALUES
                    ('syn_seen', ?),
                    ('total_count', ?),
                    ('superseded_count', ?),
                    ('neg_count', ?)
                ON CONFLICT(k) DO UPDATE SET v = excluded.v
                """,
                (str(self._syn_seen), str(self._total_count), str(self._superseded_count), str(self._neg_count)),
            )
            con.commit()
            self._chmod_sidecars()
        return ep_id

    def mark_superseded(self, ep_ids: List[int], replaced_by: Optional[int] = None) -> None:
        if not ep_ids:
            return
        con = self._ensure_open()
        placeholders = ",".join("?" for _ in ep_ids)
        rows = con.execute(
            f"SELECT id, neg FROM episodes WHERE id IN ({placeholders}) AND superseded = 0",
            ep_ids,
        ).fetchall()
        if not rows:
            return
        if replaced_by is not None:
            con.execute(
                f"UPDATE episodes SET superseded = 1, superseded_by_id = ? WHERE id IN ({placeholders})",
                (replaced_by, *ep_ids),
            )
        else:
            con.execute(f"UPDATE episodes SET superseded = 1 WHERE id IN ({placeholders})", ep_ids)
        self._superseded_count += len(rows)
        self._neg_count = max(0, self._neg_count - sum(1 for _, n in rows if n))
        if not self._in_batch:
            con.execute(
                """
                INSERT INTO meta_kv(k, v) VALUES ('superseded_count', ?), ('neg_count', ?)
                ON CONFLICT(k) DO UPDATE SET v = excluded.v
                """,
                (str(self._superseded_count), str(self._neg_count)),
            )
            con.commit()

    def resolve_ca3_target(self, old_id: int) -> Optional[Dict[str, Any]]:
        """Follows persisted CA3 Hebbian reconsolidation chain (E1 -> E2 -> ... -> active)."""
        con = self._ensure_open()
        cur_id: Optional[int] = old_id
        for _ in range(12):
            row = con.execute(
                "SELECT id, turn_idx, text, superseded, superseded_by_id FROM episodes WHERE id = ?",
                (cur_id,),
            ).fetchone()
            if not row:
                return None
            eid, turn_idx, text, sup, next_id = row
            if not sup:
                return {"ep_idx": int(eid), "turn_idx": int(turn_idx), "text": str(text)}
            if next_id is None or int(next_id) == int(eid):
                return None
            cur_id = int(next_id)
        return None

    def walk_historical_chain(self, start_id: int) -> List[Dict[str, Any]]:
        """Follows superseded_by_id links forward through historical (superseded=1) states."""
        con = self._ensure_open()
        out: List[Dict[str, Any]] = []
        cur_id: Optional[int] = start_id
        seen: set[int] = {start_id}
        for _ in range(12):
            row = con.execute("SELECT superseded_by_id FROM episodes WHERE id = ?", (cur_id,)).fetchone()
            if not row or row[0] is None:
                break
            nxt = int(row[0])
            if nxt in seen:
                break
            seen.add(nxt)
            nrow = con.execute(
                "SELECT id, turn_idx, text, superseded FROM episodes WHERE id = ?",
                (nxt,),
            ).fetchone()
            if not nrow or not nrow[3]:
                break
            out.append({"neuron_id": int(nrow[0]), "turn_idx": int(nrow[1]), "text": str(nrow[2])})
            cur_id = nxt
        return out

    def get_active_by_slot(self, slot_key: str) -> List[Dict[str, Any]]:
        con = self._ensure_open()
        rows = con.execute(
            """
            SELECT id, text, ents_json
            FROM episodes
            WHERE slot_key = ? AND superseded = 0
            """,
            (slot_key,),
        ).fetchall()
        return [
            {
                "id": int(r[0]),
                "text": str(r[1]),
                "ents": set(json.loads(r[2])),
            }
            for r in rows
        ]

    def get_active_by_sem_tags(self, tags: set[str], limit: int = 150) -> List[Dict[str, Any]]:
        if not tags:
            return []
        con = self._ensure_open()
        placeholders = ",".join("?" for _ in tags)
        rows = con.execute(
            f"""
            SELECT DISTINCT e.id, e.text
            FROM episode_sem_tags st
            JOIN episodes e ON e.id = st.ep_id
            WHERE st.tag IN ({placeholders}) AND e.superseded = 0
            LIMIT ?
            """,
            (*sorted(tags), limit),
        ).fetchall()
        return [{"ep_idx": int(r[0]), "text": str(r[1])} for r in rows]

    def _select_fts_candidates(
        self,
        query: str,
        total_docs: int,
        candidate_limit: int,
        superseded_flag: int = 0,
    ) -> List[Tuple[Any, ...]]:
        con = self._ensure_open()
        toks = _fts_tokens(query)
        if not toks:
            return []

        # Lookup document frequencies in O(log V) via fts5vocab to avoid ubiquitous-word scans
        placeholders = ",".join("?" for _ in toks)
        df_rows = con.execute(
            f"SELECT term, doc FROM episodes_fts_vocab WHERE term IN ({placeholders})",
            toks,
        ).fetchall()
        df_map = {str(term): int(doc) for term, doc in df_rows}
        present = [(df_map[t], t) for t in toks if df_map.get(t, 0) > 0]
        if not present:
            return []

        present.sort()  # rarest first
        ubiq_cutoff = max(5_000, int(total_docs * 0.02))
        rare_toks = [t for df, t in present if df <= ubiq_cutoff]

        cols = (
            "e.id, e.turn_idx, e.text, e.neg, e.seq_json, e.ents_json, e.core_tokens_json"
        )
        if rare_toks:
            q_expr = " OR ".join(f'"{t}"' for t in rare_toks[:8])
            rows = con.execute(
                f"""
                SELECT {cols}
                FROM episodes_fts f
                JOIN episodes e ON e.id = f.rowid
                WHERE episodes_fts MATCH ? AND e.superseded = ?
                ORDER BY bm25(episodes_fts)
                LIMIT ?
                """,
                (q_expr, superseded_flag, candidate_limit),
            ).fetchall()
            if rows:
                return rows

        # If all query tokens are ubiquitous, intersect the 2-3 rarest tokens with AND first
        and_expr = " AND ".join(f'"{t}"' for _, t in present[:3])
        rows = con.execute(
            f"""
            SELECT {cols}
            FROM episodes_fts f
            JOIN episodes e ON e.id = f.rowid
            WHERE episodes_fts MATCH ? AND e.superseded = ?
            LIMIT ?
            """,
            (and_expr, superseded_flag, candidate_limit),
        ).fetchall()
        if rows:
            return rows

        # Bounded fallback on single rarest token
        rarest_expr = f'"{present[0][1]}"'
        return con.execute(
            f"""
            SELECT {cols}
            FROM episodes_fts f
            JOIN episodes e ON e.id = f.rowid
            WHERE episodes_fts MATCH ? AND e.superseded = ?
            LIMIT ?
            """,
            (rarest_expr, superseded_flag, candidate_limit),
        ).fetchall()

    def select_fts_rows_for_tokens(
        self,
        tokens: List[str],
        limit: int = 150,
        superseded_flag: int = 0,
    ) -> List[Tuple[int, int, str]]:
        """Direct FTS5 lookup for pre-expanded Neocortex neighbor tokens."""
        if not tokens:
            return []
        con = self._ensure_open()
        q_expr = " OR ".join(f'"{t}"' for t in tokens[:48])
        rows = con.execute(
            """
            SELECT e.id, e.turn_idx, e.text
            FROM episodes_fts f
            JOIN episodes e ON e.id = f.rowid
            WHERE episodes_fts MATCH ? AND e.superseded = ?
            ORDER BY bm25(episodes_fts)
            LIMIT ?
            """,
            (q_expr, superseded_flag, limit),
        ).fetchall()
        return [(int(r[0]), int(r[1]), str(r[2])) for r in rows]

    def recall_candidates(
        self,
        query: str,
        top_k: int = 12,
        candidate_limit: int = 150,
        superseded_flag: int = 0,
    ) -> List[Dict[str, Any]]:
        total_docs, _ = self.counts()
        if total_docs == 0 or not query.strip():
            return []

        rows = self._select_fts_candidates(
            query, total_docs, max(candidate_limit, top_k * 4), superseded_flag=superseded_flag
        )
        if not rows:
            return []

        q_nz = self.receptor.encode_sparse(query)
        if not q_nz:
            return []

        seen = max(self._syn_seen, 1)
        q_dep: List[Tuple[int, float]] = []
        for i, val in q_nz:
            rate = self._syn_rate.get(i, 0.0) / seen
            gain = 1.0 / (1.0 + self.syn_depression * 50.0 * rate)
            q_dep.append((i, val * gain))
        qn = math.sqrt(sum(v * v for _, v in q_dep)) or 1.0
        q_map = {i: v / qn for i, v in q_dep}

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ep_id, turn_idx, text, neg, seq_json, ents_json, core_json in rows:
            ep_nz = self.receptor.encode_sparse(str(text))
            if not ep_nz:
                continue
            en = math.sqrt(sum(v * v for _, v in ep_nz)) or 1.0
            dot = sum(q_map.get(i, 0.0) * (v / en) for i, v in ep_nz)
            if dot <= 0.0:
                continue
            d = ConductanceDendrite()
            res = d.step(ampa_in=0.12 * dot, nmda_in=0.08 * dot, dt_ms=4.0)
            mv = float(res["v_mv"] - d.v_rest)
            scored.append((
                mv,
                {
                    "ep_idx": int(ep_id),
                    "turn_idx": int(turn_idx),
                    "score_mv": mv,
                    "text": str(text),
                    "neg": bool(neg),
                    "seq": json.loads(seq_json),
                    "ents": set(json.loads(ents_json)),
                    "core_tokens": set(json.loads(core_json)),
                },
            ))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def reset(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None
        for p in (
            self.store_path,
            Path(str(self.store_path) + "-wal"),
            Path(str(self.store_path) + "-shm"),
        ):
            if p.exists():
                p.unlink()
        self._syn_rate = {}
        self._syn_seen = 0
        self._legacy_episodes_to_import = []

    def close(self) -> None:
        if self._con is not None:
            self._con.close()
            self._con = None
