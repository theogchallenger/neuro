"""
Neuro v10 Real-Time Visual Server (stdlib HTTP + JSON, zero extra installs)
---------------------------------------------------------------------------
Starts COMPLETELY EMPTY (blank-slate) on purpose!
Exposes the exact behind-the-scenes state of NeuroEngine (v10) in real time:
  - GET  /               -> index.html (real-time visual lab)
  - GET  /api/state      -> full live neuron graph, index keys, lifetime stats, threshold
  - POST /api/ingest     -> converts & saves raw memory, returns token-by-token breakdown + graph delta
  - POST /api/recall     -> runs real Split CA3/CA1 recall, returns complete firing trace & latency
  - POST /api/reset      -> requires {"confirm": true}; clears all memories back to blank-slate (returns 400 otherwise)
"""
import json
import math
import os
import queue
import sys
import threading
import time
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .neuro_engine import NeuroEngine, tokenize_clean, char_prefix_match_fast, DEFAULT_STATE_PATH as STATE_FULL

APP_DIR = os.path.dirname(os.path.abspath(__file__))
INDEX_HTML = os.path.join(APP_DIR, "index.html")
EVENT_LOG_DIR = os.path.expanduser("~/.neuro")
EVENT_LOG_PATH = os.path.join(EVENT_LOG_DIR, "live_events.jsonl")

SUB_LOCK = threading.Lock()
SUBSCRIBERS = []


def broadcast_event(event_type: str, payload: dict, source: str = "ui"):
    """Push any Neuro event live to ALL connected browser tabs via SSE + private log (~/.neuro/live_events.jsonl)."""
    envelope = {
        "event": event_type,
        "source": source,
        "ts": time.time(),
        "data": payload,
    }
    try:
        os.makedirs(EVENT_LOG_DIR, mode=0o700, exist_ok=True)
        try:
            os.chmod(EVENT_LOG_DIR, 0o700)
        except OSError:
            pass
        # Never persist the full memories array repeatedly in the event log (#75)
        log_data = payload
        if event_type == "ingest" and isinstance(payload, dict) and "memories" in payload:
            log_data = {k: v for k, v in payload.items() if k != "memories"}
        log_env = {"event": event_type, "source": source, "ts": envelope["ts"], "data": log_data}
        fd = os.open(EVENT_LOG_PATH, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_env) + "\n")
        try:
            os.chmod(EVENT_LOG_PATH, 0o600)
        except OSError:
            pass
    except OSError:
        pass
    msg = json.dumps(envelope)
    with SUB_LOCK:
        dead = []
        for q in SUBSCRIBERS:
            try:
                q.put_nowait(msg)
            except queue.Full:
                dead.append(q)
        for q in dead:
            SUBSCRIBERS.remove(q)


class InstrumentedNeuroEngine(NeuroEngine):
    """Same exact Neuro v10 math, with full behind-the-scenes telemetry returned."""

    def ingest_with_trace(self, text: str, speaker="", date_time="", raw_context=""):
        t0 = time.perf_counter()
        before_n = len(self.packets)
        before_keys = len(self.pref_postings)
        self.ingest_packet(
            text=text,
            speaker=speaker,
            date_time=date_time,
            raw_context=raw_context,
            conv_id="live",
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if len(self.packets) == before_n:
            return {"status": "duplicate_or_empty", "elapsed_ms": round(elapsed_ms, 3)}

        pkt = self.packets[-1]
        toks_info = []
        for tok in sorted(pkt["obs_tset"], key=lambda w: self.life_imp(w), reverse=True):
            toks_info.append({
                "token": tok,
                "imp": round(self.life_imp(tok), 3),
                "df": int(self.life_df.get(tok, 0)),
                "role": "anchor" if self.life_imp(tok) >= 0.48 else "glue",
                "prefix3": tok[:3] if len(tok) >= 3 else tok,
            })

        return {
            "status": "saved",
            "elapsed_ms": round(elapsed_ms, 3),
            "new_keys_added": len(self.pref_postings) - before_keys,
            "packet": {
                "id": pkt["id"],
                "order": pkt["order"],
                "date_time": pkt["date_time"],
                "speaker": pkt["speaker"],
                "raw": pkt["raw"],
                "text": pkt["text"],
                "tokens": toks_info,
                "energy": round(sum(t["imp"] for t in toks_info), 3),
            },
            "graph": self.build_graph(),
        }

    def recall_with_trace(self, query: str, top_k=5, thresh=0.65, mode="auto"):
        t0 = time.perf_counter()
        qt = list(dict.fromkeys(tokenize_clean(query)))
        if not qt:
            return {
                "query": query,
                "accepted": False,
                "reason": "Empty query after tokenization.",
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "query_tokens": [],
                "prefix_keys": [],
                "candidates_checked": 0,
                "total_neurons": len(self.packets),
                "candidates": [],
                "confidence": 0.0,
                "threshold": thresh,
                "margin": 0.0,
                "verdict": "ABSTAIN",
            }

        qw = {t: self.life_imp(t) for t in qt}
        qw2 = {t: v * v for t, v in qw.items()}
        qw3 = {t: v * v * v for t, v in qw.items()}
        q_lin_tot = max(sum(qw.values()), 1e-9)
        q2_tot = max(sum(qw2.values()), 1e-9)
        q3_tot = max(sum(qw3.values()), 1e-9)
        qloc = {t: self.local_imp(t) for t in qt}
        qloc_tot = max(sum(qloc.values()), 1e-9)
        avg_len = self.total_dual_len / max(len(self.packets), 1)

        q_tok_info = [
            {
                "token": t,
                "imp": round(qw[t], 3),
                "df": int(self.life_df.get(t, 0)),
                "role": "anchor" if qw[t] >= 0.48 else "glue",
                "prefix3": t[:3] if len(t) >= 3 else t,
            }
            for t in sorted(qt, key=lambda w: qw[w], reverse=True)
        ]

        # Step 2: Fast prefix inverted-index lookup
        prefix_keys = []
        cand_ids = set()
        for t in qt:
            key = t[:3] if len(t) >= 3 else t
            ids = self.pref_postings.get(key, set())
            if key not in [pk["key"] for pk in prefix_keys]:
                prefix_keys.append({"key": key, "token": t, "hits": len(ids)})
            if ids:
                cand_ids |= ids

        scored = []
        k1, b = 1.2, 0.35
        for pid in cand_ids:
            p = self.packets[pid]
            dmw = {}
            match_detail = {}
            for t in qt:
                s = char_prefix_match_fast(t, p["dual_tset"], p["dual_pmap"])
                if s > 0.0:
                    dmw[t] = s
                    match_detail[t] = "exact" if s == 1.0 else f"prefix({s:.2f})"
            if not dmw:
                continue

            norm_f = 1.0 - b + b * (p["dual_len"] / max(avg_len, 1.0))
            bm_num = 0.0
            for t, ms in dmw.items():
                fv = p["dual_tf"].get(t, 1) * ms
                bm_num += qw[t] * ((fv * (k1 + 1.0)) / (fv + k1 * norm_f))
            r_bm = bm_num / q_lin_tot
            r_loc = sum(qloc[t] * ms for t, ms in dmw.items()) / qloc_tot
            r_quad = sum(qw2[t] * ms for t, ms in dmw.items()) / q2_tot
            rank_score = 0.45 * r_bm + 0.35 * r_loc + 0.20 * r_quad

            omw = {}
            for t in qt:
                s = char_prefix_match_fast(t, p["obs_tset"], p["obs_pmap"])
                if s > 0.0:
                    omw[t] = s
            g_obs_quad = sum(qw2[t] * ms for t, ms in omw.items()) / q2_tot
            g_obs_cub = sum(qw3[t] * ms for t, ms in omw.items()) / q3_tot
            g_dual_quad = r_quad
            matched = sorted(omw.keys(), key=lambda w: qw[w], reverse=True)
            missed = sorted([t for t in qt if t not in omw], key=lambda w: qw[w], reverse=True)

            scored.append({
                "id": p["id"],
                "order": p["order"],
                "date_time": p["date_time"],
                "speaker": p["speaker"],
                "text": p["text"],
                "raw": p["raw"],
                "rank_score": rank_score,
                "r_bm": r_bm,
                "r_loc": r_loc,
                "g_obs_quad": g_obs_quad,
                "g_obs_cub": g_obs_cub,
                "g_dual_quad": g_dual_quad,
                "matched": matched,
                "missed": missed,
                "match_detail": match_detail,
            })

        scored.sort(key=lambda x: x["rank_score"], reverse=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if not scored:
            return {
                "query": query,
                "mode": mode,
                "accepted": False,
                "verdict": "ABSTAIN",
                "reason": "No neuron matched any query token or 3-char prefix.",
                "latency_ms": round(elapsed_ms, 3),
                "query_tokens": q_tok_info,
                "prefix_keys": prefix_keys,
                "candidates_checked": len(cand_ids),
                "total_neurons": len(self.packets),
                "candidates": [],
                "confidence": 0.0,
                "threshold": thresh,
                "margin": 0.0,
                "gate_terms": {"obs_imp2": 0.0, "obs_imp3": 0.0, "dual_imp2": 0.0, "margin_bonus": 0.0},
                "winner": None,
            }

        best = scored[0]
        second_r = scored[1]["rank_score"] if len(scored) > 1 else 0.0
        margin = max(0.0, best["rank_score"] - second_r)

        t_obs2 = 0.45 * best["g_obs_quad"]
        t_obs3 = 0.40 * best["g_obs_cub"]
        t_dual2 = 0.05 * best["g_dual_quad"]
        t_marg = 0.12 * margin
        conf = t_obs2 + t_obs3 + t_dual2 + t_marg
        accepted = conf >= thresh

        winner = best
        if mode in ("latest", "earliest") and accepted:
            floor = best["g_obs_quad"] * 0.90
            close = [r for r in scored if r["g_obs_quad"] >= floor and r["g_obs_quad"] >= 0.50]
            if close:
                close.sort(key=lambda x: x["order"], reverse=(mode == "latest"))
                winner = close[0]

        if accepted:
            reason = f"CA1 confidence {conf:.3f} >= threshold {thresh:.2f}."
            if mode in ("latest", "earliest"):
                reason += f" Temporal mode '{mode}' picked neuron #{winner['id']} ({winner['date_time'] or 'order ' + str(winner['order'])})."
        else:
            missing_hi = [t for t in best["missed"] if qw[t] >= 0.48]
            if missing_hi:
                reason = f"CA1 veto: confidence {conf:.3f} < {thresh:.2f}. Key query token(s) missing: {missing_hi}."
            else:
                reason = f"CA1 veto: confidence {conf:.3f} < {thresh:.2f}."

        # Clean top candidates for visual race bars
        top_cands = []
        for rank_i, r in enumerate(scored[:top_k], 1):
            top_cands.append({
                "rank": rank_i,
                "id": r["id"],
                "date_time": r["date_time"],
                "speaker": r["speaker"],
                "text": r["text"],
                "raw": r["raw"],
                "rank_score": round(r["rank_score"], 3),
                "r_bm": round(r["r_bm"], 3),
                "r_loc": round(r["r_loc"], 3),
                "g_obs_quad": round(r["g_obs_quad"], 3),
                "g_obs_cub": round(r["g_obs_cub"], 3),
                "matched": r["matched"],
                "missed": r["missed"],
                "match_detail": r["match_detail"],
            })

        return {
            "query": query,
            "mode": mode,
            "accepted": accepted,
            "verdict": "ACCEPT" if accepted else "ABSTAIN",
            "reason": reason,
            "latency_ms": round(elapsed_ms, 3),
            "query_tokens": q_tok_info,
            "prefix_keys": prefix_keys,
            "candidates_checked": len(cand_ids),
            "total_neurons": len(self.packets),
            "candidates": top_cands,
            "confidence": round(conf, 3),
            "threshold": thresh,
            "margin": round(margin, 3),
            "gate_terms": {
                "obs_imp2": round(t_obs2, 3),
                "obs_imp3": round(t_obs3, 3),
                "dual_imp2": round(t_dual2, 3),
                "margin_bonus": round(t_marg, 3),
            },
            "winner": {
                "id": winner["id"],
                "text": winner["text"],
                "raw": winner["raw"],
                "date_time": winner["date_time"],
                "speaker": winner["speaker"],
                "matched": winner["matched"],
                "missed": winner["missed"],
            },
        }

    def build_graph(self):
        """Returns real-time graph of saved Neurons + shared high-importance concept hubs."""
        nodes = []
        edges = []
        concept_to_pids = defaultdict(list)

        for p in self.packets:
            top_toks = sorted(p["obs_tset"], key=lambda w: self.life_imp(w), reverse=True)
            anchors = [t for t in top_toks if self.life_imp(t) >= 0.45][:6]
            nodes.append({
                "id": f"n_{p['id']}",
                "pid": p["id"],
                "type": "neuron",
                "label": p["raw"][:26] + ("…" if len(p["raw"]) > 26 else ""),
                "text": p["text"],
                "raw": p["raw"],
                "speaker": p["speaker"],
                "date_time": p["date_time"],
                "order": p["order"],
                "anchors": anchors,
            })
            for a in anchors:
                concept_to_pids[a].append(p["id"])

        # Add concept hub nodes for anchors shared by >=2 neurons (or top anchors of single neurons)
        hub_added = set()
        for concept, pids in concept_to_pids.items():
            # Always show shared concepts, plus up to 3 top anchors per neuron when store is tiny
            if len(pids) >= 2 or len(self.packets) <= 8:
                hid = f"c_{concept}"
                if hid not in hub_added:
                    hub_added.add(hid)
                    nodes.append({
                        "id": hid,
                        "type": "concept",
                        "label": concept,
                        "imp": round(self.life_imp(concept), 3),
                        "degree": len(pids),
                    })
                for pid in pids:
                    edges.append({
                        "source": f"n_{pid}",
                        "target": hid,
                        "weight": round(self.life_imp(concept), 3),
                    })

        # Temporal chain edges between consecutive neurons
        for i in range(1, len(self.packets)):
            edges.append({
                "source": f"n_{i-1}",
                "target": f"n_{i}",
                "type": "temporal",
                "weight": 0.25,
            })

        return {"nodes": nodes, "edges": edges}

    def get_state(self):
        return {
            "lifetime_turns": int(self.life_n),
            "lifetime_words": int(len(self.life_df)),
            "neuron_count": len(self.packets),
            "index_keys": len(self.pref_postings),
            "filtered_dupes": self.filtered_dupes,
            "graph": self.build_graph(),
            "memories": [
                {
                    "id": p["id"],
                    "order": p["order"],
                    "date_time": p["date_time"],
                    "speaker": p["speaker"],
                    "raw": p["raw"],
                    "text": p["text"],
                }
                for p in self.packets
            ],
        }


ENGINE = None


def _get_engine():
    global ENGINE
    if ENGINE is None:
        print("Loading persistent Neuro v10 lifetime state (150K turns)...")
        ENGINE = InstrumentedNeuroEngine(STATE_FULL)
        print(f"Ready! {ENGINE.life_n:,} turns | {len(ENGINE.life_df):,} words | Starting BLANK-SLATE (0 memories).")
    return ENGINE


MAX_BODY_BYTES = 1_048_576  # 1 MiB cap against unbounded Content-Length (#57)
MAX_QUERY_CHARS = 4_096     # Prevent CPU DoS via giant queries (#74)
MAX_TEXT_CHARS = 16_384     # Bound single-memory ingest size (#74)
READ_TIMEOUT_SEC = 5.0
ALLOWED_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}


def _is_loopback_host(host_header: str) -> bool:
    if not host_header:
        return True
    h = host_header.strip().lower()
    if h.startswith("["):
        host = h.split("]")[0] + "]"
    else:
        host = h.split(":")[0]
    return host in ALLOWED_LOOPBACK_HOSTS


def _is_allowed_origin(origin_header: str) -> bool:
    if not origin_header:
        return True  # Non-browser CLI / local scripts send no Origin header
    o = origin_header.strip().lower()
    if o.startswith("http://"):
        return _is_loopback_host(o[len("http://"):].split("/")[0])
    return False


class _BodyError(Exception):
    def __init__(self, code: int, message: str):
        self.code = code
        self.message = message


class Handler(BaseHTTPRequestHandler):
    timeout = READ_TIMEOUT_SEC

    def log_message(self, format, *args):
        return  # Keep terminal clean

    def _check_origin_and_host(self) -> bool:
        if not _is_loopback_host(self.headers.get("Host", "")):
            self._send_json(403, {"error": "forbidden host"})
            return False
        origin = self.headers.get("Origin", "")
        if not _is_allowed_origin(origin):
            self._send_json(403, {"error": "forbidden origin"})
            return False
        return True

    def _send_json(self, code, payload):
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        origin = self.headers.get("Origin", "")
        if origin and _is_allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        raw_len = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_len)
        except (TypeError, ValueError):
            raise _BodyError(400, "invalid Content-Length header")
        if length < 0:
            raise _BodyError(400, "negative Content-Length")
        if length > MAX_BODY_BYTES:
            raise _BodyError(413, f"payload exceeds {MAX_BODY_BYTES} bytes")
        if length == 0:
            return {}
        try:
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, OSError):
            raise _BodyError(400, "invalid JSON body")
        if not isinstance(data, dict):
            raise _BodyError(400, "JSON body must be an object")
        return data

    def do_OPTIONS(self):
        if not self._check_origin_and_host():
            return
        self.send_response(204)
        origin = self.headers.get("Origin", "")
        if origin and _is_allowed_origin(origin):
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self):
        if not self._check_origin_and_host():
            return
        if self.path == "/" or self.path == "/index.html":
            with open(INDEX_HTML, "rb") as f:
                body = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/state":
            self._send_json(200, _get_engine().get_state())
        elif self.path == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "keep-alive")
            origin = self.headers.get("Origin", "")
            if origin and _is_allowed_origin(origin):
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()
            q = queue.Queue(maxsize=200)
            with SUB_LOCK:
                SUBSCRIBERS.append(q)
            try:
                # Send initial connected ping
                self.wfile.write(b": connected\n\n")
                self.wfile.flush()
                while True:
                    try:
                        msg = q.get(timeout=15)
                        self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except queue.Empty:
                        self.wfile.write(b": ping\n\n")
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            finally:
                with SUB_LOCK:
                    if q in SUBSCRIBERS:
                        SUBSCRIBERS.remove(q)
        else:
            self._send_json(404, {"error": "not found"})

    def do_POST(self):
        global ENGINE
        if not self._check_origin_and_host():
            return
        try:
            data = self._read_json()
        except _BodyError as exc:
            self._send_json(exc.code, {"error": exc.message})
            return

        source = str(data.get("source", "ui"))
        eng = _get_engine()
        if self.path == "/api/ingest":
            raw_text = str(data.get("text", ""))
            if len(raw_text) > MAX_TEXT_CHARS:
                self._send_json(400, {"error": f"text exceeds {MAX_TEXT_CHARS} characters"})
                return
            res = eng.ingest_with_trace(
                text=raw_text,
                speaker=str(data.get("speaker", "")),
                date_time=str(data.get("date_time", "")),
                raw_context=str(data.get("raw_context", "")),
            )
            res["state"] = {
                "neuron_count": len(eng.packets),
                "index_keys": len(eng.pref_postings),
                "filtered_dupes": eng.filtered_dupes,
            }
            if res.get("status") == "saved":
                res["memories"] = eng.get_state()["memories"]
                broadcast_event("ingest", res, source=source)
            self._send_json(200, res)
        elif self.path == "/api/recall":
            raw_query = str(data.get("query", ""))
            if len(raw_query) > MAX_QUERY_CHARS:
                self._send_json(400, {"error": f"query exceeds {MAX_QUERY_CHARS} characters"})
                return
            raw_top_k = data.get("top_k", 5)
            raw_thresh = data.get("threshold", 0.65)
            if isinstance(raw_top_k, bool):
                self._send_json(400, {"error": "top_k must be an integer"})
                return
            try:
                top_k = int(raw_top_k)
                if top_k < 1 or top_k > 50:
                    raise ValueError("out of range")
            except (TypeError, ValueError, OverflowError):
                self._send_json(400, {"error": "top_k must be an integer between 1 and 50"})
                return
            if isinstance(raw_thresh, bool):
                self._send_json(400, {"error": "threshold must be a number"})
                return
            try:
                thresh = float(raw_thresh)
                if not math.isfinite(thresh) or not (0.0 <= thresh <= 1.5):
                    raise ValueError("out of range")
            except (TypeError, ValueError, OverflowError):
                self._send_json(400, {"error": "threshold must be a number between 0.0 and 1.5"})
                return
            res = eng.recall_with_trace(
                query=raw_query,
                top_k=top_k,
                thresh=thresh,
                mode=str(data.get("mode", "auto")),
            )
            broadcast_event("recall", res, source=source)
            self._send_json(200, res)
        elif self.path == "/api/reset":
            if data.get("confirm") is not True:
                self._send_json(400, {"error": "reset requires {\"confirm\": true}"})
                return
            ENGINE = InstrumentedNeuroEngine(STATE_FULL)
            st = ENGINE.get_state()
            broadcast_event("reset", {"state": st}, source=source)
            self._send_json(200, {"status": "reset", "state": st})
        else:
            self._send_json(404, {"error": "not found"})


def main():
    _get_engine()
    port = int(os.environ.get("NEURO_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"Neuro v10 Real-Time Lab running at http://127.0.0.1:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
