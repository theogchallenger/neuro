"""1,000,000-row ingest and recall benchmark for Neuro, in resumable chunks.

Drives the real MCP server process over JSON-RPC on stdin/stdout, the same path a
client uses. Because a single tool call is capped at 1 MB, rows go in batches.

  python3 million_row_benchmark.py ingest START END [BATCH]
  python3 million_row_benchmark.py measure [N]

Both append to /tmp/million/report.json so a run can be assembled across calls.
"""

from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

OUT = Path("/tmp/million")
STORE = OUT / "store.json"
TOTAL_ROWS = 1_000_000

ANCHORS = {
    17: "Project Orion backend is written in Go.",
    TOTAL_ROWS // 4: "Project Orion database uses ClickHouse.",
    TOTAL_ROWS // 2: "Project Orion team lead is Kabir.",
    (3 * TOTAL_ROWS) // 4: "Project Orion deploys on Kubernetes.",
    TOTAL_ROWS - 3: "Project Orion target launch is August 10.",
}


def fact(i: int) -> str:
    if i in ANCHORS:
        return ANCHORS[i]
    return f"Daily ops log #{i}: cluster eu-west-{i % 5} processed {100 + i} % 99 SLA note."


def peak_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except FileNotFoundError:
        return -1.0
    return -1.0


def start_server():
    env = os.environ.copy()
    env["NEURO_STORE_PATH"] = str(STORE)
    proc = subprocess.Popen(
        [sys.executable, "-m", "brain_memory.mcp_server"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, env=env, bufsize=1,
    )
    return proc


def make_rpc(proc):
    state = {"id": 0}

    def rpc(method: str, params: dict) -> dict:
        state["id"] += 1
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": state["id"],
                                     "method": method, "params": params}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError(f"server closed the pipe: {proc.stderr.read()[-2000:]}")
        return json.loads(line)

    return rpc


def load_report() -> dict:
    p = OUT / "report.json"
    if p.exists():
        try:
            return json.loads(p.read_text())
        except Exception:
            return {}
    return {}


def save_report(rep: dict) -> None:
    (OUT / "report.json").write_text(json.dumps(rep, indent=2))


def ingest(start: int, end: int, batch: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    proc = start_server()
    rpc = make_rpc(proc)
    rpc("initialize", {})

    t0 = time.perf_counter()
    chunk: list[str] = []
    done = 0
    for i in range(start, end):
        chunk.append(fact(i))
        if len(chunk) == batch or i == end - 1:
            resp = rpc("tools/call", {"name": "neuro_remember",
                                      "arguments": {"text": "\n".join(chunk)}})
            if "error" in resp:
                raise RuntimeError(f"remember failed: {resp['error']}")
            done += len(chunk)
            chunk = []
            if done % (batch * 5) == 0 or done >= end - start:
                el = time.perf_counter() - t0
                print(f"  {start + done:,} rows total | {done:,} this call | "
                      f"{el:.1f}s | {done / el:,.0f} rows/s", flush=True)
    elapsed = time.perf_counter() - t0

    stats = json.loads(rpc("tools/call", {"name": "neuro_stats", "arguments": {}})
                       ["result"]["content"][0]["text"])
    peak = peak_rss_mb(proc.pid)
    proc.stdin.close()
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

    rep = load_report()
    rep.setdefault("chunks", []).append({
        "start": start, "end": end, "rows": done,
        "seconds": round(elapsed, 1), "rows_per_second": round(done / elapsed, 0),
        "peak_rss_mb": peak, "total_neurons": stats.get("neurons_allocated"),
    })
    rep["rows_ingested"] = stats.get("neurons_allocated")
    rep["store_mb"] = round(STORE.stat().st_size / (1024 * 1024), 1) if STORE.exists() else 0
    save_report(rep)
    print(json.dumps(rep["chunks"][-1], indent=2))


def measure(n_unknown: int) -> None:
    proc = start_server()
    rpc = make_rpc(proc)
    rpc("initialize", {})
    stats = json.loads(rpc("tools/call", {"name": "neuro_stats", "arguments": {}})
                       ["result"]["content"][0]["text"])

    queries = [
        ("known_stack", "What is the Project Orion backend written in?"),
        ("known_db", "Which database does Project Orion use?"),
        ("known_lead", "Who leads the Project Orion team?"),
        ("known_deploy", "Where does Project Orion deploy?"),
        ("known_launch", "When is the Project Orion launch?"),
    ] + [(f"unknown_{i}", f"What is the recipe for dish number {i}?") for i in range(n_unknown)]

    latencies, answers = [], []
    t1 = time.perf_counter()
    for name, q in queries:
        resp = rpc("tools/call", {"name": "neuro_recall", "arguments": {"query": q}})
        payload = json.loads(resp["result"]["content"][0]["text"])
        latencies.append(payload.get("recall_ms"))
        answers.append({"q": name, "answer": payload.get("answer"),
                        "abstained": payload.get("abstained"), "ms": payload.get("recall_ms")})
    total_s = time.perf_counter() - t1

    lat = sorted(x for x in latencies if isinstance(x, (int, float)))
    known = [a for a in answers if a["q"].startswith("known")]
    unknown = [a for a in answers if a["q"].startswith("unknown")]
    rep = load_report()
    rep["recall"] = {
        "queries": len(queries),
        "total_seconds": round(total_s, 2),
        "min_ms": round(lat[0], 2),
        "median_ms": round(statistics.median(lat), 2),
        "p95_ms": round(lat[int(0.95 * (len(lat) - 1))], 2),
        "max_ms": round(lat[-1], 2),
        "mean_ms": round(statistics.mean(lat), 2),
    }
    rep["total_neurons_at_measure"] = stats.get("neurons_allocated")
    rep["known_correct"] = sum(1 for a in known if not a["abstained"])
    rep["known_total"] = len(known)
    rep["known_abstained"] = [a["q"] for a in known if a["abstained"]]
    rep["unknown_answered"] = sum(1 for a in unknown if not a["abstained"])
    rep["unknown_total"] = len(unknown)
    rep["unknown_examples"] = [a for a in unknown if not a["abstained"]][:3]
    rep["peak_rss_mb_after_recalls"] = peak_rss_mb(proc.pid)
    rep["store_mb"] = round(STORE.stat().st_size / (1024 * 1024), 1) if STORE.exists() else 0
    save_report(rep)

    proc.stdin.close()
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
    print(json.dumps({k: rep[k] for k in
                      ("total_neurons_at_measure", "recall", "known_correct", "known_total",
                       "known_abstained", "unknown_answered", "unknown_total",
                       "unknown_examples", "peak_rss_mb_after_recalls", "store_mb")}, indent=2))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ingest":
        ingest(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 10_000)
    elif mode == "measure":
        measure(int(sys.argv[2]) if len(sys.argv) > 2 else 95)
    else:
        raise SystemExit("usage: ingest START END [BATCH] | measure [N]")
