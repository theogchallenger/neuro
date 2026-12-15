"""Reproducible Offline CPU Recall & Context-Reduction Benchmark for Neuro MCP.

Usage:
  python3 benchmarks/token_benchmark.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile


def run_scale(n_lines: int) -> None:
    step = max(1, n_lines // 5)
    orion = {
        min(n_lines - 1, 0): "Project Orion backend is written in Go.",
        min(n_lines - 1, step): "Project Orion database uses ClickHouse.",
        min(n_lines - 1, step * 2): "Project Orion team lead is Kabir.",
        min(n_lines - 1, step * 3): "Project Orion deploys on Kubernetes.",
        min(n_lines - 1, n_lines - 1): "Project Orion target launch is August 10.",
    }
    facts = [
        orion[i] if i in orion
        else f"Daily ops log #{i}: cluster eu-west-{i % 5} processed {100 + i} jobs with {99 - (i % 3)}% SLA."
        for i in range(n_lines)
    ]
    full_history = "\n".join(facts)
    q_known = "Summarize Project Orion's tech stack, lead, and launch date."
    q_unk = "What is the recipe for chocolate cake?"

    tmp_store = os.path.join(tempfile.gettempdir(), f"neuro_bench_{n_lines}.json")
    if os.path.exists(tmp_store):
        os.remove(tmp_store)
    env = os.environ.copy()
    env["NEURO_STORE_PATH"] = tmp_store

    proc = subprocess.Popen(
        [sys.executable, "-m", "brain_memory.mcp_server"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "neuro_remember", "arguments": {"text": full_history}}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {"query": q_known}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {"query": q_unk}}},
    ]
    out, err = proc.communicate("\n".join(json.dumps(r) for r in reqs) + "\n", timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(err)
    resps = [json.loads(line) for line in out.strip().splitlines() if line.strip()]
    if os.path.exists(tmp_store):
        os.remove(tmp_store)

    mcp_write = json.loads(resps[1]["result"]["content"][0]["text"])
    mcp_known = json.loads(resps[2]["result"]["content"][0]["text"])
    mcp_unk = json.loads(resps[3]["result"]["content"][0]["text"])

    ctx_saved = round((1.0 - len(mcp_known["answer"]) / max(len(full_history), 1)) * 100.0, 2)
    print(f"=== {n_lines:,} LINES ===")
    print(f"  MCP Write          : {mcp_write['added_neurons']:,} neurons (0 LLM tokens)")
    print(f"  MCP Recall (Known) : {mcp_known['matched_count']}/5 matched in {mcp_known['recall_ms']} ms (0 LLM tokens)")
    print(f"  MCP Recall (Unk)   : abstained={mcp_unk['abstained']} in {mcp_unk['recall_ms']} ms (0 LLM tokens)")
    print(f"  Context Reduction  : {ctx_saved}% ({len(mcp_known['answer'])} vs {len(full_history):,} chars)")


def main() -> None:
    for n in (10, 10000):
        run_scale(n)


if __name__ == "__main__":
    main()
