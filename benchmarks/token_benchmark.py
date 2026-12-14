"""Reproducible Token-Savings & CPU Recall Benchmark for Neuro MCP.

Usage:
  python3 benchmarks/token_benchmark.py            # Offline CPU benchmark (0 API keys)
  python3 benchmarks/token_benchmark.py --gemini   # Live Gemini API token verification
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import urllib.request
from pathlib import Path
from typing import Dict


def call_gemini(api_key: str, system_p: str, user_p: str) -> Dict[str, int]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-flash-lite-latest:generateContent?key={api_key}"
    body = json.dumps({
        "systemInstruction": {"parts": [{"text": system_p}]},
        "contents": [{"role": "user", "parts": [{"text": user_p}]}],
        "generationConfig": {"temperature": 0.1},
    }).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=90) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    meta = raw.get("usageMetadata") or {}
    return {
        "input_tokens": int(meta.get("promptTokenCount", 0)),
        "output_tokens": int(meta.get("candidatesTokenCount", 0)),
        "total_tokens": int(meta.get("totalTokenCount", 0)),
    }


def run_scale(n_lines: int, api_key: str = "") -> None:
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

    if api_key:
        sys_p = "Answer concisely using ONLY the provided context. If not in context, say: I don't know."
        g_full = call_gemini(api_key, sys_p, f"Context:\n{full_history}\n\nQuestion: {q_known}")
        g_neuro = call_gemini(api_key, sys_p, f"Context:\n{mcp_known['answer']}\n\nQuestion: {q_known}")
        tok_saved = round((1.0 - g_neuro["total_tokens"] / max(g_full["total_tokens"], 1)) * 100.0, 2)
        print(f"  Gemini Full History: {g_full['total_tokens']:,} total tokens")
        print(f"  Neuro MCP + Gemini : {g_neuro['total_tokens']:,} total tokens ({tok_saved}% saved)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproducible Neuro MCP Token Benchmark")
    parser.add_argument("--gemini", action="store_true", help="Also run live Gemini API token comparison")
    args = parser.parse_args()

    api_key = ""
    if args.gemini:
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        if not api_key:
            env_path = Path(__file__).resolve().parent.parent / ".env"
            if env_path.exists():
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    if line.strip().startswith("GEMINI_API_KEY="):
                        api_key = line.split("=", 1)[1].strip().strip('"').strip("'")
                        break
        if not api_key:
            raise SystemExit("GEMINI_API_KEY not found in env or .env")

    for n in (10, 10000):
        run_scale(n, api_key=api_key)


if __name__ == "__main__":
    main()
