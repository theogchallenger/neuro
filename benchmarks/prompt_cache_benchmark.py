"""Reproducible Multi-Turn Prompt-Cache Hit-Rate Benchmark for Neuro MCP (0 LLM tokens).

Measures KV-cache prefix reuse across a 10-turn session when:
  - Pattern A: Changing memory snapshots are prepended before the static system prefix.
  - Pattern B: Neuro MCP tool outputs (`neuro_recall`) are appended after the static prefix.

Usage:
  python3 benchmarks/prompt_cache_benchmark.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain_memory.mcp_server import PersistentNeuroMCP


def _longest_common_prefix_tokens(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i // 4


def main() -> None:
    system_prefix = "You are a senior software engineering assistant. " * 200  # ~2,450 tokens
    turns = [
        ("remember", "Project Orion team lead is Kabir."),
        ("recall", "Who is Project Orion team lead?"),
        ("recall", "What is the recipe for chocolate cake?"),
        ("remember", "Project Orion team lead is Meera."),
        ("recall", "Who is Project Orion team lead now?"),
        ("recall", "Who was Project Orion team lead before?"),
        ("remember", "Server runs on port 9443."),
        ("recall", "What port does Server run on?"),
        ("recall", "What is Project Orion's budget?"),
        ("recall", "Who is Project Orion team lead now?"),
    ]

    with tempfile.TemporaryDirectory() as td:
        mcp = PersistentNeuroMCP(store_path=Path(td) / "pcache.db")
        prev_a = prev_b = hist_b = ""
        tot_a = cached_a = tot_b = cached_b = 0

        for kind, text in turns:
            if kind == "remember":
                mcp.remember(text)
                mem_ctx = text
            else:
                r = mcp.recall(text)
                mem_ctx = str(r["answer"]) or "[ABSTAINED]"

            stats_snap = f"[MEM_SNAPSHOT:{mcp.stats()['active_neurons']}:{mem_ctx}] "
            prompt_a = stats_snap + system_prefix + hist_b + f"\nUser: {text}"
            hist_b += f"\nUser: {text}\nTool(neuro): {mem_ctx}"
            prompt_b = system_prefix + hist_b

            tok_a = len(prompt_a) // 4
            tok_b = len(prompt_b) // 4
            hit_a = _longest_common_prefix_tokens(prev_a, prompt_a) if prev_a else 0
            hit_b = _longest_common_prefix_tokens(prev_b, prompt_b) if prev_b else 0

            tot_a += tok_a
            cached_a += hit_a
            tot_b += tok_b
            cached_b += hit_b
            prev_a, prev_b = prompt_a, prompt_b

        print(f"10-Turn Prefix Cache Simulation (Static prefix ~{len(system_prefix)//4} tokens):")
        print(f"  Pattern A (Memory before system prefix): {cached_a}/{tot_a} tokens cached ({100*cached_a/tot_a:.1f}% hit rate)")
        print(f"  Pattern B (Neuro MCP after prefix)     : {cached_b}/{tot_b} tokens cached ({100*cached_b/tot_b:.1f}% hit rate)")


if __name__ == "__main__":
    main()
