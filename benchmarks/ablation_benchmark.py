"""Reproducible 30-Case BM25 vs Neuro Head-to-Head Ablation Benchmark (0 LLM tokens).

Compares plain SQLite FTS5 BM25 (top-5) against Neuro (v0.3) across 10,000
distractors (including same-entity noise) on:
- Unseen paraphrases (measuring False-Abstain Rate)
- Contradictions / updates
- Temporal (Before vs Now) queries
- 2-hop multi-hop bridging
- Adversarial partial-overlap unknowns (measuring Wrong-Recall Rate)

Usage:
  python3 benchmarks/ablation_benchmark.py
"""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from brain_memory.mcp_server import PersistentNeuroMCP
from brain_memory.sqlite_store import _fts_tokens


def _bm25_top5(mcp: PersistentNeuroMCP, query: str) -> List[str]:
    con = mcp.store._ensure_open()
    toks = _fts_tokens(query)
    if not toks:
        return []
    q_expr = " OR ".join(f'"{t}"' for t in toks[:8])
    rows = con.execute(
        """
        SELECT e.text
        FROM episodes_fts f
        JOIN episodes e ON e.id = f.rowid
        WHERE episodes_fts MATCH ?
        ORDER BY bm25(episodes_fts)
        LIMIT 5
        """,
        (q_expr,),
    ).fetchall()
    return [str(r[0]) for r in rows]


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        mcp = PersistentNeuroMCP(store_path=Path(td) / "ablation30.db")

        distractors = "\n".join(
            f"Ops log #{i}: Project Orion node-{i % 5} latency {20 + (i % 30)}ms status ok."
            if i % 100 == 0
            else f"Ops log #{i}: cluster eu-west-{i % 5} processed {100 + i} jobs."
            for i in range(10_000)
        )
        mcp.remember(distractors)

        facts = [
            "Atul's monthly server budget is $50.",
            "Meera's favorite beverage is oat latte.",
            "The mobile app builds with Flutter.",
            "Backup runs every Sunday at 2am.",
            "Office WiFi password is pine-tree-42.",
            "Riya owns a golden retriever named Bruno.",
            "Project Orion launch slipped to October 15.",
            "Aunova WhatsApp CRM price is AED 299.",
            "Project Orion database uses MySQL.",
            "Project Orion database switched to PostgreSQL.",
            "Project Orion database migrated to CockroachDB.",
            "Team Alpha uses Slack for chat.",
            "Team Alpha no longer uses Slack for chat.",
            "Team Alpha switched to Linear for chat.",
            "Portal deployed to AWS.",
            "Portal migrated to GCP.",
            "Atul lives in Delhi.",
            "Atul now lives in Bangalore.",
            "Atul graduated from IIT in 2024.",
            "Bangalore office is in Indiranagar.",
            "Kabir manages the Payments team.",
            "Payments team owns the Stripe webhook.",
            "Nexus backend is written in Rust.",
            "Rust compiler version pinned to 1.82.",
        ]
        for fact in facts:
            mcp.remember(fact)

        cases: List[Tuple[str, str, List[str], List[str], bool]] = [
            ("paraphrase", "How much does Atul spend on hosting per month?", ["$50"], [], False),
            ("paraphrase", "What does Meera like to drink?", ["oat latte"], [], False),
            ("paraphrase", "Which framework powers the phone application?", ["Flutter"], [], False),
            ("paraphrase", "When is the weekly snapshot scheduled?", ["Sunday"], [], False),
            ("paraphrase", "How do I connect to the office wireless network?", ["pine-tree-42"], [], False),
            ("paraphrase", "What breed is Riya's dog?", ["golden retriever"], [], False),
            ("paraphrase", "When are we shipping Orion?", ["October 15"], [], False),
            ("paraphrase", "What is the cost of the WhatsApp CRM?", ["AED 299"], [], False),
            ("contradiction", "What database does Project Orion use now?", ["CockroachDB"], ["MySQL", "PostgreSQL"], False),
            ("contradiction", "What does Team Alpha use for chat now?", ["Linear"], ["Slack"], False),
            ("contradiction", "Where is Portal deployed now?", ["GCP"], ["AWS"], False),
            ("contradiction", "Where does Atul live now?", ["Bangalore"], ["Delhi"], False),
            ("contradiction", "What did Atul graduate from in 2024?", ["IIT"], [], False),
            ("contradiction", "Which language is Nexus backend written in?", ["Rust"], [], False),
            ("temporal_before", "What database did Project Orion use previously?", ["MySQL", "PostgreSQL"], ["CockroachDB"], False),
            ("temporal_before", "Where was Portal deployed before?", ["AWS"], ["GCP"], False),
            ("temporal_before", "Where did Atul live before?", ["Delhi"], ["Bangalore"], False),
            ("temporal_before", "What did Team Alpha use for chat before?", ["Slack"], ["Linear"], False),
            ("multi_hop", "Which neighborhood is Atul's city office in?", ["Indiranagar"], [], False),
            ("multi_hop", "Who manages the team behind the Stripe webhook?", ["Kabir"], [], False),
            ("multi_hop", "Which compiler version does Nexus backend's language use?", ["1.82"], [], False),
            ("multi_hop", "What is Riya's pet's name?", ["Bruno"], [], False),
            ("unknown_abstain", "What is Project Orion's SLA?", [], [], True),
            ("unknown_abstain", "What is Meera's phone number?", [], [], True),
            ("unknown_abstain", "What is Riya's cat's name?", [], [], True),
            ("unknown_abstain", "What is the CockroachDB root password?", [], [], True),
            ("unknown_abstain", "What is Atul's annual salary?", [], [], True),
            ("unknown_abstain", "What is Team Alpha's budget?", [], [], True),
            ("unknown_abstain", "What is Kabir's home address?", [], [], True),
            ("unknown_abstain", "What is the recipe for chocolate cake?", [], [], True),
        ]

        cat_stats: Dict[str, List[int]] = {cat: [0, 0] for cat, *_ in cases}
        bm25_pass = neuro_pass = bm25_wrong = neuro_wrong = neuro_false_abs = 0
        bm25_ms: List[float] = []
        neuro_ms: List[float] = []
        valid_n = sum(1 for c in cases if not c[4])
        unk_n = sum(1 for c in cases if c[4])

        for cat, q, must_have, must_not, exp_abs in cases:
            tb0 = time.perf_counter()
            b_hits = _bm25_top5(mcp, q)
            bm25_ms.append((time.perf_counter() - tb0) * 1000.0)
            b_ans = " ".join(b_hits)

            tn0 = time.perf_counter()
            n_res = mcp.recall(q, top_k=6)
            neuro_ms.append((time.perf_counter() - tn0) * 1000.0)
            n_ans = str(n_res["answer"])

            if exp_abs:
                b_ok = len(b_hits) == 0
                n_ok = bool(n_res["abstained"])
                bm25_wrong += int(not b_ok)
                neuro_wrong += int(not n_ok)
            else:
                b_ok = all(m in b_ans for m in must_have) and all(m not in b_ans for m in must_not)
                n_ok = (not n_res["abstained"]) and all(m in n_ans for m in must_have) and all(m not in n_ans for m in must_not)
                neuro_false_abs += int(bool(n_res["abstained"]))

            bm25_pass += int(b_ok)
            neuro_pass += int(n_ok)
            cat_stats[cat][0] += int(n_ok)
            cat_stats[cat][1] += 1
            if not n_ok:
                print(f"[MISS | {cat:15s}] {q} -> {n_ans or '<ABSTAIN>'} (exp {must_have or '<ABSTAIN>'})")

        print("\n=== 30-Case BM25 vs Neuro Ablation (10,000 distractors, 0 LLM tokens) ===")
        for cat, (p, t) in cat_stats.items():
            print(f"  {cat:16s}: Neuro {p}/{t}")
        print(f"Overall Accuracy     : BM25 {bm25_pass}/{len(cases)} ({100*bm25_pass/len(cases):.1f}%) | Neuro {neuro_pass}/{len(cases)} ({100*neuro_pass/len(cases):.1f}%)")
        print(f"Unknown Wrong-Recall : BM25 {bm25_wrong}/{unk_n} ({100*bm25_wrong/unk_n:.1f}%) | Neuro {neuro_wrong}/{unk_n} ({100*neuro_wrong/unk_n:.1f}%)")
        print(f"Neuro False-Abstain  : {neuro_false_abs}/{valid_n} ({100*neuro_false_abs/valid_n:.1f}%)")
        print(f"Avg Recall Latency   : BM25 {sum(bm25_ms)/len(bm25_ms):.2f} ms | Neuro {sum(neuro_ms)/len(neuro_ms):.2f} ms")


if __name__ == "__main__":
    main()
