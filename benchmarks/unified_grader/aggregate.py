"""Aggregate the per-system row files written by run_all.py into one table (no re-running)."""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent; REPO = BENCH.parent
sys.path.insert(0, str(BENCH / "locomo_fact_recall")); sys.path.insert(0, str(REPO))
import harness as H
H.STOP = H.STOP_V2
SYSTEMS = ["neuro", "neuro_neural", "bm25", "dense", "mem0"]
table = []
for system in SYSTEMS:
    f = HERE / f"_rows_{system}.json"
    rows = [r for e in json.load(open(f)) for r in e["rows"]]
    p = H.summarize(rows, system, "pooled")
    table.append(dict(system=system,
        containment_at_1=p["answer_containment_at_1"], ceiling_oracle_at_5=p["ceiling_oracle_at_5"],
        containment_at_5=p["answer_containment_at_5"], lines_returned=p["lines_returned_mean"],
        chars_returned=p["chars_returned_mean"], refusal_on_unanswerable=p["abstention_on_unanswerable"],
        plausible_wrong=p["plausible_wrong_answer_on_unanswerable"],
        false_abstention=p["false_abstention_on_answerable"],
        tokens_per_query=p["tokens_per_query_mean"], latency_ms_p50=p["latency_ms_p50"]))
cols = list(table[0])
with open(HERE / "unified_table.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(table)
widths = [max(len(c), *(len(str(r[c])) for r in table)) for c in cols]
print(" | ".join(c.ljust(x) for c, x in zip(cols, widths)))
print("-|-".join("-"*x for x in widths))
for r in table: print(" | ".join(str(r[c]).ljust(x) for c, x in zip(cols, widths)))
