"""One grader, one corpus, every system. Writes unified_table.csv and prints the table.

See PRE_REGISTRATION.md: the corpus, the systems, the columns and the predictions were written down
before this script was run. The grader is harness.py with --stop-list v2.
"""
import csv, json, subprocess, sys, os
from pathlib import Path
HERE = Path(__file__).resolve().parent
BENCH = HERE.parent
REPO = BENCH.parent
HARNESS = BENCH / "locomo_fact_recall" / "harness.py"
DATA = BENCH / "locomo_fact_recall" / "data" / "locomo10.json"
sys.path.insert(0, str(BENCH / "locomo_fact_recall")); sys.path.insert(0, str(REPO))
import harness as H

SYSTEMS = ["neuro", "neuro_neural", "bm25", "dense", "mem0"]
OUT = HERE / "unified_table.csv"
env = dict(os.environ, PYTHONPATH=str(REPO))

def run(system):
    j = HERE / f"_rows_{system}.json"
    cmd = [sys.executable, str(HARNESS), "--system", system, "--all",
           "--facts-dir", "obs", "--stop-list", "v2", "--json-out", str(j)]
    subprocess.run(cmd, check=True, env=env, cwd=str(BENCH / "locomo_fact_recall"),
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    rows = [r for e in json.load(open(j)) for r in e["rows"]]
    return rows

H.STOP = H.STOP_V2
table = []
for system in SYSTEMS:
    rows = run(system)
    p = H.summarize(rows, system, "pooled")
    table.append({
        "system": system,
        "containment_at_1": p["answer_containment_at_1"],
        "ceiling_oracle_at_5": p["ceiling_oracle_at_5"],
        "containment_at_5": p["answer_containment_at_5"],
        "lines_returned": p["lines_returned_mean"],
        "chars_returned": p["chars_returned_mean"],
        "refusal_on_unanswerable": p["abstention_on_unanswerable"],
        "plausible_wrong": p["plausible_wrong_answer_on_unanswerable"],
        "false_abstention": p["false_abstention_on_answerable"],
        "tokens_per_query": p["tokens_per_query_mean"],
        "latency_ms_p50": p["latency_ms_p50"],
    })

cols = list(table[0])
with open(OUT, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(table)

w = [max(len(c), *(len(str(r[c])) for r in table)) for c in cols]
print(" | ".join(c.ljust(x) for c, x in zip(cols, w)))
print("-|-".join("-" * x for x in w))
for r in table:
    print(" | ".join(str(r[c]).ljust(x) for c, x in zip(cols, w)))
print("\nwrote", OUT)
