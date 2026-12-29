# One grader, one corpus, every system

Pre-registration: `PRE_REGISTRATION.md` (written before the run). Output: `unified_table.csv`. Per-system
rows: `_rows_<system>.json`. Grader: `../locomo_fact_recall/harness.py` with `--stop-list v2`.

Corpus B (LoCoMo's own observation memories, 2,541 lines), 1,540 answerable + 446 unanswerable questions,
top_k=5, all ten conversations. One grader for every row: containment = every content token of the gold
answer present in the returned text, scored by the same code, with scikit-learn's stop list.

## The table

| system | containment@1 | ceiling (oracle@5) | containment@5 | lines | chars | refusal on unans. | plausible-wrong | false abstention | tokens | p50 |
|---|---|---|---|---|---|---|---|---|---|---|
| rules gate (`neuro`) | **11.0%** | **12.4%** | 12.7% | 1.43 | 112 | 58.5% | 5.6% | 32.5% | 22.5 | 20.3 ms |
| neural path (`neuro_neural`) | 15.6% | 23.8% | 24.7% | 4.99 | 377 | 0.0% | 39.0% | 0.0% | 76.0 | 18.2 ms |
| BM25 | 15.6% | 23.4% | 23.8% | 5.00 | 441 | 0.0% | 44.4% | 0.0% | 89.0 | 0.22 ms |
| MiniLM dense | **17.1%** | 27.2% | 29.5% | 5.00 | 412 | 0.0% | 24.0% | 0.0% | 83.5 | 7.6 ms |
| Mem0 OSS | **17.1%** | **32.9%** | 37.4% | 19.99 | 1,682 | 0.0% | 35.7% | 0.0% | 337.4 | 11.4 ms |

**Ceiling (oracle@5)** = the gold answer is fully present in at least one of the five lines the system
itself returned: what a perfect top-1 reranker could reach on that candidate set, so no reranker, neural
or otherwise, can exceed it.

## Verdict

**The 11.0% reproduces exactly and the 16.5% does not belong in the same sentence as it.** Under one
grader on one corpus the rules gate is 11.0% at top-1 and MiniLM alone is 17.1%. The two figures quoted
side by side were 11.0 (this corpus, this system) and 16.5 (a different corpus, a different system). The
gap was corpus and system, not grader, and its honest size is 6.1 points.

**The ceiling is the number that matters, and it is bad news for reranking the rules path.** The rules
gate's own ceiling is 12.4%: even a perfect reranker over the lines it retrieves could reach only 12.4% at
top-1, because the line carrying the answer is usually not in its candidate set at all. Its 11.0% is
within 1.4 points of its ceiling - **almost nothing is left to win by ranking the rules path better**.
The dense retriever's ceiling is 27.2% against 17.1% achieved, so 10.1 points of headroom exist there;
Mem0's is 32.9% against 17.1%, 15.8 points. A reranker only matters on a retriever that already puts the
answer in the candidate set, and that is not the one the rules path uses today.

## Predictions versus results

| prediction (written before the run) | result |
|---|---|
| the rules gate lands near 11% at top-1, reproducing the published figure | **confirmed**: 11.0% |
| the 16.5% does not reproduce, because it came from a different question set | **confirmed**: MiniLM alone on this corpus is 17.1% |
| the ceiling is highest for systems that return more lines | **confirmed**: 12.4% for a 1.4-line system, 23-33% for 5-20 line systems |
| no system exceeds its own ceiling | **true by construction** |

## Reproduce

```bash
python run_all.py     # runs every system, writes unified_table.csv, ~4 minutes
python aggregate.py   # re-derives the table from the existing _rows_*.json without re-running
```

`run_all.py` needs the repo importable (`PYTHONPATH` at the repo root), `sentence-transformers` for the
dense row and `mem0ai` for the Mem0 row. A system that cannot be imported is a missing row, not a bent
setup.
