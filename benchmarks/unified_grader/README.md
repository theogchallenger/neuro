# One grader, one corpus, every system

Pre-registrations: `PRE_REGISTRATION.md` (the table) and the overlap pre-registration, both written before
their run. The overlap one is reproduced in full at the end of this file, under "Pre-registration: overlap". Output: `unified_table.csv`. Overlap output: `overlap_matrix.csv`
and the full transcript `overlap_run.txt`. Per-system rows: `_rows_<system>.json`. Grader:
`../locomo_fact_recall/harness.py` with `--stop-list v2`.

Corpus B (LoCoMo's own observation memories, 2,541 lines), 1,540 answerable + 446 unanswerable questions,
top_k=5, all ten conversations. One grader for every row: containment = every content token of the gold
answer present in the returned text, scored by the same code, with scikit-learn's stop list.

## Verdict

**The 11.0% reproduces exactly and the 16.5% does not belong in the same sentence as it.** Under one
grader on one corpus the rules gate is 11.0% at top-1 and MiniLM alone is 17.1%. The two figures quoted
side by side were 11.0 (this corpus, this system) and 16.5 (a different corpus, a different system). The
gap was corpus and system, not grader, and its honest size is 6.1 points.

**The ceiling is the number that matters, and it is bad news for reranking the rules path.** The rules
gate's own ceiling is 12.4%: even a perfect reranker over the lines it retrieves could reach only 12.4% at
top-1, so its 11.0% is within 1.4 points of everything that path can win. The dense retriever's ceiling is
27.2% against 17.1% achieved: 10.1 points of headroom.

**The gate's retriever is better than the gate.** On the common basis, the same store and embedding with
the hand-written gate bypassed puts the gold line in the top 5 for 23.8% of answerable questions, and the
gate's own rules cut that to 12.4% before ranking enters. So the rules path is not limited by what it can
find, it is limited by what it keeps, which is a different problem with a different fix.

**There are four retrievers here, not five.** Mem0 OSS and MiniLM dense return the identical five-line set
on 1,974 of 1,974 joined questions, so their answer-bearing sets are identical and their pool Jaccard is
1.000. Mem0 returns 19.99 lines on average and its extra lines are a tail, not a better retriever: its
`at 5` and ceiling cells as printed are oracle-over-20, and truncating it to five lines reproduces the
dense row in every cell (`mem0_truncated_to_5`). Mem0 is kept in the table as a duplicate, not quoted as
an independent system.

**There are two answer-bearing pools, not four.** The rules gate forms its own pool; the neural path, BM25,
dense and Mem0 form a second one. So the headroom recommendation below stands: the ceiling is not one
number described four times. The gate's pool Jaccard with the neural path is 0.443 against a threshold of 0.5
fixed before the run.

**One column in the first version of this table was mislabelled, and it was the friendlier number.** The
column headed `plausible_wrong` printed the strict adversarial-leak count, not the four-way partition's
plausible-wrong cell: 5.6% where the partition says 18.2%. Both are in the table now, under names that say
what they are, and the whole 446-question block is restated rather than the cell patched.

## The table

Every number below is grader v2. The unanswerable block is the full four-way partition; nothing is
collapsed into two cells.
The rules-gate row (`neuro`) is at commit `c2b3659` (`0.3.6`) and the neural-path row (`neuro_neural`) is at commit `1631c6b`, both stop list v2, read from the committed pooled summaries in `../locomo_fact_recall/runs/`; the other four rows are unchanged by those commits.

| system | containment@1 | single-line oracle | ceiling, common basis | containment@5 | lines | abstained | plausible-wrong | irrelevant-wrong | adversarial leak |
|---|---|---|---|---|---|---|---|---|---|
| rules gate (`neuro`, `c2b3659`) | **10.8%** | **12.2%** | — | 12.5% | 1.14 | 61.4% | 17.0% | 21.5% | 6.1% |
| neural path (`neuro_neural`) | 18.2% | 26.4% | 26.4% | 27.5% | 4.99 | 0.0% | 81.6% | 18.4% | 43.3% |
| BM25 | 15.6% | 23.4% | 23.4% | 23.8% | 5.00 | 0.0% | 88.6% | 11.4% | 44.4% |
| MiniLM dense | **17.1%** | 27.2% | 27.2% | 29.5% | 5.00 | 0.0% | 50.4% | 49.6% | 24.0% |
| Mem0 OSS, as returned | **17.1%** | 32.9%* | 27.2% | 37.4%* | 19.99 | 0.0% | 68.2% | 31.8% | 35.7% |
| Mem0 OSS, truncated to 5 lines | 17.1% | 27.2% | 27.2% | 29.5% | 5.00 | 0.0% | 50.4% | 49.6% | 24.0% |

\* within-system only: Mem0 returns ~20 lines, so that cell is oracle over 20 candidates. Its common-basis
cell is the first five. Truncated to five, Mem0 and dense are the same row.

`unified_table.csv` also carries chars, tokens, false abstention, p50 latency and a `ceiling_basis` column
saying which basis each row used.

**Read the two ceiling columns as two different quantities, because they are.**

- **single-line oracle** = the gold answer is fully present in at least one of the lines that system
  chose to return, capped at five. It answers "how much could a better ranker win on this system as it
  stands". It is a within-system number: a system that abstains or returns 1.4 lines is scored on a smaller
  pool than one that returns five, so **it does not compare across rows** and must never be read as if it
  did.
- **ceiling, common basis** = the same measurement on one basis for every row: the retriever's own top 5
  with that system's gate, threshold or truncation removed. For the rules gate that is the same store and
  the same embedding with the hand-written gate bypassed, which is the `neuro_neural` row; for Mem0 it is
  its first five lines; for the others it is what they already return.
- **The difference between the two columns is what the system's own filtering throws away.** For the rules
  gate it is 11.4 points: its retriever's top 5 contains the gold line 23.8% of the time, and the gate's
  own rules cut that to 12.4% before any ranking is considered. That is the gate's pool problem in one
  number, and it is the reason the ceiling column had to be split.

## The three unanswerable numbers, and where each one lives

At the same 58.5% refusal the rules gate is 12.1%, 18.2% and 5.6% depending on which quantity is being
quoted. All three are real; they are not the same quantity, and the first version of this table printed the
third under the name of the second.

| number | what it measures | grader | where it lives |
|---|---|---|---|
| 12.1% | plausible-wrong: adversarial answer present **or** at least half the question's content tokens present | stop list v1 | `../locomo_refusal_curve/results.csv`, column `plausible` |
| 18.2% | the same definition, same corpus, same run, wider stop list | stop list v2 | `unified_table.csv`, column `plausible_wrong` |
| 5.6% | adversarial leak: the dataset's `adversarial_answer` string itself is present | stop list v2 | `unified_table.csv`, column `adversarial_leak` (v1 equivalent 4.9%, `results.csv` column `adv`) |

The cause is a field name, not arithmetic: `harness.summarize()` exposed
`plausible_wrong_answer_on_unanswerable` while computing only the adversarial-string test. The field now
has the honest name `adversarial_leak_on_unanswerable`, the old key is kept as a deprecated alias so older
artifacts still parse, and the partition cells come from `harness.grade()`'s `bucket`, which was always
correct. Cross-check that this is labelling and not data: the partition computed from the run's own
`_rows_*.json` bucket fields and the partition recomputed from the saved per-question texts agree for every
system (rules gate 18.2% plausible / 23.3% irrelevant by both routes).

## Overlap: are the five answer-bearing pools one pool?

Pre-registered before this ran; the pre-registration is reproduced in full at the end of this file. One correction to that pre-registration,
recorded rather than edited: it named `_rows_<system>.json` as the source and said each row carries the
returned `texts`. It does not, so `overlap.py` reads the same five retrievals from the collectors' saved
texts in `../locomo_refusal_curve/` and recomputes the ceiling with the same grader. The check that these
are the same retrievals is in `overlap_run.txt`: recomputed containment@1 and ceiling reproduce
`unified_table.csv` for every system, except BM25, which differs by 6 questions in 1,540 (16.2% versus
15.6%) because the curve collector's BM25 differs from the harness's in token handling. BM25's pool
membership is unaffected by that difference and is reported as computed.

Mean Jaccard of the returned five-line sets, all 1,974 joined questions:

| | neuro | neuro_neural | bm25 | dense | mem0 |
|---|---|---|---|---|---|
| **neuro** | 1.000 | 0.164 | 0.086 | 0.086 | 0.086 |
| **neuro_neural** | 0.164 | 1.000 | 0.221 | 0.137 | 0.137 |
| **bm25** | 0.086 | 0.221 | 1.000 | 0.155 | 0.155 |
| **dense** | 0.086 | 0.137 | 0.155 | 1.000 | **1.000** |
| **mem0** | 0.086 | 0.137 | 0.155 | **1.000** | 1.000 |

Jaccard of the answer-bearing question sets (questions whose gold answer is present in some returned line):

| | neuro | neuro_neural | bm25 | dense | mem0 |
|---|---|---|---|---|---|
| **neuro** | 1.000 | **0.497** | 0.414 | 0.403 | 0.403 |
| **neuro_neural** | 0.497 | 1.000 | 0.715 | 0.642 | 0.642 |
| **bm25** | 0.414 | 0.715 | 1.000 | 0.662 | 0.662 |
| **dense** | 0.403 | 0.642 | 0.662 | 1.000 | **1.000** |
| **mem0** | 0.403 | 0.642 | 0.662 | **1.000** | 1.000 |

- Answer-bearing set sizes, all on the **1,528-question answerable denominator** (see "Denominators"
  below): rules gate 190 (12.4%), neural path 364 (23.8%), BM25 370 (24.2%), dense 416 (27.2%), Mem0 416
  (27.2%). Union 493 (32.3%), in every system 151.
- Those percentages are the same quantity as the ceiling column at k=5 and match it exactly, which is a
  check on both: an answer-bearing question at k is a question whose ceiling is satisfied at k.
- Questions where one system returned the identical five-line set to another: dense and Mem0 1,974 of
  1,974 (100%). Every other pair is under 1% (rules gate versus neural path 15, all others 0 to 4).
- **The union at k=5 is 493 and at k=20 it is 545.** Those are different k, and the per-system k=20
  numbers are 448 (neural path), 454 (BM25) and 503 (dense). A k=20 figure must not be compared with the
  493 union, which is k=5. Artefact: `pool_union.json`, `pool_union.py`.
- **Distinct answer-bearing pools at the pre-registered Jaccard >= 0.5: two**, `{rules gate}` and
  `{neural, bm25, dense, mem0}`. At the question level, over the 493 questions where at least one system's
  lines contain gold, the mean number of distinct answer-bearing line-sets is 2.71 (1 set: 94 questions,
  2: 103, 3: 148, 4: 148), so it is not one pool described four times either.
- Exclusive to one system: rules gate 1 question, neural path 17, BM25 17, dense 0, Mem0 0. The gate's
  190-question pool is almost entirely a subset of the others and it misses 303 of the 493.

**What the pools say about ranking, which is the part that matters for the next experiment.** Pool
membership and ranking quality are separable here, and they point in opposite directions:

- On the 184 answerable questions where both the rules gate and the neural path returned a line carrying
  the gold answer, the gate puts it at top-1 **89.7%** of the time against the neural path's **77.7%**. The
  gate ranks its own candidates better; it simply has a much smaller pool (190 against 364).
- On the 305 answer-bearing questions the neural path shares with MiniLM dense, dense is at top-1 **68.9%**
  and the neural path at **67.2%**, a 1.7-point ranking gap inside a pool both already reach.
- So the neural path's deficit is not candidate supply inside its pool. It is 1.7 points of ranking against
  a free encoder, plus a pool 52 answer-bearing questions smaller than dense's (364 against 416), which is
  worth up to 3.4 points of ceiling before any ranking work. Two levers, measured separately.

Overlap predictions versus results:

| prediction (written before the run) | result |
|---|---|
| line-set Jaccard low between Mem0 and the rest, higher between BM25 and dense than either is with the rules gate | **half wrong**: BM25-dense 0.155 is the highest non-identical pair, but Mem0-dense is 1.000, the highest possible. Mem0 is dense with a longer tail, which the prediction did not anticipate |
| answer-bearing sets of neural path, BM25 and dense overlap at >= 0.5 | **confirmed**: 0.715, 0.642, 0.662 |
| at least two distinct pools, most likely `{rules gate}` alone and `{neural, bm25, dense, mem0}` | **confirmed**, with the split marginal at 0.497 |
| if it comes out as one pool, the headroom recommendation is wrong and gets corrected at the top | not triggered: two pools, so the recommendation stands |

## Predictions versus results

| prediction (written before the run) | result |
|---|---|
| the rules gate lands near 11% at top-1, reproducing the published figure | **confirmed**: 11.0% |
| the 16.5% does not reproduce, because it came from a different question set | **confirmed**: MiniLM alone on this corpus is 17.1% |
| the ceiling is highest for systems that return more lines | **confirmed**: 12.4% for a 1.4-line system, 23-27% for 5-line systems, 32.9% only because Mem0 returns 20. This prediction is also why the ceiling column is now split into a within-system and a common-basis column |
| no system exceeds its own ceiling | **true by construction** |
| the four-way partition, not two cells, for every unanswerable row | **enforced in the table**; the first version of the table violated it by mislabelling the leak column, corrected above |

## Where the answer-bearing line sits, and a correction to "it is a ranking problem"

Pre-registered in `PRE_REGISTRATION-RANK.md`, run once, output `rank_distribution.json`. This needed a
re-run: neither `_rows_<system>.json` nor the curve collectors' JSONs carry per-line scores, so the neural
path and dense were re-run capturing a score for every one of their top 20 candidates. The runner is
validated: on the 305 questions where both systems have gold in their top 5, it reproduces the published
67.2% and 68.9% exactly.

Denominators, since three different ones are in play and two of them are one keystroke apart: the table
counts **1,540** answerable questions; deduplicating the 12 questions that repeat their text inside their
own conversation gives **1,528** distinct answerable keys, which is the denominator for every pool and rank
percentage; **1,974** is all distinct keys including unanswerable ones; and **444** distinct keys carry no
gold answer. The rank percentages below are shares of their own column only, that is of the 448 (neural
path) or 503 (dense) questions where gold is in that system's top 20, never of all answerable questions.

| of the questions where gold is somewhere in the top 20 | neural path (448 questions) | dense (503 questions) |
|---|---|---|
| first answer-bearing line at rank 1 | 53.1% | 52.3% |
| at rank <= 2 | 66.7% | 66.6% |
| at rank <= 3 | 74.6% | 74.6% |
| at rank <= 5 | 81.2% | 82.7% |
| at rank <= 10 | 90.8% | 91.1% |

**The two rank curves are the same curve.** Inside the pool, the neural path orders candidates as well as a
free encoder does, slightly better at rank 1 and slightly worse by rank 5. So the 1.7-point gap on the 305
shared questions reported above is not a systematic ranking deficit; it is 5 questions. What separates the
two systems is what reaches the pool at all: at k=20 the neural path has 448 answer-bearing questions
against dense's 503, 55 more for dense, and that gap is the whole of the difference in their ceilings
(29.3% against 32.9%).

**This corrects the sentence above that calls the neural path a ranking problem.** It is a candidate-supply
problem too, and on this evidence supply is the larger half. The 1.7 points of ranking gap are real but
small and not systematic; the 55 questions of pool are the bigger and cleaner target.

Pool recall at k=20 is the same quantity as ceiling at k=20, and the numbers cross-check with an earlier
row: dense's pool recall at k=20 is 32.9%, which is exactly the ceiling Mem0 shows over the ~20 lines it
returns. Same retriever, same number, arrived at from two directions.

## Words in this package that mean two things

Named here so the next reader does not have to guess, and because two of them have already caused one wrong
number each.

| word | meaning 1 | meaning 2 | where to look |
|---|---|---|---|
| `overlap` | question-token overlap, the branch of the plausible-wrong test | line-set overlap between systems, the overlap analysis | `_rows_*.json` field `overlap` is the first; `overlap_matrix.csv` is the second |
| `plausible_wrong` | the partition cell: adversarial answer **or** half the question's tokens | the strict adversarial string only | column `plausible_wrong` is the first, `adversarial_leak` the second. The deprecated field `plausible_wrong_answer_on_unanswerable` still computes the second, and its name is wrong by history |
| `refusal` / `abstained` / `false_abstention` | the same behaviour, abstaining | measured on unanswerable questions it is `refusal`; on answerable questions it is `false_abstention` | `abstained` column, and `results.csv` column `abstain` |
| `containment` | token containment of the gold answer, not answer correctness | a returned line that merely carries the tokens counts | every `containment_*` column |
| `containment@5` | over a system's first five returned lines | for Mem0 as returned it is over ~20, because it returns 20 | new `containment_basis` column in `unified_table.csv` says which |
| `ceiling` | within system, over the lines it chose to return | common basis, the retriever's top 5 with the gate removed | `single_line_oracle_of_returns`, `ceiling_common_basis` |
| `score` | Neuro's `score_mv` | MiniLM cosine, or a negated BM25 rank | curve JSONs carry one scalar per question on each system's own scale, not comparable across systems |
| `coverage` | 0.838 at MiniLM top-5 | 0.728 at top-1, 0.671 on Neuro's 1.4-line returns | `../discrimination/README.md`, the number moves with pool size |
| `AUC` | discrimination between answerable and unanswerable | refusal quality on the curve | 0.629 / 0.781 are the first; the curve AUC is the second |

Two corpus pipelines, never interchangeable. The refusal curve builds its corpus from locomo10.json through facts_from_observations.py; the unified table reads obs/*.txt. The same system at the same commit returns 109.1 characters per query through the first and 101.4 through the second, so it reads 12.2% containment@5 in the curve and 12.5% in the table. Neither number is wrong. Quote one beside the other only with the pipeline named, the same rule that already applies to graders and to corpora.

## Reproduce

```bash
python run_all.py     # runs every system, writes _rows_*.json, ~4 minutes
python aggregate.py   # re-derives unified_table.csv from the existing rows, no re-running
python overlap.py     # writes overlap_matrix.csv from the saved texts, no re-running
python rank_scores_neuro.py   # re-runs the neural path at k=20 with per-line scores -> /tmp/rank_neuro.json (~55 s)
python rank_scores_dense.py   # same for MiniLM dense -> /tmp/rank_dense.json (~19 s, needs sentence-transformers)
python rank_scores_bm25.py     # BM25 at k=20, ~1 s
python rank_distribution.py   # writes rank_distribution.json from the neural and dense files
python pool_union.py          # writes pool_union.json: unions at k=5 and k=20 on one denominator
```

`run_all.py` needs the repo importable (`PYTHONPATH` at the repo root), `sentence-transformers` for the
dense row and `mem0ai` for the Mem0 row. A system that cannot be imported is a missing row, not a bent
setup. `aggregate.py` and `overlap.py` read the saved texts in `../locomo_refusal_curve/`; Mem0's texts are
`mem0_texts.json`. The collection script is not in this tree: that file is the record of the Mem0 run, and
reproducing it needs `mem0ai` plus the same embedder.

---

## Pre-registration: overlap

Reproduced here in full, because the standalone file was dropped by the upload that created this
directory. The canonical copy lives in the private research repository; this section is the same text.

# Pre-registration: are the five answer-bearing pools one pool or several?

Written before the run, 2026-12-29. Companion to `PRE_REGISTRATION.md`; same corpus, same rows.

## Question

The ceiling table measures every system against itself: oracle@5 versus achieved top-1. If the systems
retrieve substantially the same lines, those ceilings are not four headrooms, they are one headroom
described four times, and "move to the neural path because it has more headroom" would be wrong.

## Data

`_rows_<system>.json` for the five systems, joined on (conversation, question text). Every row carries the
returned `texts`, the gold `answer`, and `ceiling_hit`. No system is re-run: this reads rows that exist.

## Definitions, fixed now

1. **Line-set Jaccard(s,t)** = over all joined questions, the mean of |L_s ∩ L_t| / |L_s ∪ L_t| where L is
   the set of returned lines **truncated to the first 5** for every system. Truncation is fixed because
   Mem0 returns ~20 lines and would otherwise be penalised for size alone.
2. **Answer-bearing set A_s** = questions where the gold answer is fully contained in at least one line
   system s returned (the same rule as the ceiling column).
3. **Pool overlap** = Jaccard(A_s, A_t) over questions.
4. **Distinct pools** = number of connected components of the graph on the five systems, with an edge when
   Jaccard(A_s, A_t) >= 0.5. The threshold is fixed now, not chosen after seeing numbers.
5. **Exclusive** = questions in A_s that are in no other system's A.

## Predictions, recorded before the run

- Line-set Jaccard will be low between Mem0 and the rest, higher between bm25 and dense than either is
  with neuro.
- A_neural, A_bm25 and A_dense will overlap heavily (>= 0.5): all three return five nearby lines from the
  same corpus.
- At least two distinct pools, most likely {neuro} alone and {neural, bm25, dense, mem0} together, because
  the rules gate returns 1.43 lines and therefore a much smaller answer-bearing set.
- If it comes out as one pool, the README recommendation - that headroom lives on the dense retrievers -
  is wrong and gets corrected at the top of the file, not in a footnote.

## What would change a conclusion

If the components collapse to one, the ceiling is a property of the corpus and the embedding, not of the
path. If neuro forms its own component, its 12.4% ceiling is a genuinely separate and smaller pool and the
recommendation stands.
