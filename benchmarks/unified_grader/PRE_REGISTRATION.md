# Pre-registration: one grader, one corpus, every system

Written before the run. Timestamp 2026-12-29, benchmark agent. Nothing in this file changes after the
numbers exist; if something must change, it gets a new dated section and the old text stays.

## Why

Two containment ceilings are currently quoted in the same breath and were not measured the same way:
16.5% (MiniLM top-1 over the ADN-388 answerable rows, research lead's token rule) and 11.0% (the rules
gate at top-1 on corpus B, this harness). Different corpora, different graders, different question sets.
This run puts every system through one grader, on one corpus, with one script.

## Corpus

Corpus B: LoCoMo's own observation memories, 2,541 fact lines across the ten conversations, ingested one
store per conversation. Questions: all 1,986 (1,540 answerable, 446 unanswerable). Nothing about the
corpus changes for any system; a system that cannot run on it is excluded with the reason stated.

## Systems

| system | what it is |
|---|---|
| `neuro` | the shipped rules gate, FTS5 candidate generation, Neuro's own scoring |
| `neuro_neural` | the neural decision path: store-scored candidates, no hand-written gate |
| `bm25` | SQLite FTS5 `bm25()` over the same lines, OR-query of the question's terms |
| `dense` | all-MiniLM-L6-v2 cosine over the same lines, top-5, no gate, no threshold |
| `mem0` | Mem0 OSS 2.2.1 in storage mode, local MiniLM embeddings |

## Grader (one, for every row)

`harness.py` with `--stop-list v2` (frozen copy of scikit-learn's `ENGLISH_STOP_WORDS`, 319 entries).

- **containment@1** - every content token of the gold answer appears in the **top-1** returned line.
- **containment@5** - the same test over the union of the **top-5** returned lines.
- **ceiling (oracle@5)** - the gold answer appears in **at least one** of the top-5 returned lines. This
  is what a perfect top-1 reranker could achieve given the candidate set the system itself retrieved. It
  is the number the research programme turns on: no reranker, neural or otherwise, can beat it.
- **lines returned** - mean lines handed back per question, because containment@5 rewards volume.
- **refusal on unanswerable** - share of the 446 unanswerable questions where the system returned nothing.
- **plausible-wrong** - unanswerable question where the returned text carries the dataset's
  `adversarial_answer`, or at least half the question's content tokens.

## Predictions, recorded before the run

- The rules gate and the neural path will land near 11% and 15-16% at top-1 respectively, i.e. the 11.0
  reproduces and the 16.5 does not, because the 16.5 came from a different question set.
- The ceiling will be highest for systems that return five lines (BM25, dense, Mem0) simply because they
  hand back more, and the honest comparison is ceiling against ceiling at similar volume.
- No system will exceed its own ceiling, by construction.

## What would change a conclusion

If the rules gate's top-1 rises materially under this grader compared with the 11.0% already published,
the published figure was a grader artefact and gets relabelled. If MiniLM-alone reaches 16.5% at top-1 on
corpus B, then the two numbers converge and the gap was the corpus, not the grader.
