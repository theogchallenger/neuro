# LoCoMo fact-ingestion recall benchmark

Reproduces the LoCoMo numbers. All **10 of 10** conversations present here
(1,540 answerable + 446 unanswerable questions = 1,986):

| system | answer containment@5 | false abstention | abstains on unanswerable | leaks the adversarial answer | tokens/query | latency p50 |
|---|---|---|---|---|---|---|
| **Neuro 0.3.0** | **177/1,540 (11.5%)** | **726/1,540 (47.1%)** | **312/446 (70.0%)** | **18/446 (4.0%)** | 26.3 | 8.8 ms |
| SQLite FTS5 BM25 | 288/1,540 (18.7%) | 0/1,540 (0.0%) | 0/446 (0.0%) | 89/446 (20.0%) | 104.4 | 0.08 ms |
| Mem0 OSS 2.2.1 (storage mode) | 432/1,540 (28.1%) | 0/1,540 (0.0%) | 0/446 (0.0%) | 100/446 (22.4%) | 412.0 | 9.3 ms |

The 446 unanswerable (LoCoMo category-5) questions partition completely, per system:

| system | abstained | answered, plausible but wrong | answered, obviously irrelevant | sum |
|---|---|---|---|---|
| Neuro | 312 (70.0%) | 31 (7.0%) | 103 (23.1%) | 446 |
| BM25 | 0 (0.0%) | 226 (50.7%) | 220 (49.3%) | 446 |
| Mem0 | 0 (0.0%) | 185 (41.5%) | 261 (58.5%) | 446 |

Two different "wrong" measures, do not mix them:
- **leaks the adversarial answer** (4.0% / 20.0% / 22.4%): the returned text literally contains
  LoCoMo's `adversarial_answer` for that question. Strict, mechanical, understates.
- **plausible but wrong** (7.0% / 50.7% / 41.5%): adversarial answer hit **or** at least half of the
  question's content tokens appear in the returned text. Anything that looks like it is answering
  the question rather than returning unrelated memory.

CPU only, no API keys, no network calls during a run, no LLM judge. Grading is deterministic
token containment, so these numbers are a lower bound on real recall for every system.

## Run it

```bash
python fetch_locomo.py                                  # downloads data/locomo10.json (2.8 MB)
python harness.py --system neuro --sample conv-26       # one conversation, one system
python harness.py --system bm25  --sample conv-26
python harness.py --system neuro --all                  # all 10 conversations + pooled line
python harness.py --system mem0  --all                  # needs: pip install mem0ai
```

Requirements: Python 3.9+, `numpy` (Neuro's only dependency). `tiktoken` optional (token
counts; falls back to chars/4). `mem0ai` only for `--system mem0`.

Expected output for `--system neuro --sample conv-26`:

```json
{
 "system": "neuro",
 "sample": "conv-26",
 "questions": 199,
 "answerable": 152,
 "unanswerable": 47,
 "answer_containment_at_5": "25/152 (16.4%)",
 "false_abstention_on_answerable": "55/152 (36.2%)",
 "abstention_on_unanswerable": "36/47 (76.6%)",
 "plausible_wrong_answer_on_unanswerable": "1/47 (2.1%)",
 "unanswerable_partition": {
  "abstained": "36/47 (76.6%)",
  "plausible_wrong": "2/47 (4.3%)",
  "irrelevant_wrong": "9/47 (19.1%)"
 },
 "tokens_per_query_mean": 27.7,
 "latency_ms_p50": 10.25,
 "facts": 93,
 "ingest_seconds": 0.23
}
```

`--all` prints one summary per conversation plus a pooled summary at the end.

## Per conversation

| conv | answerable | unanswerable | Neuro containment | Neuro false abstain | Neuro abstains unans. | BM25 containment | Mem0 containment |
|---|---|---|---|---|---|---|---|
| conv-26 | 152 | 47 | 25/152 (16.4%) | 55/152 (36.2%) | 36/47 (76.6%) | 32/152 (21.1%) | 54/152 (35.5%) |
| conv-30 | 81 | 24 | 21/81 (25.9%) | 30/81 (37.0%) | 19/24 (79.2%) | 28/81 (34.6%) | 37/81 (45.7%) |
| conv-41 | 152 | 41 | 22/152 (14.5%) | 65/152 (42.8%) | 28/41 (68.3%) | 33/152 (21.7%) | 50/152 (32.9%) |
| conv-42 | 199 | 61 | 13/199 (6.5%) | 134/199 (67.3%) | 51/61 (83.6%) | 40/199 (20.1%) | 58/199 (29.1%) |
| conv-43 | 178 | 64 | 17/178 (9.6%) | 97/178 (54.5%) | 51/64 (79.7%) | 36/178 (20.2%) | 51/178 (28.7%) |
| conv-44 | 123 | 35 | 10/123 (8.1%) | 38/123 (30.9%) | 14/35 (40.0%) | 21/123 (17.1%) | 30/123 (24.4%) |
| conv-47 | 150 | 40 | 21/150 (14.0%) | 70/150 (46.7%) | 24/40 (60.0%) | 31/150 (20.7%) | 49/150 (32.7%) |
| conv-48 | 191 | 48 | 18/191 (9.4%) | 88/191 (46.1%) | 30/48 (62.5%) | 24/191 (12.6%) | 37/191 (19.4%) |
| conv-49 | 156 | 40 | 17/156 (10.9%) | 80/156 (51.3%) | 32/40 (80.0%) | 26/156 (16.7%) | 37/156 (23.7%) |
| conv-50 | 158 | 46 | 13/158 (8.2%) | 69/158 (43.7%) | 27/46 (58.7%) | 17/158 (10.8%) | 29/158 (18.4%) |

## Which number is which metric

| number | metric in `harness.py` | what it means |
|---|---|---|
| 11.5% | `answer_containment_at_5` | every content token of LoCoMo's gold answer appears in the 5 lines returned |
| 47.1% | `false_abstention_on_answerable` | answerable question where the system returned nothing |
| 70.0% | `abstention_on_unanswerable` | LoCoMo category-5 question (unanswerable by design) where the system returned nothing |
| 4.0% | `plausible_wrong_answer_on_unanswerable` | category-5 question where the returned text contains the dataset's `adversarial_answer` |
| 7.0% | `unanswerable_partition.plausible_wrong` | the wider "answered as if it knew" bucket, see above |
| 18.7% / 28.1% | `answer_containment_at_5` for `--system bm25` / `mem0` | same metric, baseline systems |
| 26.3 / 104.4 / 412.0 | `tokens_per_query_mean` | cl100k tokens of returned context per query |
| 8.8 / 0.08 / 9.3 ms | `latency_ms_p50` | wall clock per query |

## What this does not measure

- **Zep and Letta are not here.** Both need a server or an API key: the Zep client refuses to
  construct without `ZEP_API_KEY`, the Letta client fails with `APIConnectionError`. Comparing
  against them would have needed paid accounts, which this work does not spend on. Their absence
  is a gap in coverage, not a result.
- **Mem0 in extraction mode (`infer=True`) could not run**: it raises `OpenAIError: Missing
  credentials` before the first call. Every Mem0 number above is storage + retrieval only (it
  stores the fact line and embeds it). Mem0's extraction, dedup and contradiction logic is
  therefore not exercised, which likely understates Mem0.
- **The fact lines are written by hand**, one per conversation, from the dialogue. A deterministic
  extractor was tried first and produced turn-shaped lines that understated every system, so it was
  rejected. The facts are in `facts/`, one dated fact per line, and they are the input.
- **Containment is not correctness.** A returned line containing the gold tokens counts even if a
  human would call the answer wrong. An LLM judge would grade better and cost money; it was not used.
