# LoCoMo recall benchmark: two memory corpora

All 10 of 10 LoCoMo-10 conversations, 1,540 answerable + 446 unanswerable questions (1,986 total).
Two corpora, same harness, same questions, top_k=5, CPU only, no API keys, no LLM judge.
Grading is deterministic token containment, so every number here is a lower bound.

## The finding

**How often Neuro refuses depends on how the memories are written, not on how many there are and
not on what the system can find.** Recall is flat across the two corpora (11.8% vs 12.3%
containment@5, 9.4% vs 10.6% containment@1 on main); the refusal rate is not (69.7% vs 58.5%), and
neither is false abstention (47.3% vs 32.5%).

## Two metrics, and why

**`answer_containment@5` rewards returning more text.** A system that hands back five lines instead
of one gets five chances to contain the gold answer's tokens, and the metric cannot tell that apart
from finding the answer. Measured here: widening the gate so more candidates get through moved
containment from 12.2% to 13.2%, and the entire gain was volume - mean lines returned 1.43 -> 1.56,
mean characters 111 -> 122, containment@1 163 -> 164 questions (one in 1,540), total wrong answers
unchanged.

**`answer_containment@1` cannot be gamed that way**: the same test on the top-1 returned line only.
When systems return different amounts of text - Neuro averages 1.4 lines, a thresholded BM25 returns
five, Mem0 returns twenty - top-1 is the metric to trust and containment@5 is secondary. Both are
reported below, with mean lines and characters so the volume gap is visible.

## Corpus A: hand-written terse facts (`facts/`, 829 lines)

One dated line per fact, written by hand from each conversation's dialogue, the way an agent would
store a fact after a conversation: `[03 August 2023] Calvin took his Ferrari for a service.`

| system | containment@5 | **containment@1** | lines | chars | false abstention | abstains on unanswerable | leaks adversarial | tokens/query | p50 |
|---|---|---|---|---|---|---|---|---|---|
| **Neuro (main 72d137f)** | 181/1,540 (11.8%) | **144/1,540 (9.4%)** | 1.27 | 94.8 | 47.3% | 69.7% | 3.8% | 24.2 | 11.5 ms |
| SQLite FTS5 BM25 | 288/1,540 (18.7%) | **174/1,540 (11.3%)** | 4.99 | 381 | 0.0% | 0.0% | 20.0% | 104.4 | 0.08 ms |
| Mem0 OSS 2.2.1 storage mode | 432/1,540 (28.1%) | **206/1,540 (13.4%)** | 19.98 | 1,502 | 0.0% | 0.0% | 22.4% | 412.0 | 9.3 ms |

On 0.3.0 the Neuro row read 177/1,540 (11.5%) containment@5; main gives 11.8% because of the
speaker-prefix supersession fix. 11.5% stays as the 0.3.0 history row.

The Neuro row above is measured at 72d137f with `harness.py --system neuro --all`, and that run is
committed as `runs/2026-12-29-72d137f.json` (both corpora, pooled and per sample). Its cells read 47.1% / 4.0% / 26.3 tokens in
the 23e33fb copy of this file; the engine changed after that row was written (question framing is
stripped before scoring), so the same 181 and 144 questions now cost 24.2 tokens each and the same
partition reads 311 / 31 / 104. Re-run it rather than quoting either version from memory.

The 446 unanswerable questions, partitioned (each row sums to 446):

| system | abstained | plausible but wrong | answered, under half the question's tokens |
|---|---|---|---|
| Neuro | 311 (69.7%) | 31 (7.0%) | 104 (23.3%) |
| BM25 | 0 (0.0%) | 226 (50.7%) | 220 (49.3%) |
| Mem0 | 0 (0.0%) | 185 (41.5%) | 261 (58.5%) |

## Corpus B: LoCoMo's own observation memories (2,541 facts)

Built by `facts_from_observations.py` from the `observation` field shipped in `locomo10.json`.
Verbose multi-clause sentences, no date prefix, one fresh store per conversation. 2,541 fact lines
become 3,385 episodes inside Neuro, which splits compound sentences.

| system | containment@5 | **containment@1** | lines | chars | false abstention | abstains on unanswerable | leaks adversarial | tokens/query | p50 |
|---|---|---|---|---|---|---|---|---|---|
| **Neuro (main 23e33fb)** | 189/1,540 (12.3%) | **163/1,540 (10.6%)** | 1.43 | 112 | 32.5% | 58.5% | 4.9% | 28.2 | 15.8 ms |
| SQLite FTS5 BM25 | 351/1,540 (22.8%) | **232/1,540 (15.1%)** | 5.00 | 441 | 0.0% | 0.0% | 43.3% | 89.0 | 0.18 ms |
| Mem0 OSS 2.2.1 storage mode | 555/1,540 (36.0%) | **256/1,540 (16.6%)** | 19.99 | 1,682 | 0.0% | 0.0% | 35.0% | 337.4 | 10.3 ms |

At containment@5 Mem0 leads Neuro by 23.7 points; at containment@1 it leads by 6.0. Most of that
apparent advantage was the twenty lines it returns per query. Against BM25 the gap falls from 10.5
points to 4.5, so roughly half of Neuro's recall deficit on this corpus was volume and the other half
is real.

Partition of the 446 (counts first, percentages rounded to one decimal from the count):

| system | abstained | plausible but wrong | answered, under half the question's tokens |
|---|---|---|---|
| Neuro | 261 (58.5%) | 54 (12.1%) | 131 (29.4%) |
| BM25 | 0 (0.0%) | 411 (92.2%) | 35 (7.8%) |
| Mem0 | 0 (0.0%) | 266 (59.6%) | 180 (40.4%) |

**Do not confuse plausible-but-wrong with the adversarial-answer leak.** The harness also reports
`leaks_adversarial_answer`, which counts only answers whose returned text contains LoCoMo's
`adversarial_answer` string for that question: 22/446 (4.9%) for Neuro on corpus B. That is a
stricter, different metric. It must never be quoted as plausible-but-wrong, or the other way round.

## The date-prefix trap (read before you build a corpus)

An earlier version of corpus B prefixed the session date onto every line,
`[1:56 pm on 8 May 2023] Caroline attended an LGBTQ support group...`, on the theory that a memory
should carry its date. It produced containment 309/1,540 (20.1%), false abstention 19.9% and
refusal 42.4% - a 9-point containment gain over corpus A that looks like a result and is an
artefact. Two effects, both measured:

1. 266 of the 1,540 answerable gold answers contain a month name or a four-digit year. Stamping a
   date onto every memory means any returned line satisfies those answers for free: 29/266
   contained with the prefix, 1/266 without.
2. The extra tokens change FTS5 scoring, so different lines are retrieved at all: containment on
   the 1,274 non-date answers went 179 without the prefix to 280 with it.

Never prefix dates onto the corpus, and never grade a corpus against gold answers whose tokens the
corpus construction itself injects. If you must store dates, store them as metadata, not as text.

## Run it

```bash
python fetch_locomo.py                                        # data/locomo10.json (2.8 MB)
python harness.py --system neuro --sample conv-26             # corpus A, one conversation
python harness.py --system neuro --all                        # corpus A, all 10 + pooled
python facts_from_observations.py conv-26 > obs/conv-26.txt   # build corpus B
python harness.py --system neuro --all --facts-dir obs        # corpus B, all 10 + pooled
python harness.py --system mem0 --all                         # needs: pip install mem0ai
```

Requirements: Python 3.9+, `numpy` (Neuro's only dependency). `tiktoken` optional (token counts;
falls back to chars/4). `mem0ai` only for `--system mem0`. Mem0 needs one process per conversation
or its local qdrant store collides with itself (`storage folder already accessed by another
instance`); the harness does that per sample.

Expected output for `--system neuro --sample conv-26` (corpus A):

```json
{
 "system": "neuro", "sample": "conv-26", "questions": 199,
 "answerable": 152, "unanswerable": 47,
 "answer_containment_at_5": "25/152 (16.4%)",
 "false_abstention_on_answerable": "55/152 (36.2%)",
 "abstention_on_unanswerable": "36/47 (76.6%)",
 "plausible_wrong_answer_on_unanswerable": "1/47 (2.1%)",
 "unanswerable_partition": {"abstained": "36/47 (76.6%)", "plausible_wrong": "2/47 (4.3%)",
                            "irrelevant_wrong": "9/47 (19.1%)"},
 "tokens_per_query_mean": 27.7, "latency_ms_p50": 10.25, "facts": 93, "ingest_seconds": 0.23
}
```

## Definitions

- **abstained** - `PersistentNeuroMCP.recall()` returns `abstained = (len(kept) == 0)`
  (`brain_memory/mcp_server.py:785`); `kept` is the hit list, and the returned `answer` is those
  same hit texts joined (`mcp_server.py:782-783`). No other text is ever returned.
- **plausible but wrong** - the returned text contains LoCoMo's `adversarial_answer` for that
  question, or at least half of the question's content tokens.
- **answered, under half the question's tokens** - returned text that carries neither. This is not
  "shares no token": measured across all 446, every answered question shares at least 10% of the
  question's tokens, and the bucket is everything under the 50% line.
- **answer containment@5** - every content token of the gold answer appears in the 5 returned
  lines. Not correctness; a returned line that happens to carry the tokens counts.
- **leaks adversarial answer** - the stricter wrong-answer count, substring match only. It
  understates, because a wrong answer phrased differently misses the string.

## What this does not measure

- **Zep and Letta are absent.** The Zep client refuses to construct without `ZEP_API_KEY`; the
  Letta client fails with `APIConnectionError`. Both need a paid account or a server, which this
  work does not spend on. A gap in coverage, not a result.
- **Mem0 ran storage-only.** `infer=True` raises `OpenAIError: Missing credentials` before the
  first call, so Mem0 stores and embeds the line without its extraction, dedup or contradiction
  logic. That likely understates Mem0.
- **Corpus A is hand-written.** A deterministic extractor was tried first and produced turn-shaped
  lines that understated every system, so it was rejected. Corpus A is the honest terse case;
  corpus B is the honest realistic case. Neither is the user's actual memory.
