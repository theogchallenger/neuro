# LoCoMo recall benchmark: two memory corpora

All 10 of 10 LoCoMo-10 conversations, 1,540 answerable + 446 unanswerable questions (1,986 total).
Two corpora, same harness, same questions, top_k=5, CPU only, no API keys, no LLM judge.
Grading is deterministic token containment, so every number here is a lower bound.

**Which statistic each number is.** Every rate in this file is *pooled over questions*: the
numerator and denominator are summed across all ten conversations, so a conversation with more
questions carries more weight. Where a per-conversation figure appears, it is labelled and carries
its own n. The two conventions differ and both are defensible, which is why they are never mixed:
plausible-but-wrong on corpus B is 54/446 = 12.1% pooled, and 12.3% with a standard deviation of
7.2 as an unweighted mean across the ten conversations. Quote the pooled figure unless the label
says otherwise.

## The finding

**How often Neuro refuses depends on how the memories are written, not on how many there are and
not on what the system can find.** Recall is flat across the two corpora (11.5% vs 12.3%); the
refusal rate is not (70.0% vs 58.5%), and neither is false abstention (47.1% vs 32.5%). The Corpus A
figures below were measured on 0.3.0 and are kept as history; current main produces the Corpus B
numbers.

## Corpus A: hand-written terse facts (`facts/`, 896 lines) - measured on 0.3.0, history

One dated line per fact, written by hand from each conversation's dialogue, the way an agent would
store a fact after a conversation: `[03 August 2023] Calvin took his Ferrari for a service.`

| system | answer containment@5 | false abstention | abstains on unanswerable | leaks adversarial answer | tokens/query | latency p50 |
|---|---|---|---|---|---|---|
| **Neuro 0.3.0** | **177/1,540 (11.5%)** | **726/1,540 (47.1%)** | **312/446 (70.0%)** | **18/446 (4.0%)** | 26.3 | 8.8 ms |
| SQLite FTS5 BM25 | 288/1,540 (18.7%) | 0 (0.0%) | 0 (0.0%) | 89/446 (20.0%) | 104.4 | 0.08 ms |
| Mem0 OSS 2.2.1 storage mode | 432/1,540 (28.1%) | 0 (0.0%) | 0 (0.0%) | 100/446 (22.4%) | 412.0 | 9.3 ms |

The 446 unanswerable questions, partitioned (each row sums to 446):

| system | abstained | plausible but wrong | answered, under half the question's tokens |
|---|---|---|---|
| Neuro | 312 (70.0%) | 31 (7.0%) | 103 (23.1%) |
| BM25 | 0 (0.0%) | 226 (50.7%) | 220 (49.3%) |
| Mem0 | 0 (0.0%) | 185 (41.5%) | 261 (58.5%) |

## Corpus B: LoCoMo's own observation memories (2,541 facts)

Built by `facts_from_observations.py` from the `observation` field shipped in `locomo10.json`.
Verbose multi-clause sentences, no date prefix, one fresh store per conversation. 2,541 fact lines
become 3,385 episodes inside Neuro, which splits compound sentences.

| system | answer containment@5 | false abstention | abstains on unanswerable | leaks adversarial answer | tokens/query | latency p50 |
|---|---|---|---|---|---|---|
| **Neuro, main at 23e33fb** | **189/1,540 (12.3%)** | **500/1,540 (32.5%)** | **261/446 (58.5%)** | **22/446 (4.9%)** | 28.2 | 15.8 ms |
| SQLite FTS5 BM25 | 351/1,540 (22.8%) | 0 (0.0%) | 0 (0.0%) | 193/446 (43.3%) | 89.0 | 0.18 ms |
| Mem0 OSS 2.2.1 storage mode | 555/1,540 (36.0%) | 0 (0.0%) | 0 (0.0%) | 156/446 (35.0%) | 337.4 | 10.3 ms |
The Mem0 row was measured on 0.3.0 and has not been re-run on current main: its local mode
pulls a large embedder and this repo spends nothing. BM25 was re-run on main and is unchanged.


Partition of the 446:

| system | abstained | plausible but wrong | answered, under half the question's tokens |
|---|---|---|---|
| Neuro | 261 (58.5%) | 54 (12.1%) | 131 (29.4%) |
| BM25 | 0 (0.0%) | 403 (90.4%) | 43 (9.6%) |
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

## Changelog

- 2026-12-29, after the recall fixes in #23, #25 and #26: Neuro containment 11.7% -> 12.3%, refusal on
  unanswerable 51.1% -> 58.5%, plausible-but-wrong 11.4% -> 12.1%. BM25 unchanged. Better on both axes.
