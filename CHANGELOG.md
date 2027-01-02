# Changelog

Every entry here is backed by a file in this repository. Numbers come from
`benchmarks/unified_grader/unified_table.csv` and the run files under
`benchmarks/locomo_fact_recall/`.

## 0.6.0

### Added: Unified `NeuroBrain` (`brain_memory/neuro_brain/`) — Frontier Neural Memory

- **4-Column Neural Cortex (`ENS-4`) + IDF-weighted ColBERT `MaxSim`** (`brain_memory/neuro_brain/cortex.py`): `29.1 MB` quantized `int8` `.npz` weights (`v5a`, `v5b`, `v5c` BiGRU, `v6`), pure NumPy offline CPU, zero PyTorch, zero regexes, zero external LLM.
- **Shared Tiny PFC Checker Head** (`brain_memory/neuro_brain/pfc.py`, `153 KB`): cross-interaction trap check reusing `v5a`'s shared token embedding space (zero duplicate embeddings).
- **Problem 27 — Live Continual Learning** (`brain_memory/neuro_brain/plasticity.py`): Benna-Fusi (2016) 3-beaker conserved-count cascade with Shannon context-level counting (`u1/u2/u3`) + JSON persistence (`save`/`load`). Full `LoCoMo-10` preserved (`AUC=0.7734`, `g@1=46.68%`, `g@5=65.76%`, `abst=85.87%`, `p50=2.88 ms`; Day 1 backward transfer `0.8604 -> 0.8604`, `+0.0000` forgetting).
- **Problem 29 — Autonomous Save & Recall** (`brain_memory/neuro_brain/automem.py`, `neuro-auto` CLI): zero-rule surprise-mass importance filter, duplicate/question-echo skip, stdin JSON hook mode (`--hook-recall` / `--hook-save`), and owner-only (`0600`) live event logging.
- **Problem 30 — Online Meaning Updates** (`brain_memory/neuro_brain/fast_memory.py`): `144 KB` surprise-gated `DeltaFastWeights` residual fast-weight memory (`0.22 ms`/update; `Slack -> Teams` error-correcting overwrite, zero forgetting on `LoCoMo-10`).
- **Live Head-to-Head Benchmark** (`benchmarks/LIVE-5WAY-COMPARISON.md`, `benchmarks/live_5way_conv0_summary.json`): live `LoCoMo-10 conv_0` (`184` facts, `199` QAs, `top_k=5`, zero LLM judge) against Zep Cloud v2, Mem0 Cloud, and SuperMemory.ai v5 — ungated `NeuroBrain` hit `#1` `cont@1=13.2%`, tied `#1` `cont@5=15.1%`, at `2.1 ms` (`309x–593x` faster, `$0`); gated `NeuroBrain` hit `93.6%` trap abstention and `2.1%` leak (`7x–10x` safer).
- **Issue fixes included from `main`**: `#64`–`#78` (`4493767`, `124ffc9`).
- **Tests**: adds `tests/test_v060_neuro_brain.py` (`4` new tests -> `162` total).

## 0.5.1

### Fixed: 19 open issues (`#45`–`#63`) — security, `neuro_forget`, MCP, CI, proof docs

- **`neuro-ui` security & validation (`#54`, `#56`, `#57`, `#60`)**: removed wildcard CORS (`*`), enforced loopback `Origin`/`Host` checks, required `{"confirm": true}` on `/api/reset`, capped `Content-Length` at `1 MiB` with a `5s` read timeout, and returned clean `400`/`413` JSON errors on malformed bodies or non-numeric `top_k`/`threshold`.
- **Data integrity & MCP (`#45`, `#46`, `#58`, `#59`, `#63`)**: `neuro_forget` now issues FTS5 external-content `'delete'` commands and persists `total_count`/`superseded_count`/`neg_count` to `meta_kv`; `tools/call` enforces required `text`/`query`; JSON-RPC `id: null` receives a response; emoji/non-alphanumeric-only memories are rejected.
- **Release & CI (`#47`, `#48`)**: synced `server.json` version and updated `publish-mcp.yml` to apply the tag version before polling PyPI.
- **Proof & docs (`#49`–`#53`, `#55`, `#61`, `#62`)**: added reproducible `benchmarks/locomo_v10_eval.py` and `benchmarks/locomo_v10_summary.json`, aligned `README.md`, `brain_memory/v10/README.md`, `benchmarks/unified_grader/README.md`, and `docs/WHAT-IS-NEURO.md`.
- **Tests**: `154` passing tests (`143` existing + `11` new regression tests in `tests/test_github_issues_45_to_63.py`).
- **Known open issue**: `#44` (legacy `mcp_server.py` port-update regex slot example) remains intentionally open pending the zero-rule temporal/update path in `0.6`.

## 0.5.0

### Added: Split CA3/CA1 engine & `neuro-ui` real-time graph

Adds the new zero-rule Split CA3/CA1 engine (`brain_memory/v10/`) and the `neuro-ui` console script (`brain_memory.v10.server:main`):

- **Zero regexes, zero hardcoded stopword/pronoun/verb lists, zero external NLP parsers, zero LLM tokens.**
- **Persistent lifetime word familiarity** (`neuro_lifetime_full.json`: 150,227 unique turns, 70,215 words, word document-frequency counts only, 1.0 MB).
- **Split CA3/CA1 retrieval & gate**: CA3 ranks dual memory packets (`[date_time] speaker: text` + linked raw turn) with BM25 length normalization, local DF, and fast prefix-3 morphology; CA1 gates strictly on the concise observation using continuous `imp^2 + imp^3` energy and lateral margin (`th=0.65`).
- **Real-time full-screen graph (`neuro-ui`)**: stdlib HTTP + Server-Sent Events (`/api/stream`) so any external AI agent calling local Neuro lights up the live neural graph in real time, with click-to-inspect node cards and local JSONL logging (`~/.neuro/live_events.jsonl`).
- **Measured on LoCoMo-10 (all 10 conversations, 1,540 answerable + 446 unanswerable traps, `th=0.65`)**: `AUC=0.765`, `g@1=46.7%`, `g@5=65.8%`, `cont@5=17.1%`, `cont@1=13.6%`, `false_abstention=44.4%`, `abstain=85.7%`, `plaus_wrong=14.3%`, `leak=5.4%`, `p50=1.47 ms` (vs `c2b3659`: `12.5%` `@5`, `10.8%` `@1`, `34.9%` `FA`, `61.4%` abstain, `17.0%` `plaus_wrong`, `6.1%` leak, `19.52 ms`).
- **Known gap**: irregular verbs (`eat` vs `ate`) do not share a character prefix and are not yet resolved without a future self-supervised context-link layer.
- Existing `neuro-mcp` server and all 137 prior tests remain unchanged; adds 6 new tests in `tests/test_neuro_v10.py` (143 total).

## 0.3.7

### Fixed: the package description carried two ratios from the previous build

Text only. Nothing in the code changed.

The description PyPI shows is built from `README.md`. At the 0.3.6 tag it still
said Mem0 is "3.8 times less likely" to be confidently wrong and finds the
answer "2.9 times as often", while the same page in the repository already said
4.0 and 3.0. Both repository figures are the correct arithmetic on the current
cells: 68.2 / 17.0 = 4.0, and 37.4 / 12.5 = 3.0. The 3.8 and 2.9 came from the
previous build's 17.9 and 12.7.

This release rebuilds the description from the corrected page, so the repository
and the package index state the same numbers. Two loose phrases in the same
family now state their number instead of "a third": `README.md` and
`docs/index.html` say 34.9% of the questions it could have answered.

## 0.3.6

### Fixed: a question no longer changes its answer by capitalisation, and "port" no longer matches a question about a portfolio

Two matching defects, each with a test written before the fix.

- The entity gate read names from capitalised query tokens only, so "what does
  nexus use?" got no gate while "What does Nexus use?" did: the same question,
  two different answers, and nothing in the output to say which one you got. A
  query word that a stored line capitalises now counts as a name whichever way it
  was typed (`tests/test_case_invariant_gate.py`).
- Word matching compared query words to stored words as substrings, so "port"
  matched "portfolio" and "cat" matched "category". The stored line answers a
  different question and the reply looks like any other hit. Words now match on
  token boundaries, with inflectional suffixes still allowed
  (`tests/test_token_boundary_matching.py`).

Measured on this build (`c2b3659`), corpus B, one stop list, cells from
`benchmarks/unified_grader/unified_table.csv`: matching on token boundaries and
making the entity gate case-invariant makes the gate stricter: on corpus B it
refuses 15 more questions it could have answered (523 to 538, p < 0.001 paired)
and 5 more it could not (269 to 274, p = 0.06), at the cost of 3 answers (195 to
192, p = 0.25).

## 0.3.2 (unreleased)

### Fixed: remembering a new fact could silently hide an old one

`remember()` could hide an unrelated fact about the same subject. When a
sentence carried a change word and exactly one earlier memory shared a word with
it, the older memory was marked superseded even if the two statements described
different things. "The redesign is led by Nadia" hid "The redesign is tracked as
PRJ-330", and the hidden fact stopped coming back from `recall()` with nothing
in the output to say it was gone.

Supersession now compares what the two sentences actually say. A fact is
replaced only when it states the same thing about the same subject with a
different value; a second attribute of the same subject is kept alongside the
first. Where the comparison cannot be made, the older behaviour is kept, because
a stale fact that is still visible costs less than a fact that is silently gone.
The four cases (same attribute with and without a change word, a second attribute
with and without a change word) are a regression test in
`tests/test_mcp_server.py`. A genuine update is now found whether or not the
sentence contains a change word; before, the version without one left the stale
value in place.

### Fixed: a semantic tag could answer on its own

Fixed: rows found through a semantic tag were returned with a fixed score of 3.5 and skipped the
word-alignment check, so a loosely related row could come back as an answer. Those rows now go
through the same scoring as every other candidate. On corpus B the rules gate moves from 13.8% to
12.7% at five lines, abstention on unanswerable questions from 56.3% to 60.3%, false abstention from
32.1% to 34.0%, plausible-wrong from 20.0% to 17.9% and irrelevant-wrong from 23.8% to 21.7%; the
neural path is unchanged at 27.5%, which is the check that the change is where we say it is.

### Fixed: the comparison table matches the committed CSV

The Neuro row in `benchmarks/unified_grader/unified_table.csv` was a generation
old: it described the pre-fix engine, not the build in this release. The BM25 and
Mem0 rows are engine-independent, so the table looked internally consistent and
nobody caught it. The row is now regenerated from the shipped build's own run
file, and the aggregation reads that run file rather than the stale rows file, so
the table cannot drift from the package again. The README's prose and its table
disagreed on the same two numbers, a "five times less likely than Mem0" claim was
wrong, Mem0's recall cell was labelled as five returned lines when the CSV records
it over up to 20 (at five lines it is 29.5%), one sentence about the dataset had
no artifact behind it and is gone, and the harness docstring no longer hard-codes
a set of numbers that matched no table. `docs/index.html` carried a whole
generation of stale cells and now reads the same values as the CSV.

### The numbers this release ships

LoCoMo corpus B, stop list v2, 1,986 questions. The pooled counts and the ten per-sample summaries
are in `benchmarks/locomo_fact_recall/runs/2026-12-29-neuro-1631c6b-v2-summary.json`; the
per-question rows behind them are regenerated by the command in
`benchmarks/locomo_fact_recall/REPRODUCE.md` at commit 1631c6b.

- 195 of 1,540 answerable questions contain the gold answer in the five returned lines: 12.7%. BM25 is
  23.8% at five lines, Mem0 37.4% over up to 20 (29.5% at five).
- It abstains on 269 of the 446 unanswerable questions (60.3%), is plausibly wrong on 80 (17.9%) and
  irrelevant on 97 (21.7%).
- It abstains on 523 of the 1,540 it could have answered (34.0%).
- Against Mem0's 68.2% plausible-wrong rate, Neuro is 3.8 times less likely to give a confident wrong
  answer. Of the answers it does give on unanswerable questions, 97 of 177 (55%) are obviously
  irrelevant to the question.

### Changed: a re-tagged release no longer fails

The publish workflow runs on any `v*` tag. Tagging a version PyPI already has
attempted a second upload and left a failed run on the repository's most visible
page. The publish step now skips an existing version instead of failing.

## 0.3.1

- `neuro_list` and `neuro_forget` tools, and a nearest-miss hint when a recall
  returns nothing.
- `--help` and `--version` on the command line.
- Store list and delete operations fixed for first use.
- The README no longer points at files that are not in the wheel, and documents
  `top_k` and the store path.
- Usage accounting: `neuro_stats` reports days active and whether this install
  came back for a second session. Local only, no network, no identifiers.
- CI: the Python 3.9 leg runs on an image where its interpreter exists.
