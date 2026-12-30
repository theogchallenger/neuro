# What Is Neuro

*Grounded in `theogchallenger/neuro` (clean clone tip `1afa775`, latest PyPI tag `v0.3.7`, signed benchmark build `c2b3659` / `0.3.6`), plus local read-only copies of `problem.md`, `RESEARCH.md`, and `EXPERIMENTS.md`.*

---

## Operating Principle: Proof, Not Claims

> **"humko koi cheez claim nahi karna hai, we have to prove it."** — Atul

We claim nothing; we prove everything through research and runnable code, not words. Nothing goes on a page, a post, a README, or a package description unless an artifact exists in the repository that anyone can re-run to verify it.

**Where reproducible artifacts live:**
- Signed run summaries: `benchmarks/locomo_fact_recall/runs/` (`2026-12-30-neuro-c2b3659-v2-summary.json`, `2026-12-29-neural-1631c6b-v2-summary.json`, `2026-12-29-neuro-1631c6b-v2-summary.json`, `2026-12-29-bm25-v2.json`, etc.)
- Aggregated benchmark CSVs: `benchmarks/unified_grader/unified_table.csv`, `benchmarks/unified_grader/overlap_matrix.csv`, `benchmarks/locomo_refusal_curve/results_v2.csv`
- Reproducible scripts: `benchmarks/locomo_fact_recall/harness.py`, `benchmarks/ablation_benchmark.py`, `benchmarks/prompt_cache_benchmark.py`, `benchmarks/token_benchmark.py`, `benchmarks/million_row_benchmark.py`
- Named regression tests: `tests/` (`python3 -m unittest discover -s tests -v`)

### Proof Table — Every Published Number & Its Reproducing Artifact

| # | Published Number | Build / Corpus | Artifact / Reproducing Command | Status |
| :--- | :--- | :--- | :--- | :--- |
| 1 | Neuro `containment@5` = `192/1540` (`12.5%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | `benchmarks/locomo_fact_recall/runs/2026-12-30-neuro-c2b3659-v2-summary.json` · `python3 benchmarks/locomo_fact_recall/harness.py --system neuro --all --facts-dir obs --stop-list v2` | **PROVEN** |
| 2 | Neuro `containment@1` = `166/1540` (`10.8%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 (`benchmarks/unified_grader/unified_table.csv`) | **PROVEN** |
| 3 | Neuro `ceiling_oracle@5` = `188/1540` (`12.2%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 (`single_line_oracle_of_returns` in `unified_table.csv`) | **PROVEN** |
| 4 | Neuro `false_abstention` = `538/1540` (`34.9%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 | **PROVEN** |
| 5 | Neuro `abstain` (446 unans.) = `274/446` (`61.4%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 | **PROVEN** |
| 6 | Neuro `plausible_wrong` (446) = `76/446` (`17.0%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 | **PROVEN** |
| 7 | Neuro `irrelevant_wrong` (446) = `96/446` (`21.5%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 | **PROVEN** |
| 8 | Neuro `tokens/query` = `20.3` (`cl100k_base`), `1.14` lines, `19.52 ms` p50 | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | Same as row 1 (`tiktoken` required) | **PROVEN** |
| 9 | `neuro_neural` (ungated): `27.5%` `@5`, `18.2%` `@1`, `81.6%` plausible-wrong, `88.9` tok | `1631c6b`, corpus B `obs/`, `v2` | `benchmarks/locomo_fact_recall/runs/2026-12-29-neural-1631c6b-v2-summary.json` & `unified_table.csv` | **PROVEN** |
| 10 | `bm25` (FTS5 top-5): `23.8%` `@5`, `15.6%` `@1`, `88.6%` plausible-wrong, `89.0` tok | corpus B `obs/`, `v2` | `benchmarks/locomo_fact_recall/runs/2026-12-29-bm25-v2.json` & `unified_table.csv` | **PROVEN** |
| 11 | `dense` (MiniLM-L6-v2 top-5): `29.5%` `@5`, `17.1%` `@1`, `50.4%` plausible-wrong, `83.5` tok | corpus B `obs/`, `v2` | `benchmarks/unified_grader/unified_table.csv` | **PROVEN** |
| 12 | `mem0` (OSS storage-only, up to 20 lines): `37.4%` `@5`, `17.1%` `@1`, `68.2%` plausible-wrong, `337.4` tok (`mem0_truncated_to_5`: `29.5%`) | corpus B `obs/`, `v2` | `benchmarks/unified_grader/unified_table.csv` (`infer=False`) | **PROVEN** |
| 13 | `4.0x` less likely than Mem0 to be confidently wrong (`68.2% / 17.0% = 4.01x`) | `c2b3659` vs `mem0` (`infer=False`), corpus B `obs/`, `v2` | Derived from rows 6 and 12 in `benchmarks/unified_grader/unified_table.csv` | **PROVEN** |
| 14 | 30-case ablation: Neuro `23/30` (`76.7%`), `0/8` wrong-recall, `7/22` FA; BM25 `13/30` (`43.3%`), `7/8` wrong-recall | `1afa775`, 10k distractors | `python3 benchmarks/ablation_benchmark.py` | **PROVEN** |
| 15 | Unit test suite: `133` tests on `1afa775` (`135` with local Problem 18 test) | `1afa775` / `3d04ddd` | `python3 -m unittest discover -s tests -v` (CI: `.github/workflows/ci.yml`) | **PROVEN** |
| 16 | Neuro `adversarial_leak` = `27/446` (`6.1%`) | `c2b3659` (`0.3.6`), corpus B `obs/`, `v2` | `benchmarks/locomo_fact_recall/runs/2026-12-30-neuro-c2b3659-v2-summary.json` | **PARTIAL / UNKNOWN DELTA** *(local re-run without `tiktoken` returned `25/446` / `26/446`; cause unknown)* |
| 17 | LongMemEval-S zero-rule prototype: `96.4%` Session Hit@5, `0.709` `_abs` AUROC | Isolated research script (NOT `neuro-mcp`) | Only in local/private `EXPERIMENTS.md` & `theogchallenger/neuro-research-sync` (not in public repo) | **UNPROVEN** *(in public repo)* |
| 18 | LoCoMo zero-rule prototype: `68.6%` Evidence Hit@5, `0.8150` unseen AUROC | Isolated research script (NOT `neuro-mcp`) | Only in local/private `EXPERIMENTS.md` & `theogchallenger/neuro-research-sync` (not in public repo) | **UNPROVEN** *(in public repo)* |
| 19 | `99.96%` token reduction vs full 10k-line history | Legacy full-history comparison | Not a fair memory-system baseline (`benchmarks/token_benchmark.py` compares vs full history, not Mem0/BM25) | **UNPROVEN** *(as competitive claim — retired)* |
| 20 | Head-to-head Zep / Letta recall or accuracy numbers | Not run | No artifact (`ZEP_API_KEY` / `APIConnectionError`) | **UNPROVEN** *(never measured)* |

---

## 1. What Neuro is

Neuro is a research project and local Python memory package (`neuro-agent-memory`) building human-inspired neurons so AI agents can store, update, and recall facts on CPU without calling an LLM API for memory operations. The long-term goal is a pure neuroscience-based memory engine (no hand-written linguistic rules, no keyword hacks, no LLM inside the memory layer). Today, the live MCP server ships as a working prototype whose abstention and update gates are still ordinary engineering rules rather than the neural simulation modules that live alongside it in the repository. It is a research company building human-inspired neurons — not an abstention product; abstention is one feature of recall.

---

## 2. The research thesis

### What a "neuron" means in this codebase
The codebase contains two distinct things under the same name:

1. **In the research/simulation modules** (`biophysics.py`, `human_neuron.py`, `living_neuron.py`, `living_human_neuron.py`, `cortical_layer.py`, `hippocampus.py`): mathematical simulations inspired by biological mechanisms (e.g., active dendrites, BCM sliding threshold, FlyHash-style sparse coding, Synaptic Tagging and Capture, homeostatic scaling, glial modulations).
2. **In the live MCP server** (`mcp_server.py` + `sqlite_store.py`): an episode row stored in SQLite WAL with metadata, a slot key, a `superseded` flag, and a dense/FTS5 retrieval path. Each stored fact or sentence is called a "neuron" in user-facing output (`total_neurons`, `neuron_id`), even though it is a database row scored by a mix of code rules and vector/keyword retrieval.

### How memories are stored and recalled (live path, `1afa775`)
- **Write (`remember`):** `PersistentNeuroMCP` splits incoming text into clauses (keeping a fact whole unless the clause after a comma carries its own subject, commit `b0499eb`), assigns slot keys and optional semantic tags, checks for contradicting or negating updates to supersede older rows (`superseded=1`), and persists rows in SQLite WAL (`sqlite_store.py`) indexed by SQLite FTS5.
- **Recall (`recall`):** Queries are stripped of framing words (`_content_query`), past-state intent is detected by regex, candidates are retrieved via `store.recall_candidates()` (plus optional semantic-tag candidates scored on the same path, and optional round-robin Neocortex neighbor expansion), filtered through `_filter_neural_hits()` and `_slot_qualifier_conflict()`, and either returned or abstained (`abstained: true`, with `nearest_miss` exposed when candidates existed below the gate).

### Genuinely neuroscience-derived vs. ordinary engineering

| Area | Status in `1afa775` |
| :--- | :--- |
| `biophysics.py` (1,420 lines, `0` `re.*(` calls), `human_neuron.py` (869 lines, `0` `re.*(`), `living_neuron.py` (225 lines, `1` `re.*(`) | Genuinely inspired by biophysical / neuroscience equations (dendritic integration, plasticity, homeostasis). **Not** the decision path in `neuro-mcp`. |
| `neocortex.py` (113 lines, `0` `re.*(`) + `neocortex_64d.npz` | Pre-built 64-D quantized semantic word-similarity bridge (pure NumPy cosine). Static lookup table, not online biological learning. |
| `sqlite_store.py` (766 lines, `0` `re.*(`) | Ordinary database engineering: SQLite WAL persistence + FTS5 BM25 keyword retrieval. |
| `mcp_server.py` (1,602 lines, `69` `re.*(` calls) | Ordinary engineering rules: regexes for past-state/negation/entities, stopword/ignore-word lists (`_BRANCH_IGNORE_WORDS`, `_STOP_WORDS`), slot-key templates, semantic-tag candidate lists, and numeric floor thresholds (`abstain_mv = 2.5`). |

### Where the code does not yet match the thesis
- **Live runtime ≠ neural modules:** The package's live `neuro-mcp` server is driven by `mcp_server.py` (69 `re.*(` calls + SQLite FTS5 + rule gates), not by the biophysical/zero-rule modules.
- **Static lexicon, not blank-slate understanding:** `neocortex_64d.npz` is a fixed pre-trained table. Unseen words (names, code identifiers, Hinglish, domain jargon) have no grounded representation.
- **Symbol grounding is unsolved:** In `problem.md` (Problem 17, merged with former Problem 27) and `EXPERIMENTS.md` (Runs 1–21), matching words or vectors does not yet understand meaning, relations, or who owns a fact.
- **Exact zero-rule solve gate not reached:** `EXPERIMENTS.md` sets a `99.9%` solve gate before anything enters `brain_memory/core/`; no pure zero-rule experiment has cleared it yet.

*Unknown:* Which biological mechanism (if any) will cleanly replace the rule-based update, negation, and abstention gates at `100k–10M` scale without sacrificing recall or accuracy.

---

## 3. What it does today

### Signed Benchmark — LoCoMo Corpus B (`obs/`, stop-list `v2`, build `c2b3659` / `0.3.6`)
Source: `benchmarks/unified_grader/unified_table.csv` and `benchmarks/locomo_fact_recall/runs/2026-12-30-neuro-c2b3659-v2-summary.json` (`1,986` questions: `1,540` answerable, `446` unanswerable). All token counts use `cl100k_base` (`tiktoken`).

| System | Containment@1 | Containment@5 | Abstain (446 unans.) | Plausible-wrong (446) | Irrelevant-wrong (446) | Adversarial leak (446) | False abstention (1,540) | Tokens/q | Latency p50 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`neuro` (`c2b3659`, gated)** | `166/1540` (`10.8%`) | `192/1540` (`12.5%`) | `274/446` (`61.4%`) | `76/446` (`17.0%`) | `96/446` (`21.5%`) | `27/446` (`6.1%`) | `538/1540` (`34.9%`) | `20.3` | `19.52 ms` |
| `neuro_neural` (ungated top-5, `1631c6b`) | `281/1540` (`18.2%`) | `424/1540` (`27.5%`) | `0/446` (`0.0%`) | `364/446` (`81.6%`) | `82/446` (`18.4%`) | `193/446` (`43.3%`) | `0/1540` (`0.0%`) | `88.9` | `19.72 ms` |
| `bm25` (FTS5 top-5) | `240/1540` (`15.6%`) | `366/1540` (`23.8%`) | `0/446` (`0.0%`) | `395/446` (`88.6%`) | `51/446` (`11.4%`) | `198/446` (`44.4%`) | `0/1540` (`0.0%`) | `89.0` | `0.22 ms` |
| `dense` (MiniLM-L6-v2 top-5) | `264/1540` (`17.1%`) | `455/1540` (`29.5%`) | `0/446` (`0.0%`) | `225/446` (`50.4%`) | `221/446` (`49.6%`) | `107/446` (`24.0%`) | `0/1540` (`0.0%`) | `83.5` | `7.62 ms` |
| `mem0` (OSS storage-only, up to 20 lines) | `264/1540` (`17.1%`) | `576/1540` (`37.4%`) | `0/446` (`0.0%`) | `304/446` (`68.2%`) | `142/446` (`31.8%`) | `159/446` (`35.7%`) | `0/1540` (`0.0%`) | `337.4` | `11.41 ms` |
| `mem0_truncated_to_5` | `264/1540` (`17.1%`) | `455/1540` (`29.5%`) | `0/446` (`0.0%`) | `225/446` (`50.4%`) | `221/446` (`49.6%`) | `107/446` (`24.0%`) | `0/1540` (`0.0%`) | `83.5` | `—` |

### Other measured results (different suites / builds)
- **30-case ablation (`benchmarks/ablation_benchmark.py`, build `1afa775`, 10,000 distractors):** Neuro `23/30` (`76.7%`) overall, `0/8` (`0.0%`) unknown wrong-recall, `7/22` (`31.8%`) false-abstain (`3.93 ms` avg); BM25 `13/30` (`43.3%`), `7/8` (`87.5%`) unknown wrong-recall (`0.17 ms` avg).
- **Separate isolated research prototypes (NOT integrated into `neuro-mcp`, logged in `EXPERIMENTS.md`):** LongMemEval-S full-500 zero-rule prototype reported `96.4%` Session Hit@5 (`453/470`) and `0.709` `_abs` AUROC; LoCoMo zero-rule prototype reported `68.6%` Evidence Hit@5 and `0.8150` unseen AUROC (`unified_part22_nmda_sweep.py`). These are research-branch measurements on different metrics (session/evidence hit and AUROC), not `neuro-mcp` containment numbers.

### Caveats
- **On recall, Neuro is last of the three systems measured** on corpus B (`12.5%` containment@5 vs `23.8%` BM25, `29.5%` Mem0@5, `37.4%` Mem0@20).
- **The `4.0x` Mem0 ratio** compares the unanswerable partition's `plausible_wrong` cell: `68.2% / 17.0% = 4.01x` (Mem0 storage-only vs Neuro `c2b3659`). It does **not** use the stricter `adversarial_leak` cell (`35.7%` vs `6.1%`, `5.85x`).
- **Mem0 ran storage-only (`infer=False`).** Mem0's LLM extraction, dedup, and contradiction paths were not exercised because no OpenAI key is used.
- **Zep and Letta were not benchmarked** (Zep requires `ZEP_API_KEY`; Letta fails with `APIConnectionError`).
- **The `abstain` decision in `c2b3659` is hand-written rules, not the neuron simulation.**
- **Every number must carry its build label** (mixing `1631c6b` and `c2b3659` or corpus A and corpus B breaks comparisons).
- **Local `data/locomo10.json` note:** a read-only re-run of `c2b3659` without `tiktoken` reproduced every pooled cell verbatim except `adversarial_leak` (`25/446` vs signed `27/446`); cause currently **unknown**.

---

## 4. How to work on it

### Repository layout (`theogchallenger/neuro`, `1afa775`)
- `brain_memory/` — package source (`mcp_server.py`, `sqlite_store.py`, `neocortex.py`, `neocortex_64d.npz`, plus neuroscience simulation modules `biophysics.py`, `human_neuron.py`, `living_neuron.py`, `living_human_neuron.py`, `cortical_layer.py`, `hippocampus.py`, `sensory_cortex.py`, `unified_brain.py`, `vectorized_cortex.py`, `broca_generator.py`, `embedder.py`, `verify.py`, `benchmark_suite.py`, `human_cli.py`, `living_cli.py`).
- `tests/` — unittest suite (`133` tests on `1afa775`, `135` with the local Problem 18 docs contract test).
- `benchmarks/` — `locomo_fact_recall/` (corpus A `facts/`, corpus B `obs/`, `harness.py`, `runs/`), `unified_grader/` (`unified_table.csv`, `aggregate.py`), `locomo_refusal_curve/`, `discrimination/` (`ADN-388`), `ablation_benchmark.py`, `million_row_benchmark.py`, `prompt_cache_benchmark.py`, `token_benchmark.py`.
- `docs/` — project documentation and GitHub Pages (`index.html`).
- `.github/workflows/` — CI (`ci.yml`, `tests.yml`, `publish.yml`, `benchmark.yml`).
- **Outside the public repo:** `problem.md`, `RESEARCH.md`, and `EXPERIMENTS.md` live locally in `/Users/atul/Neuro AI` (untracked) and are backed up in private repo `theogchallenger/neuro-research-sync`.

### Test command
From `.github/workflows/ci.yml` and `.github/workflows/publish.yml`:
```bash
python3 -m unittest discover -s tests -v
```
(`tests.yml` also runs `python -m pytest -q tests` after `pip install -e . pytest`.)

### How a change is made and verified
1. Work in a clean clone (do not mix uncommitted research files with release commits).
2. For bug fixes, write a failing regression test first, run it to confirm it fails, implement the minimal fix, and re-run the suite until green.
3. Verify every written file with `shasum -a 256` and check `git ls-files` for duplicate upload artifacts (e.g., `NAME (2).ext`).
4. For benchmark numbers, record the exact command, corpus, stop-list (`v1` vs `v2`), and **build commit SHA**. Never update a table cell from memory or mix builds.
5. Do not integrate experimental zero-rule prototypes into `brain_memory/` production code until they pass the benchmark gates and Atul approves.

### What the board is
The shared Google Sheet tracking shipped releases, open rows, benchmark numbers, and priorities:
<https://docs.google.com/spreadsheets/d/1JeMA1G4sU15eRSUt9wTYRj-8JoQB5rMTvz1PHyy12lU/edit>

*(Exact current row contents outside what is handed off in chat are **unknown** without reading the sheet.)*

---

## 5. What NOT to claim

Neuro **does not get sold as an abstention product; abstention is a feature.**

- **Do not claim** the live `neuro-mcp` server is pure zero-rule neuroscience today. `brain_memory/mcp_server.py` has `69` `re.*(` calls, word-lists, slot-key templates, numeric thresholds, and SQLite FTS5.
- **Do not claim** Neuro understands real-world meaning or solves symbol grounding. That is open inside Problem 17.
- **Do not claim** Neuro beats BM25 or Mem0 on recall. On LoCoMo corpus B (`c2b3659`), Neuro is last at `12.5%` containment@5 vs `23.8%` (BM25), `29.5%` (Mem0@5), and `37.4%` (Mem0@20).
- **Do not claim** the `4.0x` comparison against Mem0 is against Mem0's full LLM pipeline. Mem0 ran storage-only (`infer=False`), and the `4.0x` figure is on `plausible_wrong` (`68.2%` vs `17.0%`), not `adversarial_leak`.
- **Do not claim** head-to-head results against Zep or Letta. Neither has been benchmarked.
- **Do not claim** the biophysical simulations (`biophysics.py`, spiking, ATP, dCaAP XOR) are proven to improve `neuro-mcp` recall accuracy. They are separate research modules.
- **Do not claim** `99.96%` token reduction against full-history prompts as a fair engineering comparison against Mem0, Zep, or Letta, which also retrieve snippets.
- **Do not claim** Problem 17's `99.9%` solve gate or the `v0.5` pure-neuroscience migration (Problem 25) is complete. Both remain open.
- **Do not quote any number without its build name, corpus, and stop-list version**, and do not mix `EXPERIMENTS.md` prototype metrics (Session/Evidence Hit@5, AUROC) with `neuro-mcp` containment metrics.
- **Do not claim** `tiktoken` falls back to `chars/4`; `harness.py` raises `RuntimeError` if `tiktoken` is missing.
