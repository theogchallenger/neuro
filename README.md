<!-- mcp-name: io.github.theogchallenger/neuro -->

## What this is

Neuro is a memory layer for AI agents that runs on your own machine. Your agent hands it text to remember; later it asks a question and gets back the lines that match, or nothing at all.

The "or nothing" is the part the project cares about. Memory systems usually answer every query, and to the agent reading the result a confidently wrong fact looks identical to a true one. Neuro decides whether to answer before it answers: if the retrieved lines do not clear a score floor and share enough of the question's words, it returns an empty list, and the calling agent knows it has nothing rather than something plausible.

The numbers immediately below are for the **`neuro-mcp` server** (build `c2b3659`, `0.3.6`, the rule-based gate that powers `neuro-mcp` today). Version `0.5.0` also ships the newer zero-rule **Split CA3/CA1 engine** (`brain_memory/v10/`) and **`neuro-ui`** live graph — see [New in 0.5.0](#new-in-050-split-ca3ca1-engine--real-time-graph-neuro-ui) below for its separate benchmark row (`benchmarks/locomo_v10_eval.py`).

On LoCoMo corpus B, 1,986 questions over 2,541 memory facts, that decision costs recall: Neuro carries the right answer's words in its five returned lines (the benchmark's `top_k=5`; the server's default is 12) 12.5% of the time, and refuses 61.4% of the questions that have no answer in memory. On the same corpus plain keyword search reaches 23.8% recall and refuses nothing, and open-source Mem0 reaches 37.4% over up to 20 returned lines, its own default, so on recall Neuro is last of the three systems measured (Mem0 at five lines is 29.5%, still ahead of Neuro). All three figures are corpus B on one stop list, from `benchmarks/unified_grader/unified_table.csv`. The abstention step is hand-written rules, not the neuron simulation the package also contains; the repository's benchmark is published so all of that can be checked and argued with rather than taken on trust.

One Python package, one SQLite file, CPU only, no API key, no account, nothing sent anywhere by default.


<p align="center">
  <img src="assets/neuro-mark.png" width="88" alt="Neuro">
</p>

<h1 align="center">Neuro</h1>

<p align="center"><strong>Memory for AI agents that returns nothing when its retrieval is weak.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/neuro-agent-memory/"><img alt="PyPI" src="https://img.shields.io/pypi/v/neuro-agent-memory"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="LLM tokens" src="https://img.shields.io/badge/LLM%20tokens-0-brightgreen">
  <img alt="CPU only" src="https://img.shields.io/badge/CPU-only-lightgrey">
  <a href="https://mcpservers.org/servers/theogchallenger/neuro"><img alt="Listed on mcpservers.org" src="https://mcpservers.org/badge.svg"></a>
</p>

Try it in one command, before you configure anything:

```bash
pip install -U neuro-agent-memory && neuro-mcp --demo
```

### New in 0.6.0: Unified `NeuroBrain` (Frontier Neural Memory)

`0.6.0` brings our unified, offline CPU **`NeuroBrain`** package (`brain_memory/neuro_brain/`) — **zero PyTorch, zero external LLM, zero regexes, zero API cost**:

- **4-Column Neural Cortex (`ENS-4`) + IDF-weighted ColBERT `MaxSim`**: trained from scratch on public QA/paraphrase corpora (zero `LoCoMo` leakage, `29.1 MB` quantized `int8` `.npz` weights, pure NumPy).
- **Shared Tiny PFC Checker Head (`153 KB`, zero duplicate embeddings)**: cross-interaction trap check reusing `v5a`'s shared token embedding space.
- **Problem 27 — Live Continual Learning (`BennaFusiPlasticity`)**: 3-beaker conserved-count cascade with Shannon context-level counting (speaker names repeating in 1 chat stay sharp forever; global filler habituates naturally).
- **Problem 29 — Autonomous Save & Recall (`AutoMemoryMiddleware` / `neuro-auto`)**: zero-rule surprise-mass importance filter + duplicate/question-echo skip + hook CLI (`--hook-recall` / `--hook-save`) + private `0600` live events.
- **Problem 30 — Online Meaning Updates (`DeltaFastWeights`)**: `144 KB` surprise-gated Delta-rule fast-weight memory (`0.22 ms`/update on CPU; `Slack → Teams` overwrite without touching frozen base weights).

#### Verified Live Head-to-Head (`LoCoMo-10 conv_0`: `184` facts, `199` QAs, `top_k=5`, zero LLM judge)

Full reproducible summary: [`benchmarks/LIVE-5WAY-COMPARISON.md`](benchmarks/LIVE-5WAY-COMPARISON.md)

| System | `cont@1` | `cont@5` | `abstain` (traps) | `adv_leak` | `p50` Latency | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NeuroBrain` (`unified`, no gate)** | **`13.2%`** | **`15.1%`** | `0.0%` | `21.3%` | **`2.1 ms`** | **`$0` (MIT)** |
| Zep Cloud v2 *(settled live API)* | `11.8%` | `13.2%` | `0.0%` | `14.9%` | `1,246.2 ms` | Paid API |
| Mem0 Cloud *(settled live API)* | `10.5%` | **`15.1%`** | `0.0%` | `21.3%` | `648.3 ms` | Paid API |
| SuperMemory.ai v5 *(`hybrid` live API)* | `7.9%` | **`15.1%`** | `14.9%` | `19.1%` | `1,156.2 ms` | Paid API |
| **`NeuroBrain` (`unified`, `th=0.65` gate)** | `8.6%` | `9.9%` | **`93.6%`** | **`2.1%`** | **`2.1 ms`** | **`$0` (MIT)** |

*(Full 10-conversation `LoCoMo-10`, `1,986` QAs: `AUC=0.7734`, `gold@1=46.68%`, `gold@5=65.76%`, ungated `cont@1=20.91%`, gated `abstain=85.87%`, `p50=2.88 ms`. See `benchmarks/LIVE-5WAY-COMPARISON.md` for honest disclosures on Letta Cloud, SuperMemory `memories` mode, and date-preservation findings.)*

```python
from brain_memory.neuro_brain import NeuroBrain, AutoMemoryMiddleware

brain = NeuroBrain(plastic_mode=True)
brain.learn("Team Alpha switched from Slack to Teams.", speaker="Atul")
best, top_p, conf, signals = brain.recall("What chat app does Team Alpha use now?")

# Or automatic save & recall without manual calls:
mw = AutoMemoryMiddleware(brain=brain)
print(mw.process_turn("Team Alpha backend server runs on port 9443 now."))
```

### New in 0.5.0: Split CA3/CA1 Engine & Real-Time Graph (`neuro-ui`)

![Live full-screen neural graph from neuro-ui: three glowing cyan neuron nodes (Instinct AI, AntiGravity, Muse AI) connected to shared indigo anchor hubs on a dark canvas](assets/neuro-v10-graph.png)

`0.5.0` ships a new portable, zero-LLM, zero-regex **Split CA3/CA1 engine** (`brain_memory/v10/`) and the real-time **`neuro-ui`** live graph server.

#### How to access & use `0.5.0`

**1. Install & launch the live graph** (starts blank-slate at `http://127.0.0.1:8765`):

```bash
pip install -U neuro-agent-memory==0.5.0
neuro-ui
```

**2. Watch external AI agents fire neurons live** (in a second terminal):

```bash
python3 -m brain_memory.v10.simulate_ai_agent
```

- **Click any node** to inspect its full text, speaker, date/time, and anchors (`Esc` or click empty space to close).
- **Drag any node** to rearrange the graph.
- All live events are logged locally to `~/.neuro/live_events.jsonl`.

**3. Connect ANY AI platform via local HTTP + SSE:**

| Endpoint | Method | Purpose |
| :--- | :--- | :--- |
| `/` | `GET` | Full-screen real-time neural graph UI |
| `/api/stream` | `GET` | Live Server-Sent Events (`SSE`) stream |
| `/api/state` | `GET` | Current graph nodes, edges, and lifetime stats |
| `/api/ingest` | `POST` | `{ "source": "claude", "speaker": "Atul", "date_time": "...", "text": "..." }` |
| `/api/recall` | `POST` | `{ "source": "claude", "query": "...", "threshold": 0.65, "mode": "auto" }` |
| `/api/reset` | `POST` | `{ "confirm": true }` — Reset store back to blank-slate (returns `400` without `confirm: true`) |

**4. Use directly from Python (offline CPU, 0 LLM tokens):**

```python
from brain_memory.v10 import NeuroEngine

eng = NeuroEngine()
eng.ingest_packet("I am using Instinct AI for research purposes only", speaker="Atul", date_time="1 Jan 2027")
hits, top_candidates, confidence = eng.recall("What does Instinct AI do in my team?", thresh=0.65)
print(hits[0]["text"] if hits else "<ABSTAIN>", round(confidence, 3))
```

See [`brain_memory/v10/README.md`](brain_memory/v10/README.md) for architecture details.

**Measured on LoCoMo-10 (all 10 conversations, 1,540 answerable + 446 unanswerable traps, `th=0.65`, zero regexes/stopwords/LLM):**

| System | `AUC` | `g@5` | `cont@5` | `cont@1` | `FA` | `abstain` | `answered_unans` | `leak` | `p50` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Signed `c2b3659` (`0.3.6`, 69 regexes) | — | — | `12.5%` | `10.8%` | `34.9%` | `61.4%` | `38.6%` *(17.0% plausW)* | `6.1%` | `19.52 ms` |
| **0.5.0 Split CA3/CA1 (`th=0.65`, zero rules)** | **`0.765`** | **`65.8%`** | **`17.1%`** | **`13.6%`** | **`44.4%`** | **`85.7%`** | **`14.3%`** | **`5.4%`** | **`1.47 ms`** |

*Known gap:* irregular verbs (`eat` vs `ate`) do not share a character prefix and remain unsolved in this engine. Existing `neuro-mcp` numbers below remain scoped to build `c2b3659` (`benchmarks/unified_grader/unified_table.csv`).

It stores three facts about a fictional project, asks about one of them, then asks something it was
never told. The first answer comes back with the line it matched; the second returns nothing and shows
the line it nearly matched. A few seconds, no MCP client, no network, and a throwaway store that is
deleted when it exits.

![Terminal recording of neuro-mcp --demo: three facts saved about a fictional Kestrel project, the shipping-date question answered with the 14 March line at 6.80 mV, then a question about team size returning nothing with the closest line and why it was not returned](assets/neuro-demo.gif)

Neuro is a local memory layer for AI agents, exposed as an MCP server. It stores
facts, updates contradictions, and recalls on your CPU with zero LLM tokens, no
embeddings and no API key.

Most memory systems answer every query. For a memory layer that is the wrong
default: the agent has no way to tell a recalled fact from a confident guess.
Neuro returns nothing when the lines it retrieved score below a floor and share too few of the question's words. That is a test of the retrieval, not a check of whether the answer is in memory, which is why it also returns nothing on 34.9% of the questions it could have answered.

## Where it wins

On 446 questions whose answer was never in memory:

| corpus B, stop list v2, 446 unanswerable questions | Abstains | Plausibly wrong | Irrelevant |
| :--- | ---: | ---: | ---: |
| **Neuro** | **61.4%** | **17.0%** | **21.5%** |
| BM25 keyword search | 0% | 88.6% | 11.4% |
| Mem0 (open source, local) | 0% | 68.2% | 31.8% |

Same source: `benchmarks/unified_grader/unified_table.csv`.

When Neuro is wrong it is usually wrong in a way the agent can see: 56% of the
answers it does give (96 of 172) are irrelevant to the question rather than
plausible. Both
baselines answer all 446 of these questions: keyword search is plausible but
wrong on 88.6% of them, Mem0 on 68.2%. Neuro finds fewer answers than either
alternative, and it is 4.0 times less likely than Mem0 to give you a confident
wrong one. That is the trade: a missing fact costs less than a wrong one.

On terse hand-written memories (corpus A, 69.7% refusal at build 72d137f) Neuro's
refusal rate rises to about 70% while recall barely moves - 11.8% there against
12.5% on corpus B at c2b3659 - and we do not publish that as the headline because
terse notes are not what a real memory looks like.

## Where it loses

On 1,540 questions that could be answered from memory, Neuro returns the answer
12.5% of the time.

| corpus B, stop list v2, 1,540 answerable questions | Answer found | Abstains anyway |
| :--- | ---: | ---: |
| **Neuro** | **12.5%** | **34.9%** |
| BM25 keyword search | 23.8% | 0% |
| Mem0 (open source, local) | 37.4% | 0% |

Every cell above is read from `benchmarks/unified_grader/unified_table.csv`. Every cell is at
five returned lines except Mem0's recall cell, which is measured over up to 20, its own default;
the CSV's `containment_basis` column records that, and the same run truncated to five lines is
29.5% (`mem0_truncated_to_5`). The build-by-build
history, and the run files behind the numbers that moved on 29 Dec, are in
`benchmarks/locomo_fact_recall/README.md`.

On corpus B, an earlier offline diagnostic reported 38.8% of 1,515 scoreable answerable questions having a single line holding the full gold answer (note: that diagnostic script is not committed in this repository, so treat it as unverified context rather than a reproduced metric).
answer, and 50.0% can be covered by up to five lines. Those are ceilings over the corpus, not over a
system's own returns.

It is the worst retriever of the three, and it stays quiet on 34.9% of the
questions it could have answered. Mem0 finds the answer 3.0 times as often over its twenty lines
(37.4% against 12.5%), and 2.4 times as often at five (29.5%). If
you need recall, use something else. Recall is the next thing being worked on.

### How this was measured
`benchmarks/locomo_fact_recall/` in this repo. 2,541 observation facts, the same
1,986 questions used for every system, deterministic grading, no LLM judge, CPU
only. Mem0 ran open source and local. Reproduce it and the numbers above are the numbers you get.

## Install

```bash
pip install neuro-agent-memory
neuro-verify
```

Add it to any MCP client. The app that reads this config does not inherit your shell's `PATH` and does
not see an activated virtualenv, so `"command": "neuro-mcp"` fails with `FileNotFoundError` even though
the install worked. Ask the package where it is instead of guessing:

```bash
neuro-mcp --print-config
```

It prints the block to paste into each MCP client it finds on this machine, with the absolute path of
its own binary already filled in. If it finds no client it prints a `claude mcp add` line that does the
same thing. The block is JSON, so there is nothing to edit.

Where the config file lives:

| app | file |
|---|---|
| Claude Desktop (macOS) | `~/Library/Application Support/Claude/claude_desktop_config.json` |
| Claude Desktop (Windows) | `%APPDATA%\Claude\claude_desktop_config.json` |
| Claude Desktop (Linux) | `~/.config/Claude/claude_desktop_config.json` |
| Cursor | `~/.cursor/mcp.json`, or `.cursor/mcp.json` inside a project |
| Claude Code | `claude mcp add neuro -- /full/path/to/neuro-mcp` |
| Gemini CLI | `~/.gemini/settings.json` |

No account, no network calls. Storage is a local SQLite file at `~/.neuro/memory.json`, or wherever
`NEURO_STORE_PATH` points.

### Other ways to install

Or run it without installing globally, using `uv`:

```bash
uvx --from neuro-agent-memory neuro-mcp
```

**1-Line Installer** (auto-configures Claude Desktop & Cursor):

- **Mac / Linux:**
  ```bash
  curl -fsSL https://raw.githubusercontent.com/theogchallenger/neuro/main/install.sh | bash
  ```
- **Windows (PowerShell):**
  ```powershell
  irm https://raw.githubusercontent.com/theogchallenger/neuro/main/install.ps1 | iex
  ```

> If you used `install.sh` / `install.ps1`, use `~/.neuro/venv/bin/neuro-mcp` (Mac/Linux) or `%USERPROFILE%\.neuro\venv\Scripts\neuro-mcp.exe` (Windows) as `"command"`.

---

### The Six Tools
| Tool | What it does |
| :--- | :--- |
| `neuro_remember` | Save facts, one per line. A contradicting single-valued fact supersedes the old one and reports what it replaced, when the change names the same subject and attribute; a changed value it cannot attribute that way returns both lines instead of guessing which is current. |
| `neuro_recall` | Ask a question. Returns the matching facts, or `abstained: true` with an empty answer when it has nothing. |
| `neuro_list` | List what is stored, newest first, without asking a question. `limit` (1-100, default 20) and `offset`. |
| `neuro_forget` | Delete memories permanently by `neuron_ids`, the ids `neuro_recall` or `neuro_list` returned. |
| `neuro_stats` | Stored facts, active count, store path, storage engine. |
| `neuro_reset` | Wipe the store. Requires `confirm: true` and refuses otherwise. |

### Make Your AI Remember Automatically
Run once to add auto-memory rules for **Claude Code (`~/.claude/CLAUDE.md`)**, **Cursor (`~/.cursor/rules/neuro-memory.mdc`)**, and **Gemini/Antigravity (`~/.gemini/GEMINI.md`)**:
```bash
neuro-mcp --setup-rules
```

For **Claude Desktop** or other chat apps, paste this once into **Custom Instructions**:
```text
Automatically call `neuro_remember` whenever I share durable preferences, project details, decisions, or corrections — without waiting for me to ask. Automatically call `neuro_recall` before answering questions about past work or preferences.
```

### Verify Everything Works
`neuro-verify` prints three checks and their timings, and exits non-zero if any of them fails. Run it anytime after installing to confirm your local setup works `install.sh` prints the command at the end rather than running it automatically; `install.ps1` does not run or mention it.

---

## How It Works

```text
Your AI client  --save or ask-->  Neuro, on your CPU, 0 LLM tokens
                                   |
                 unknown question -+-->  returns nothing, locally, 0 API tokens
                 known fact       -+-->  sends only the 1-5 matching lines back to your AI
```

---

---

## Or Just Ask Your AI to Set It Up
Paste this prompt into **any** AI coding assistant:

```text
Install Neuro locally using `pip install neuro-agent-memory`, run `neuro-verify` to confirm it passes, run `neuro-mcp --setup-rules`, then run `neuro-mcp --print-config` and add the `neuro` server block it prints to my MCP configuration. Use the absolute path it prints, not the bare name `neuro-mcp`, because the client does not see my shell PATH.
```

Once connected, talk to your AI normally:
- **Save:** `"Remember in Neuro: Project Orion team lead is Meera, server runs on port 9000."`
- **Update:** `"Update Neuro: Project Orion server now runs on port 9443."`
- **Recall:** `"What port did Project Orion run on before?"` / `"What port does it run on now?"`

---

## Reproducible Benchmarks (100% CPU, 0 API Keys)

Run the offline benchmarks yourself. These scripts are in the repository, not in the installed package,
so clone first - `pip install` gives you `brain_memory/` and nothing else:

```bash
git clone https://github.com/theogchallenger/neuro
cd neuro
python3 benchmarks/token_benchmark.py         # Token & context reduction (10 & 10k lines)
python3 benchmarks/ablation_benchmark.py      # 30-case BM25 vs Neuro ablation (10k distractors)
python3 benchmarks/prompt_cache_benchmark.py  # 10-turn KV-cache prefix reuse simulation
```

### 1. Scale & Context Reduction (`token_benchmark.py`)

| Scale | **Recall (Known)** | **Abstain (Unknown)** | **Context Reduced** | **Memory / Tokens** |
| :--- | :--- | :--- | :--- | :--- |
| **10 Lines** | `5/5` in **`1.87 ms`** | `abstained` in **`1.19 ms`** | **`64.25%`** (`192` vs `537` chars) | `0` LLM tokens |
| **10,000 Lines** | `5/5` in **`3.18 ms`** | `abstained` in **`2.43 ms`** | **`99.97%`** (`192` vs `727,920` chars) | `0` LLM tokens |
| **1,000,000 Rows** *(SQLite WAL + FTS5)* | **`0.84–48.3 ms`** (median `0.89 ms`) | `abstained` in **`~0.9 ms`** | — | **`92.7 MB` peak RSS while ingesting, `64.2 MB` serving**, `0` LLM tokens |

The harness that produces these numbers lives in the repository at `benchmarks/locomo_fact_recall/` and is
**not** in the installed package: checking the numbers means cloning the repo and running it there. The data
files it needs are fetched by `fetch_locomo.py`.

Measured with `million_row_benchmark.py` (in the repository) on one CPU-only machine: 1 vCPU, 2 GB RAM, no GPU. 1,000,000 rows ingested in 205 s at about 4,850 rows/s. Your numbers will differ with your hardware; the script is there so you can run it on yours.

### 2. BM25 vs Neuro Ablation (`ablation_benchmark.py`, 30 Hard Cases + 10k Distractors)

This is a smoke test, not a benchmark. Thirty hand-built cases on toy facts, where the question usually reuses the wording of the stored line, against 10,000 distractor lines. It exists to catch regressions in the scoring path within seconds, and it is not evidence about real use. The LoCoMo evaluation above is the real one, and on it Neuro is last of the systems measured.

| Metric | **Plain SQLite BM25 (top-5)** | **Neuro, measured at HEAD (`30657bf`)** |
| :--- | :--- | :--- |
| **Overall Accuracy (30 cases)** | `13/30` (`43.3%`) | **`24/30` (`80.0%`)** |
| **Contradictions & Temporal (`Before`/`Now`)** | `0/10` | **`10/10` (`100%`)** |
| **2-Hop Multi-Hop** | — | **`2/4` (`50.0%`)** |
| **Unknown Wrong-Recall (Hallucinations)** | `7/8` (`87.5%`) | **`0/8` (`0.0%`)** |
| **False-Abstain Rate (Valid Paraphrases)** | — | **`6/22` (`27.3%`)** |
| **Avg Recall Latency (`0` LLM tokens)** | `0.13 ms` | **`3.06 ms`** |

These eight cases test subject-absence rejection: seven ask about a subject stored under a different attribute, one about a subject absent entirely. None tests near-miss rejection, where a closely related value is stored instead - the staging port asked about the production port. This figure must not be quoted as zero hallucination.

Latency in this table is wall-clock on the machine that produced the run. Accuracy figures reproduce exactly on other hardware; latency does not, so treat it as one machine's observation rather than a portable result.

### 3. Multi-Turn Prompt-Cache Reuse (`prompt_cache_benchmark.py`)
- **System-prompt injection** (mutates prefix on updates): `29.8%` prefix cache hit rate.
- **Neuro MCP tool-response** (appended after static prefix): **`89.7%` prefix cache hit rate** (**3x higher** KV-cache reuse).

---

## Project Structure

```text
neuro/
├── assets/                     # Brand mark, black and white (neuro-mark.png, neuro-mark-white.png)
├── benchmarks/
│   ├── token_benchmark.py      # Reproducible 10 & 10k-line MCP benchmark
│   ├── ablation_benchmark.py   # 30-case BM25 vs Neuro ablation (10k distractors)
│   └── prompt_cache_benchmark.py # 10-turn prefix KV-cache hit-rate simulation
├── docs/                       # Static landing page (GitHub Pages, served on release)
├── brain_memory/
│   ├── mcp_server.py           # File-locked stdio MCP server (neuro-mcp)
│   ├── sqlite_store.py         # Bounded-RAM SQLite WAL + rare-token FTS5 store
│   ├── neocortex.py            # 1.5 MB quantized int8 pure-NumPy semantic bridge
│   ├── hippocampus.py          # Sparse episodic memory & dendritic scoring
│   └── verify.py               # 1-command CPU verification suite (neuro-verify)
├── tests/                      # 143 unit tests (MCP, SQLite WAL, temporal, neuron, 0.5.0 engine)
└── pyproject.toml              # PyPI package config (neuro-agent-memory)
```

---

## Honest Current Limits
- **Unseen OOV / distant paraphrases:** a paraphrase that shares none of the question's words can still be missed. On LoCoMo corpus B the measured cost is the headline number above: the right answer's words appear in the five returned lines 12.5% of the time. The 30-case ablation above is a regression test, not evidence about this, and the `3/22` paraphrase figure in it is a smoke-test number at `v0.3.0`, kept only so a regression shows up.
- **Privacy-safe continual self-learning:** Deferred to a future release (tracked in [Issue #12](https://github.com/theogchallenger/neuro/issues/12)).
