<!-- mcp-name: io.github.theogchallenger/neuro -->

## What this is

Neuro is a memory layer for AI agents that runs on your own machine. Your agent hands it text to remember; later it asks a question and gets back the lines that match, or nothing at all.

The "or nothing" is the part the project cares about. Memory systems usually answer every query, and to the agent reading the result a confidently wrong fact looks identical to a true one. Neuro decides whether to answer before it answers: if the retrieved lines do not clear a score floor and share enough of the question's words, it returns an empty list, and the calling agent knows it has nothing rather than something plausible.

On LoCoMo, 1,986 questions over 2,541 memory facts, that decision costs recall. Neuro carries the right answer's words in its five returned lines 12.3% of the time, and refuses 58.5% of the questions that have no answer in memory. Plain keyword search on the same corpus reaches 22.8% recall and refuses nothing, so on recall Neuro is last of the three systems measured. The abstention step is hand-written rules, not the neuron simulation the package also contains; the repository's benchmark is published so all of that can be checked and argued with rather than taken on trust.

One Python package, one SQLite file, CPU only, no API key, no account, nothing sent anywhere by default.


<p align="center">
  <img src="assets/neuro-mark.png" width="88" alt="Neuro">
</p>

<h1 align="center">Neuro</h1>

<p align="center"><strong>Memory for AI agents that refuses to guess.</strong></p>

<p align="center">
  <a href="https://pypi.org/project/neuro-agent-memory/"><img alt="PyPI" src="https://img.shields.io/pypi/v/neuro-agent-memory"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-Apache--2.0-blue"></a>
  <img alt="LLM tokens" src="https://img.shields.io/badge/LLM%20tokens-0-brightgreen">
  <img alt="CPU only" src="https://img.shields.io/badge/CPU-only-lightgrey">
</p>

Neuro is a local memory layer for AI agents, exposed as an MCP server. It stores
facts, updates contradictions, and recalls on your CPU with zero LLM tokens, no
embeddings and no API key.

Most memory systems answer every query. For a memory layer that is the wrong
default: the agent has no way to tell a recalled fact from a confident guess.
Neuro abstains when its memory cannot answer.

## Where it loses

On 1,540 questions that could be answered from memory, Neuro returns the answer
12.3% of the time.

| 1,540 answerable questions | Answer found@5 | Abstains anyway |
| :--- | ---: | ---: |
| **Neuro** | **12.3%** | **32.5%** |
| BM25 keyword search | 22.8% | 0% |
| Mem0 (open source, local) | 36.0% | 0% |

It is the worst retriever of the three, and it stays quiet on a third of the
questions it could have answered. Mem0 finds the answer three times as often. If
you need recall, use something else. Recall is the next thing being worked on.

## Where it wins

On 446 questions whose answer was never in memory:

| 446 unanswerable questions | Abstains | Plausibly wrong | Irrelevant |
| :--- | ---: | ---: | ---: |
| **Neuro** | **58.5%** | **12.1%** | **29.4%** |
| BM25 keyword search | 0% | 90.4% | 9.6% |
| Mem0 (open source, local) | 0% | 59.6% | 40.4% |

56% of the single-hop questions here ask for something that appears in none of
the dataset's own fact lines, so these rates are measured over questions a
perfect memory could not answer either.

When Neuro is wrong it is usually wrong in a way the agent can see. Both
baselines answer all 446 of these questions: keyword search is plausible but
wrong on 90.4% of them, Mem0 on 59.6%. Neuro finds fewer answers than either
alternative, and it is five times less likely than Mem0 to give you a confident
wrong one. That is the trade: a missing fact costs less than a wrong one.

On terse hand-written memories Neuro's refusal rate rises to 70% but recall does
not change, and we do not publish that as the headline because terse notes are
not what a real memory looks like.

### How this was measured
`benchmarks/locomo_fact_recall/` in this repo. 2,541 observation facts, the same
1,986 questions used for every system, deterministic grading, no LLM judge, CPU
only. Mem0 ran open source and local. Reproduce it and the numbers above are the numbers you get.

## Install

```bash
pip install neuro-agent-memory
neuro-verify
```

Add it to any MCP client:

```json
{
  "mcpServers": {
    "neuro": {
      "command": "neuro-mcp"
    }
  }
}
```

No account, no network calls. Storage is a local SQLite file.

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

### The Four Tools
| Tool | What it does |
| :--- | :--- |
| `neuro_remember` | Save facts, one per line. A contradicting single-valued fact supersedes the old one and reports what it replaced. |
| `neuro_recall` | Ask a question. Returns the matching facts, or `abstained: true` with an empty answer when it has nothing. |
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
```bash
neuro-verify
```

---

---

## How It Works

```mermaid
flowchart LR
    Agent["Claude / Cursor / Antigravity / Any MCP App"] -->|Save or Ask| MCP["Neuro MCP Server (Your CPU · 0 LLM Tokens)"]
    MCP -->|Unknown question| Skip["Stops locally ('I don't know' · 0 API tokens)"]
    MCP -->|Known fact| LLM["Sends only 1–5 matching lines to your AI"]
```

---

---

## Or Just Ask Your AI to Set It Up
Paste this prompt into **any** AI coding assistant:

```text
Install Neuro locally using `pip install neuro-agent-memory`, run `neuro-verify` to confirm it passes, run `neuro-mcp --setup-rules`, and add the `neuro-mcp` MCP server to my MCP configuration.
```

Once connected, talk to your AI normally:
- **Save:** `"Remember in Neuro: Project Orion team lead is Meera, server runs on port 9000."`
- **Update:** `"Update Neuro: Project Orion server now runs on port 9443."`
- **Recall:** `"What port did Project Orion run on before?"` / `"What port does it run on now?"`

---

## Reproducible Benchmarks (100% CPU, 0 API Keys)

Run the offline benchmarks yourself:
```bash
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

Measured with `million_row_benchmark.py` (in the repository) on one CPU-only machine: 1 vCPU, 2 GB RAM, no GPU. 1,000,000 rows ingested in 205 s at about 4,850 rows/s. Your numbers will differ with your hardware; the script is there so you can run it on yours.

### 2. BM25 vs Neuro Ablation (`ablation_benchmark.py`, 30 Hard Cases + 10k Distractors)

This is a smoke test, not a benchmark. Thirty hand-built cases on toy facts, where the question usually reuses the wording of the stored line, against 10,000 distractor lines. It exists to catch regressions in the scoring path within seconds, and it is not evidence about real use. The LoCoMo evaluation above is the real one, and on it Neuro is last of the systems measured.


| Metric | **Plain SQLite BM25 (top-5)** | **Neuro (`v0.3.0`)** |
| :--- | :--- | :--- |
| **Overall Accuracy (30 cases)** | `13/30` (`43.3%`) | **`27/30` (`90.0%`)** |
| **Contradictions & Temporal (`Before`/`Now`)** | `0/10` | **`10/10` (`100%`)** |
| **2-Hop Multi-Hop** | — | **`4/4` (`100%`)** |
| **Unknown Wrong-Recall (Hallucinations)** | `7/8` (`87.5%`) | **`0/8` (`0.0%`)** |
| **False-Abstain Rate (Valid Paraphrases)** | — | **`3/22` (`13.6%`)** |
| **Avg Recall Latency (`0` LLM tokens)** | `0.13 ms` | **`3.00 ms`** |

These eight cases test subject-absence rejection: seven ask about a subject stored under a different attribute, one about a subject absent entirely. None tests near-miss rejection, where a closely related value is stored instead - the staging port asked about the production port. This figure must not be quoted as zero hallucination.

Latency here was measured on the machine that produced the original run, and it does not travel: a second run on different hardware gave `0.19 ms` for BM25 and `4.89 ms` for Neuro against the `0.13` and `3.00` above, with every accuracy figure reproducing exactly. Treat these as wall-clock observations from one machine, not as a portable result.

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
├── tests/                      # 120 unit tests (MCP, SQLite WAL, temporal, neuron)
└── pyproject.toml              # PyPI package config (neuro-agent-memory)
```

---

## Honest Current Limits
- **Unseen OOV / distant paraphrases:** In our 30-case brutal ablation, `3/22` (`13.6%`) valid paraphrases abstained when key terms were absent from the `1.5 MB` 22k-word Neocortex table (e.g. `snapshot`, `shipping` vs `launch`).
- **Privacy-safe continual self-learning:** Deferred to a future release (tracked in [Issue #12](https://github.com/theogchallenger/neuro/issues/12)).
