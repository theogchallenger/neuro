# Neuro — Real User Feedback & Problem Tracker

> Rule: **Solve one problem at a time**, verify it live, then move to the next.

---

## Problem 1: Single-Neuron Answer Instead of Multi-Neuron Synthesis
- **Status:** `[x] Solved`
- **User Feedback:** When an answer spans 5, 6, or 10,000 neurons, Neuro only returns the **single closest neuron** (`top["text"]`) instead of combining answers from all relevant neurons.
- **Root Cause in Code:**
  - `neuro_sensory_demo.py` (`ask_question`): called `self.mem.recall(clean, top_k=8)`, sliced `[:3]`, and set `"answer": str(top["text"])` (only 1 neuron).
  - `brain_memory/neuro_plugin.py` (`wake`): defaulted to `top_k=2` and returned raw hits without a unified multi-neuron answer.
- **Fix Applied & Verified:**
  - Widened candidate pool to `min(total, 64)` in `ask_question()` and `12` default in `wake()`, added co-firing ensemble gating (`co_fire_mv = max(1.2, best_mv * 0.45)` with content overlap), deduplicated superseded/duplicate texts, and synthesized a unified multi-neuron `"answer"` + `matched_ids` / `matched_neurons` list (also highlighted all matching neurons in the UI).
  - Verified live: 6 separate `Project Apollo` facts stored in 6 neurons -> `matched_count = 6` in both `NeuroMemoryPlugin.wake()` and `LiveNeuroPlatform.ask_question()`, while unknown queries still cleanly abstain.

---

## Problem 2: Neuron Visibility Cap (Can't Browse All Spawned Neurons)
- **Status:** `[x] Solved`
- **User Feedback:** When spawning 500+ neurons, the UI only shows the latest batch (capped at 50 in `_snapshot_locked()`), so earlier neurons (e.g. `0–450`) cannot be inspected.
- **Root Cause in Code:**
  - `neuro_sensory_demo.py` (`_snapshot_locked`, line 402): hardcoded `start = max(0, total - 50)` with no pagination or search endpoint.
- **Fix Applied & Verified:**
  - Added `GET /api/neurons?offset=...&limit=100&q=...` in `neuro_sensory_demo.py` (`LiveNeuroPlatform.get_neurons`) supporting full pagination + text search + `#id` jump, and updated `_snapshot_locked()` to show `100` by default.
  - Added `Search all neurons (text or #id)...` input + `Prev 100` / `Next 100` buttons + range indicator (`1–100 of 500`) in the UI.
  - Verified live with 500 spawned neurons: all 5 pages (`400..499` down to `0..99`), `#42` ID lookup, and text search all pass.

---

## Problem 3: Core Value Prop — "Why Neuro Over a Database or Text File?"
- **Status:** `[x] Solved`
- **User Feedback:** Storing lines locally and fetching the closest line feels like a plain box (`dabba`) that SQLite or a `.txt` file already does safer and simpler. Without real reasoning / LLM bridge or clear capability beyond simple storage, users don't see why they need Neuro.
- **Root Cause in Code:**
  - Main Ask flow acted like single-row lookup (`0` reasoning/synthesis), while the `LLM + Neuro` token-saving bridge was tucked into a separate compare button instead of being a first-class, clear workflow.
- **Fix Applied & Verified:**
  - Added **Zero-Token Memory Router** (`LiveNeuroPlatform.ask_with_llm` + `POST /api/ask_llm` + **"Ask Neuro + Gemini (Smart Brain)"** button + optional API key field in the main Ask section) and refactored `compare_with_llm` to share `_recall_active_locked()` + `_call_gemini()`.
  - Memory storage, contradiction updates, multi-neuron recall, and abstention all run on CPU (`0` API tokens).
  - Unknown queries skip the paid LLM completely (`0` API tokens, `0` hallucinations); complex reasoning queries wake only relevant neurons and send only those to Gemini.
  - Verified live across `500` neurons:
    - Unknown query: `llm_skipped = True`, **`0` Gemini tokens** (`100.0%` saved).
    - Known reasoning query (`"Summarize Project Helios stack, lead architect, and launch date."`): woke **`8 / 500`** neurons, **`99.0%` context skipped**, used only **`210` input / `301` total** real Gemini tokens to produce a full structured summary.
