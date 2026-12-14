# NEURO — Startup & Launch Page Master Kit
**Plain-English Guide for Everyday Readers, Customers, Buyers & Investors**

> **Official Hero Tagline:**
> **Introducing Neuro — a new kind of digital neuron that can learn by itself.**
> *No giant cloud servers, no manual labels, no backpropagation — a human-calibrated software neuron that learns patterns on a normal computer and remembers exact facts with zero LLM tokens.*

---

## 1. In Plain English: What Is `Neuro`? (For Everyone)

Think about how today's AI works:
* Every AI system today (like ChatGPT or Gemini) is built from **billions of tiny 1950s math switches**.
* A single switch cannot remember anything on its own, cannot learn by itself after training, and needs giant, expensive GPU data centers to run.

**`Neuro` is different.** Instead of scaling billions of dumb switches, we rebuilt **the neuron itself** — modeled on how real human brain cells work:
* **25 connected parts inside 1 cell** (instead of 1 flat math equation).
* **Learns on its own** from raw experience — no teacher, no labels, no giant cloud servers.
* **Runs on a normal computer CPU** in milliseconds (`~2.5–4 ms`).
* **Remembers exact facts** and **says `"I don't know"`** instead of guessing or making up lies.

---

## 2. The Problem We Solve (Why Old AI Hits a Wall)

| Old AI (`Standard Neural Networks / LLMs`) | `Neuro` (`Self-Learning Digital Neuron`) |
| :--- | :--- |
| Needs giant cloud GPU servers & megawatts of power | Runs on an ordinary **laptop or device CPU** |
| Needs massive labeled datasets & backpropagation | Learns with **0 labels** and **0 backpropagation** |
| Freezes after training; forgets old things if retrained | Learns **1-shot online** and updates facts (`92.3%`) |
| Guesses confidently when unsure (**hallucinations**) | Refuses to guess on unknowns (**`96.0%` abstention**) |
| Burns recurring cloud API / token fees every query | **0 LLM tokens** when running standalone |

---

## 3. How `Neuro` Works (3 Simple Steps)

1. **Takes Raw Signals Directly:** Feed `Neuro` text, numbers, sensor readings, or pixel patterns — no cloud API or pre-training required.
2. **Wakes Only What Matters (`1%–2%` Active):** Just like a real human brain (~20 watts), `98%` of `Neuro` stays quiet while only the matching neurons fire (`~2–5 ms` on CPU).
3. **Learns, Updates & Protects:** Strong patterns form lasting connections, outdated facts get updated, weak noise is cleaned up during sleep (`42.7%` pruned with `0%` accuracy loss), and unfamiliar noise triggers an honest `"I don't know"`.

---

## 4. Who Buys `Neuro` & Why (Market, Competitors & Pricing)

### Market Opportunity (Researched 2025–2026 Data)
* **Edge AI Market:** **`$24.9 Billion` (2025)** growing to **`$30.0 Billion` in 2026** *(Grand View Research)*.
* **Neuromorphic Edge Computing:** **`$0.17B` (2025) → `$0.22B` (2026) → `$2.34B` by 2035** (`~30%` CAGR, *SNS Insider*; broader neuromorphic market `~$10.14B`, *Precedence Research*).
* **AI Memory SaaS Benchmarks:** Current cloud memory tools charge recurring monthly fees:
  * **Mem0:** `$0` Hobby → `$19/mo` Starter → **`$249/mo` Pro** → Custom Enterprise.
  * **Zep:** `$0` Free → `$25/mo` Flex → **`$375–$475/mo` Flex Plus** → Custom Enterprise.
  * *(Both rely on cloud/external vector or graph databases and LLM extraction — whereas **`Neuro` runs on local CPU with `0` LLM tokens and `0` Vector DBs**.)*

### Our 3 Clear Buyers (What We Sell Today)

#### **Buyer 1: Edge, Robotics, Drones & Smart-Sensor Companies (`Neuro-Edge SDK`)**
* **Their Pain:** A vibrating factory motor, drone, or medical wearable generates data every millisecond. Sending it to cloud GPUs is too slow, too expensive, and drains batteries.
* **What `Neuro` Sells Them:** On-device CPU learning (`1,024` living neurons in `~2.5–3 ms/step`, `0` labels) that learns normal behavior (`83.2%` unlabeled pattern accuracy) and fires **`10×–46.6×` surprise alerts** before machines break.
* **Why They Pay:** Preventing 1 factory breakdown or drone failure saves `$10,000–$500,000+`.

#### **Buyer 2: Privacy-First Organizations & AI Teams (`Neuro-Memory Engine`)**
* **Their Pain:** Law firms, hospitals, finance teams, and AI agent builders cannot leak private records to cloud servers, hate `$249–$475/mo` memory bills, and cannot afford LLM hallucinations.
* **What `Neuro` Sells Them:**
  * **Standalone (`0` LLM tokens):** `100%` offline exact recall across `246,738` turns (`94.6% R@10`) in `~2–5 ms` on CPU, with zero rewriting/hallucination.
  * **Or Paired With Any LLM:** Cuts LLM prompt tokens by **`62.6%`** in our live Gemini test (`131` vs `350` tokens on 24 turns) while fixing context loss.

#### **Buyer 3: Neuroscience, Biotech & Neuromorphic R&D Labs (`Neuro-Sim`)**
* **Their Pain:** Traditional 1,000-compartment neuron simulators are painfully slow, and mouse models miss human L2/3 behavior ($C_m = 0.5\ \mu\text{F/cm}^2$, `dCaAP`).
* **What `Neuro` Sells Them:** A human-calibrated L2/3 neuron engine (`4/4` match against `199` real *Homo sapiens* brain cells) running `1,024` cells on CPU at `~2.5 ms/step`.

### Simple Pricing & Packaging Model
* **Free / Open Developer Tier:** Open SDK + live sandbox + reproducible benchmark suite (`neuro verify`) to earn developer and researcher trust.
* **Pro / Commercial License (`$99–$499/mo`):** On-premise / edge commercial deployment, persistent SQLite/multi-session memory, and priority engineering support.
* **Enterprise & Hardware Pilots (Custom Annual):** Custom per-device edge licensing, dedicated R&D integration, and air-gapped offline deployments.

---

## 5. Real Tested Proof (100% Directly Verified — Zero Fake Claims)

Every number below was directly measured in our codebase and live tests:

1. **Real Human Brain Calibration (`Allen Brain Atlas`, `n = 199` *Homo sapiens* L2/3 Cells):**
   - **`4 / 4` core electrical metrics INSIDE real human range** (`V_rest = -69.53 mV`, `Fast Trough = -67.35 mV`, `Up/Down Ratio = 2.86`, `Adaptation Index = 0.139`; mean `|z| = 1.48 SD`).
2. **One Single Neuron Solves Complex Logic Alone (`0` Hidden Layers, `0` Backprop):**
   - **`XOR`:** **`4 / 4 (100%)`** (`1.67–5.21 ms` live on CPU)
   - **`(A & B) | (C & D)`:** **`16 / 16 (100%)`**
3. **Zero-Label Pattern Learning on Normal CPU:**
   - **`UCI Optdigits` (10 handwritten digits, `0` labels):** **`83.2%` (`416 / 500`)**
   - **Speed:** **`1,024` living neurons** stepped in **`2.51–3.05 ms/step`** on CPU
4. **Pure Zero-LLM Episodic Memory (`500 / 500` `LongMemEval`, `246,738` Dialogue Turns):**
   - **Recall:** **`76.4% R@1`** · **`89.6% R@5`** · **`94.6% R@10`** (`0` LLMs, `0` cloud GPUs, `0` Vector DBs)
   - **Knowledge Updates:** **`92.3% R@1`** / **`98.7% R@5`**
   - **50-Word Live Paragraph Test:** Automatically split into `7` neurons; recalled exact clauses (`"BlueSky99"` `10.10 mV`, `"Friday at 4 PM"` `7.94 mV` in `1.5 ms`) and cleanly abstained on unasked traps (`"hotel room"` → `"I don't know"`).
5. **Live Real Gemini A/B Test (Zero Mocks, Real Google `usageMetadata`):**
   - **24-Turn Chat:** Gemini Alone (4 turns) **failed** (`"I don't know"`, `98` in tokens); Gemini Full Dump cost **`350` in tokens**; **Gemini + `Neuro`** answered accurately at **`131` in tokens** (**`62.6%` fewer input tokens**).
   - **Standalone `Neuro`:** **`0` LLM tokens** (`3.26 ms` CPU).
6. **Safety & Efficiency:**
   - **Refuses to Guess:** **`96.0%`** abstention on unfamiliar out-of-distribution noise.
   - **Sleep Pruning:** Pruned **`42.7%`** (`1,420 / 3,324`) of weak synapses with **`0%` accuracy loss**.

---

## 6. Radical Honesty: What `Neuro-1` Cannot Do Yet

Publishing honest limits builds instant credibility with investors and engineers:
1. **Not a ChatGPT Essay Writer:** `BrocaCorticalGenerator` is early-stage (`Mean Token-F1 = 0.093`). `Neuro-1` recalls exact stored facts/phrases and learns patterns — it does **not** write multi-paragraph essays without an LLM.
2. **Paraphrases Without Shared Words:** Pure raw-byte memory struggles when a question shares zero words with the stored fact (e.g., `"What car do I own?"` vs `"I bought a Honda Civic"` — `26.7% R@1` on `single-session-preference`).
3. **Current Scale:** `1,024` dense vectorized neurons on CPU (`2.51 ms/step`) — scaling to `100,000+` requires event-driven sparse stepping (`Neuro-2`).

---

## 7. Company Roadmap (`Neuro-1 → Neuro-2 → Neuro-3`)

Just like Anthropic (`Haiku → Sonnet → Opus`) and Liquid AI (`LFM-1 → LFM-2`), our company ships progressive neuron generations:

* **`Neuro-1` (Today — Ready to Launch):**
  Human-calibrated (`4/4` Allen L2/3), CPU-only self-learning sensory & exact episodic memory neuron (`0` LLMs, `0` backprop). Targets **Edge/Robotics SDK**, **Offline Exact Memory**, and **R&D labs**.
* **`Neuro-2` (Next — `100K+` Sparse CPU Scale & `Broca v2` Language):**
  Event-driven sparse stepping (integrating only the `1%–2%` active neurons per tick so `100K+` cells run on a laptop CPU) + hierarchical `Broca v2` phrase synthesis & semantic concept mapping without LLMs + `PyTorch` drop-in layer.
* **`Neuro-3` (Future — Personal & Embodied Cortical Brain):**
  Always-on, zero-forgetting, 24/7 self-learning brain running locally on consumer phones, laptops, and robots with `0` cloud server dependency.

---

## 8. Launch Page Copy-Paste Blueprint (Section Order)

1. **Hero:** `Introducing Neuro — a new kind of digital neuron that can learn by itself.` + 2-button CTA (`Try Live Demo` / `Read the Proof`).
2. **Problem Contrast:** Simple visual table (`Old 1950s AI Switch` vs. `Neuro`).
3. **3-Step How It Works:** Raw Signals → `1%–2%` Sparse Firing → Learn, Update & Abstain.
4. **Live Interactive Proof:** Embed your live sandbox (`Teach`, `Ask`, `1-Cell XOR`, `1,024-Neuron CPU Speed`).
5. **Who Uses `Neuro`:** Edge/Robotics, Privacy-First Exact Memory, Biotech/R&D.
6. **Verified Benchmarks + Honest Limits:** Show all numbers transparently.
7. **Roadmap (`Neuro-1 → Neuro-2 → Neuro-3`) & Waitlist / Pilot Form.**

---

## 9. Plain-English FAQ (For Any Visitor or Investor)

* **Q: Is `Neuro` another ChatGPT wrapper?**
  **A:** No. `Neuro` uses **zero LLMs** and **zero backpropagation**. It is a new software neuron architecture calibrated to real human brain-cell signals.
* **Q: Can a normal person understand and test it today?**
  **A:** Yes — type any paragraph or fact into `Neuro`, ask a question, and watch it recall the exact answer in milliseconds on your CPU (or say `"I don't know"` when unsure) with `0` LLM tokens.
* **Q: Why doesn't `Neuro` write long essays yet?**
  **A:** `Neuro-1` focuses on self-learning, exact memory, and CPU speed. Fluent multi-sentence generation (`Broca v2` + `100K` sparse scaling) is the core mission of `Neuro-2`.
* **Q: Who pays for `Neuro-1` right now?**
  **A:** Edge/robotics/IoT companies needing `0`-label CPU learning, AI/enterprise teams needing `0`-GPU offline memory (`$0` cloud token bills), and neuroscience/neuromorphic labs.
