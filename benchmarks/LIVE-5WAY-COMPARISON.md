# Live Head-to-Head Comparison (`LoCoMo-10 conv_0`)

Measured live on **2027-01-03** against the exact same **184 observations** and **199 QAs** (`152` answerable + `47` adversarial traps, `top_k=5`) using strict deterministic token containment (**zero LLM judge**).

| System | `cont@1` | `cont@5` | `abstain` (traps) | `adv_leak` | `avg_chars`/q | `p50` Latency | Cost |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NeuroBrain` (`unified`, no gate)** | **`13.2%`** | **`15.1%`** | `0.0%` | `21.3%` | `650` | **`2.1 ms`** | **`$0` (MIT)** |
| Zep Cloud v2 *(settled, `0` errs)* | `11.8%` | `13.2%` | `0.0%` | `14.9%` | `436` | `1,246.2 ms` | Paid API |
| Mem0 Cloud *(settled, `0` errs)* | `10.5%` | **`15.1%`** | `0.0%` | `21.3%` | `444` | `648.3 ms` | Paid API |
| SuperMemory.ai v5 *(`hybrid`)* | `7.9%` | **`15.1%`** | `14.9%` | `19.1%` | `3,377` | `1,156.2 ms` | Paid API |
| **`NeuroBrain` (`neural`, zero rules)** | `9.9%` | `13.2%` | `0.0%` | **`6.4%`** | `632` | **`1.1 ms`** | **`$0` (MIT)** |
| **`NeuroBrain` (`unified`, `th=0.65` gate)** | `8.6%` | `9.9%` | **`93.6%`** | **`2.1%`** | **`330`** | **`2.1 ms`** | **`$0` (MIT)** |

### Key Verified Findings
- **Top-1 Retrieval (`cont@1`):** Ungated `NeuroBrain` (`13.2%`) outperformed Zep Cloud v2 (`11.8%`), Mem0 Cloud (`10.5%`), and SuperMemory.ai v5 (`7.9%`), and tied for #1 on `cont@5` (`15.1%`).
- **Speed:** `2.1 ms` local CPU vs `648.3 ms` (Mem0, **309× slower**), `1,156.2 ms` (SuperMemory, **551× slower**), and `1,246.2 ms` (Zep, **593× slower**).
- **Trap Safety:** With the safety gate (`th=0.65`), `NeuroBrain` abstained on **`93.6%`** of unanswerable traps (`2.1%` leak vs `21.3%` Mem0, `19.1%` SuperMemory, `14.9%` Zep) while returning **`10.2×` fewer chars** than SuperMemory v5 (`330` vs `3,377`).
- **Date Preservation Caught Live:** On `"When did Caroline go to the LGBTQ support group?"` (gold: `7 May 2023`), Mem0 Cloud rewrote the date to `"May 8, 2023"` and Zep Cloud v2 dropped it to `"recently"`.

### Honest Disclosures
- **Letta Cloud:** `121/184` archival inserts succeeded; the archival search REST endpoint returned HTTP errors on `199/199` queries, so it is excluded fairly rather than reported as `0.0%`.
- **SuperMemory.ai v5:** `searchMode="memories"` returned `0` extracted memories in this window; `hybrid` mode is shown above (`37/199` transient rate-limit errors).
- **Scope:** Retrieval & abstention benchmark only (no LLM answer generator or judge on top of any system). Cloud vendors' published `~92–94%` scores use paid LLM extraction + answering + judging loops.
