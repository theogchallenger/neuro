# Matched-refusal curves and the gate-transfer experiment

## What this is, in plain English

This directory asks one question: when Neuro says "I don't know", is it right to say it, and would a
cheaper system do just as well? To find out, we gave two ordinary retrieval systems - a keyword
search and a small off-the-shelf sentence encoder - a way to say "I don't know" too, tuned everything
to refuse the same number of unanswerable questions, and compared how often each was confidently
wrong. Neuro's refusal turned out much better than keyword search and somewhat better than the small
encoder, but the small encoder finds nearly twice as many right answers and refuses fewer questions
it could have answered, so the trade runs in both directions. When we removed Neuro's hand-written
rules and let its own model score decide, refusal quality fell by a factor of three, and when we
replaced the model with a bag of words it barely moved, which tells us where that behaviour actually
comes from. A last experiment replaced "how similar is this line to the question" with "how much of
the question do these lines fail to explain"; the idea showed something, but it did not beat the
simple encoder, so it is not shipping yet.

Everything below is the detail behind those sentences. All of it runs on corpus B (LoCoMo's own
observation memories, 2,541 lines), all 10 conversations, 1,986 questions (1,540 answerable, 446
unanswerable), top_k=5, and the same deterministic grading as `../locomo_fact_recall/`.

**Build, at the point of use.** Every number in this file is measured at **72d137f**, the build before
the 0.3.6 matching fixes, unless the line says otherwise; the run file behind the corpus-B cells is
`../locomo_fact_recall/runs/2026-12-29-72d137f.json`. At the current build (**c2b3659**) Neuro's native
refusal is **61.4%**, so the 58.5% matched target this file is built on is **unreachable at the shipped
build**. The re-collected Neuro row at c2b3659 is under the headline table. Nothing here describes the
shipped system unless it says c2b3659.

## Definitions

- **abstain** - the system returned nothing for the question.
- **plausible-wrong** - on an unanswerable question, the returned text contains LoCoMo's
  `adversarial_answer`, or at least half of the question's content tokens.
- **adversarial leak** - the stricter version: the `adversarial_answer` string is present. Understates.
- **containment** - on an answerable question, every content token of the gold answer appears in the
  returned lines. Token containment, not correctness.
- **false abstention** - an answerable question where the system returned nothing.
- **tokens** - cl100k tokens of returned text per query.

## results.csv is the single source of truth

Every matched and ablation cell in the figure and in the tables below comes from `results.csv`, and no
document quotes such a number that is not in that file. Three figures are **not** in it: `results.csv`
carries `arm,system,matching,target,abstain,plausible,adv,containment,false_abstain,tokens`, so
`containment_at_1`, `lines_mean` and `chars_mean` are not columns there. Those come from the run file
`../locomo_fact_recall/runs/2026-12-29-72d137f.json` (`corpus_B`), which is where the volume figures in
the next section are read from. Either the CSV gains the three columns or the numbers keep citing the
run file; until one of those happens, `results.csv` is the source of truth for the cells it holds and
not for those three. Two matchings, both in the file, column `matching`:

- `native` — the system with no added threshold. For Neuro and the gate this is the floor: the
  system's own internal refusal, which cannot be tuned away.
- `exact` — a threshold chosen so the achieved abstention on the 446 unanswerable questions equals
  the `target` to the question. The threshold is the midpoint between the two order statistics that
  straddle the target count, so the achieved rate is exact rather than approximately matched. **Use
  these rows for any headline number.**
- `grid` — a coarse sweep at 5-point steps, used only to draw the curves. Never quote a grid row as
  a matched-refusal result: at a 5-point step the nearest grid point to 58.5% is 59.9%, and that
  single point of extra refusal moves plausible-wrong by about 1.5 points. This is exactly the
  discrepancy that produced two different numbers for the same cell on 29 Dec; the file now carries
  both and labels them.

A target below a system's floor is written as empty cells, not as a made-up number. Neuro's floor is
58.5%, the gate's is 63.0%.

## Headline (exact matching at 58.5%, Neuro's native refusal at build 72d137f)

| system | abstain | plausible-wrong | adversarial leak | containment | false abstention | correct/(correct+wrong) |
|---|---|---|---|---|---|---|
| Neuro, own retriever | 58.5% | 12.1% | 4.9% | 12.3% | 32.5% | 50.3% |
| MiniLM candidates + Neuro gate | 63.0% (floor) | 7.6% | 4.0% | 12.2% | 38.3% | 61.6% |
| MiniLM + its own threshold | 58.5% | 17.3% | 9.0% | 23.3% | 19.5% | 57.5% |
| BM25 + its own threshold | 58.5% | 41.0% | 23.8% | 12.3% | 68.0% | 23.0% |

**At the current build (c2b3659).** Neuro's native refusal is 61.4%, so the table above cannot be
reproduced at the shipped build: it is a 72d137f table. Neuro's row re-collected at c2b3659 in this
pipeline (the same `collect.py neuro` and `analyze.py`, TRUTH's re-collect, BOARD T-020) is abstain
61.4%, containment 12.2%, plausible-wrong 10.1%, adversarial leak 5.6%, false abstention 34.9%. The
other three rows have not been re-collected at c2b3659, so do not read them as like-for-like against
that row. Containment here is 12.2% rather than the 12.5% the harness reports for the same build and
corpus: the two pipelines differ (109.1 against 101.4 characters per query), which is why every table
names its pipeline.

## Volume, and why top-1 is the primary column

`containment@5` rewards returning more text: five lines give five chances to carry the gold answer's
tokens. The systems here return very different amounts - Neuro 1.4 lines / 112 characters, thresholded
BM25 5 lines / 441 characters, Mem0 20 lines / 1,682 characters - and those three volume figures are
read from the run file `../locomo_fact_recall/runs/2026-12-29-72d137f.json`, not from `results.csv`,
which has no `lines_mean` or `chars_mean` column (see above). **Top-1 is the primary number** for any
cross-system comparison, and the harness side carries the volume columns
(`../unified_grader/unified_table.csv`). Where the two disagree about whether a change helped, the disagreement is
the finding.

## The bar

**17.3%.** That is MiniLM cosine similarity at the 58.5% refusal target of build 72d137f: a free, 90 MB, off-the-shelf encoder,
no training, no rules. Any neural mechanism in Neuro that cannot beat 17.3% plausible-wrong at
matched refusal has not earned a place in the product, whatever its architecture. This number does
not drift: if a future run produces a different figure for the same cell, the run is wrong, not the bar.

## What the retriever result actually says

Two sentences, both needed, because they are different product decisions:

1. **The retriever does not change what we find.** Swapping FTS5 for MiniLM under the same gate moves
   containment by 0.1 points (12.3% -> 12.2%). Ranking improvements do not reach end-to-end recall.
2. **The retriever does change how often we are confidently wrong when we find nothing.** The same
   swap moves plausible-wrong from 12.1% to 7.6%, 4.5 points of refusal quality. A better encoder is
   the cheapest improvement available today, and it is worth engineering time even though it buys no
   recall.

## Two model-off numbers, both correct

- **74.9%** (this directory, `ablation_model_off`): only the store's receptor encoder is replaced, by
  a CRC32 bag-of-words encoder; the neocortex bridge and every rule stay. Refusal 58.5% -> 74.9%,
  containment 12.3% -> 10.5%. This isolates the encoder.
- **86.5%** (research lead's audit): both neural parts removed, rules kept.

They answer different questions and must not be reconciled into one number. Name the ablation
whenever either is quoted.

## Transfer protocol (run it on your own retriever in an afternoon)

1. Build the corpus: `python ../locomo_fact_recall/facts_from_observations.py <conv>` for each of the
   ten conversations. 2,541 lines total. Do not add dates (see the trap in the parent README).
2. For every question, get **your** retriever's top-5 lines. Record the lines and your top-1 score.
3. Load exactly those five lines into a fresh Neuro store (`PersistentNeuroMCP(store_path=...)`,
   then `remember()` each line), and call `recall(question, top_k=5)` on that same store.
4. Your system abstains iff Neuro abstains; otherwise it returns the lines Neuro kept. Record
   Neuro's top hit `score_mv` as the system score.
5. Score with `harness.grade()` from the parent directory: abstention on unanswerable, plausible-but-
   wrong (adversarial answer hit, or at least half the question's content tokens), containment on
   answerable, false abstention.
6. Match refusal rates with `analyze.py`'s `exact_threshold()`, and compare against your own
   retriever's threshold curve from step 2.

`gate_transfer.py` is that protocol, implemented against MiniLM. It takes about six seconds per
conversation on one core.

## Files

| file | what it does |
|---|---|
| `collect.py` | Neuro and BM25: per-question top-5 lines and top-1 score, corpus B |
| `collect_dense.py` | MiniLM (all-MiniLM-L6-v2, CPU, local): same |
| `gate_transfer.py` | MiniLM candidates + Neuro's gate (the transfer experiment) |
| `analyze.py` | writes `results.csv`; exact and grid matchings |
| `collect_arms.py` | ablation arms: rules off (model score decides) and model off (bag-of-words encoder, rules kept) |
| `make_svg.py` | writes `figure1.svg` from `results.csv` only, no plotting library |
| `dense_neuro.py` | dense retriever arm: per-question top-5 lines and top-1 score, writes `dense_neuro.json`. The run output is not in this tree; regenerate it with the script |
| `abs_floor.py <cfg> <mode>` | absolute floor for one configuration, writes `floor_<cfg>.json`. The run output is not in this tree; regenerate it with the script |
| `figure1.svg`, `figure1.png` | Figure 1, from `results.csv` |
| `figure1_v2.svg` | Figure 1 rebuilt on grader-v2 scores (scikit-learn `ENGLISH_STOP_WORDS`); its own caption marks it as the figure to quote |
| `neuro.json` | Neuro's per-question scores and returned lines, from `collect.py neuro`. The copy here is the
23e33fb collection; the 1631c6b re-collect is not committed because of size (574 KB), so regenerate it
with `collect.py neuro` |
| `rules_off.json` | The rules-off ablation arm, from `collect_arms.py rules_off`. Same: the 1631c6b
re-collect is not committed because of size (1.1 MB), so regenerate it with `collect_arms.py` |

## Caveats

- Thresholds are set from each system's own score distribution on the unanswerable set, so every
  system, Neuro included, is tuned on the set it is measured on. The comparison is fair; the
  absolute numbers are optimistic for all four.
- The gate run gives Neuro only five candidate lines per question, so its chain and hop rules have
  almost nothing to walk. That understates the gate if anything.
- Containment is token containment, not correctness, and an LLM judge was ruled out on cost. Every
  number here is a lower bound for every system.

## Ablation arms (diagnostic, build 72d137f)

All on corpus B, same 1,986 questions, same grading. `arm` column in `results.csv`.

| arm | native refusal | containment | plausible-wrong | false abstention | floor |
|---|---|---|---|---|---|
| full system | 58.5% | 12.3% | 12.1% | 32.5% | 58.5% |
| rules off, model score decides | 0.0% | 24.0% | 70.9% | 0.0% | 0% |
| model off (bag-of-words receptor), rules kept | 74.9% | 10.5% | 8.7% | 46.4% | 74.9% |
| retriever swapped to MiniLM under the same gate | 63.0% | 12.2% | 7.6% | 38.3% | 63.0% |

At a matched 58.5% refusal the rules-off arm is plausible-wrong 36.5%, containment 14.0%, false
abstention 53.8%. At the same 58.5%: thresholded BM25 41.0%, MiniLM 17.3%, full system 12.1%.

1. The hand-written gate is where refusal quality comes from: bypass it and let the model's score
   decide, and plausible-wrong is 3.0x worse (36.5% vs 12.1%) at the same refusal rate.
2. The model's score is not uninformative but it is weak: its curve falls from 70.9% plausible-wrong
   at no refusal to 36.5% at 58.5%, a real slope, but at every matched refusal rate it is worse than
   a free MiniLM cosine (26.7% at 30%, 19.7% at 50%, 17.3% at 58.5%). Whatever refusal information
   the receptor carries, dense similarity carries more.
3. Replacing the receptor with a bag-of-words encoder costs 1.8 containment points (12.3% -> 10.5%)
   and pushes refusal to 74.9%; at matched refusal the two are within a point on plausible-wrong. The
   encoder earns its 1.8 points of recall; it is not where refusal lives.
4. Swapping the retriever under the gate moves containment by 0.1 points (12.3% -> 12.2%), so ranking
   gains do not reach end-to-end behaviour. Retriever engineering is not where the headroom is.

## Diagnostic probe: a reconstruction-error signal beside the gate (read-only)

Not part of the product and not in `results.csv`: `recon_probe.py`, `recon_analyze.py`,
`recon_summary.txt`. **The signal here is my proxy v0, not the research lead's implementation.** It
is: for each question, take the top-5 corpus lines by MiniLM cosine, stack their unit vectors as A,
solve the least-squares reconstruction of the question from span(A), and report
`recon_err = ||q - A^T c|| / ||q||`. Similarity saturates and is symmetric; a residual is neither.
It uses an off-the-shelf encoder, so it tests the *idea*, not the neuron substrate.

Separation of answerable (1,540) from unanswerable (446), AUC:

| signal | AUC |
|---|---|
| Neuro gate's own score_mv | 0.697 |
| MiniLM cosine | **0.781** |
| reconstruction error | 0.749 |

As a standalone refuser at 58.5% refusal the residual gives 19.5% plausible-wrong, 21.9%
containment, 24.5% false abstention. Plain MiniLM cosine gives 17.3% / 23.3% / 19.5%. So **the
residual does not clear the 17.3% bar**: it is a worse refuser than the similarity it would replace,
even though it separates the two sets better by AUC.

Where it disagrees with the gate at the gate's native decision, and what it would be worth as an
override used only when confident:

| override rule | correct answers recovered | new plausible-wrong answers |
|---|---|---|
| recon_err below the 10th percentile | 6 (+0.4 containment pts) | 0 (+0.0) |
| below the 20th | 18 (+1.2) | 4 (+0.9) |
| below the 30th | 28 (+1.8) | 6 (+1.3) |
| below the 40th | 41 (+2.7) | 11 (+2.5) |

Reading: as a replacement for the gate the residual is not good enough; as a conservative override it
recovers about 4.5 correct answers per new wrong answer at the 20th percentile. A real but modest
increment: worth one more week of investigation, not a rewrite.
