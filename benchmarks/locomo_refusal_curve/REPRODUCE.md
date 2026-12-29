# Reproducing the matched-refusal curves on a clean machine

This directory does not run the benchmark; it consumes it. If the corpora are not built yet, do
`../locomo_fact_recall/REPRODUCE.md` first - it produces `../locomo_fact_recall/data/locomo10.json`,
which is the only download (2,805,274 bytes) and the only external file any script here reads.

Total wall clock for everything below: about four minutes on one CPU core, plus one pip install if
you want the dense baseline.

## 1. Set up

```bash
git clone https://github.com/theogchallenger/neuro && cd neuro
pip install numpy                                    # Neuro's only runtime dependency
pip install "sentence-transformers==6.3.0"           # only for the dense baseline and the gate transfer
cd benchmarks/locomo_fact_recall && python fetch_locomo.py && cd ../locomo_refusal_curve
```

Every script derives its paths from its own location (`HERE = Path(__file__).resolve().parent`), so
they work from any checkout and any working directory. No environment variables, no config files.

## 2. Collect per-question scores, in this order

```bash
python collect.py bm25            #   1 s   -> bm25.json   SQLite FTS5 bm25() score per question
python collect.py neuro           #  50 s   -> neuro.json  Neuro's own hits and score_mv
python collect_dense.py conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50
                                  #  30 s   -> dense.json  all-MiniLM-L6-v2 cosine, top-5
python gate_transfer.py conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50
                                  #  65 s   -> gate.json   MiniLM candidates + Neuro's gate on top
python collect_arms.py rules_off conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50
                                  #  50 s   -> rules_off.json
python collect_arms.py model_off conv-26 conv-30 conv-41 conv-42 conv-43 conv-44 conv-47 conv-48 conv-49 conv-50
                                  #  40 s   -> model_off.json
```

Each collector prints one line per conversation as it goes and writes its JSON incrementally, so an
interrupted run resumes where it stopped.

## 3. Analyse and draw

```bash
python analyze.py     # 4 s -> results.csv, 112 rows, plus a printed table of the native and exact rows
python make_svg.py    # <1 s -> figure1.svg, hand-written SVG, no plotting library
```

Optional PNG, if ImageMagick is installed:

```bash
convert -density 130 figure1.svg figure1.png
```

## 4. What you should see

`results.csv` carries an `arm` column (`curve`, `ablation_full`, `ablation_rules_off`,
`ablation_model_off`, `ablation_retriever_swap`), a `matching` column (`native`, `exact`, `grid`) and
these columns: abstain, plausible, adv, containment, containment_at_1, false_abstain, lines_mean,
chars_mean, tokens. Volume columns are computed over answerable questions only.

The rows that matter, exact matching at 58.5% refusal:

| arm / system | plausible | containment | containment@1 | false abstention |
|---|---|---|---|---|
| curve / neuro | 12.1 | 12.3 | 10.6 | 32.5 |
| curve / gate (MiniLM + Neuro gate) | 7.6 (floor 63.0) | 12.2 | 10.5 | 38.3 |
| curve / dense (MiniLM + threshold) | 17.3 | 23.3 | 15.1 | 19.5 |
| curve / bm25 (BM25 + threshold) | 41.0 | 12.3 | 11.3 | 68.0 |
| ablation / rules_off | 36.5 | 14.0 | 12.0 | 53.8 |

If your numbers differ, the usual cause is a different commit: these were produced on main at
23e33fb, and the speaker-prefix fix before it moves corpus B by more than ten points.

## 5. Versions and hardware

Python 3.10.12, numpy 2.2.6, sentence-transformers 6.3.0, torch 2.14.1+cpu, one AMD EPYC 9655 vCPU,
about 1 GB RAM, no GPU. No API keys, no accounts, no paid services, and no network access after the
one download.
