# Reproducing this benchmark on a clean machine

Everything below was measured from a fresh clone, with no paid keys and no network access except
the one download. Total wall clock: about three minutes for Neuro and BM25 on both corpora, one more
minute if you also run Mem0.

## 1. Get the code and one data file

```bash
git clone https://github.com/theogchallenger/neuro
cd neuro
pip install numpy            # Neuro's only runtime dependency
cd benchmarks/locomo_fact_recall
python fetch_locomo.py       # the only download: 2,805,274 bytes, 10 conversations, 1,986 questions
```

`fetch_locomo.py` pulls `https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json`.
Nothing else is fetched by any command in this directory.

## 2. Run it

Corpus A, hand-written terse facts (`facts/`):

```bash
python harness.py --system neuro --all        # 20 s on one CPU core
python harness.py --system bm25  --all        # 1 s
```

Corpus B, LoCoMo's own observation memories (`obs/`):

```bash
python harness.py --system neuro --all --facts-dir obs   # 50 s
python harness.py --system bm25  --all --facts-dir obs   # 1 s
```

Mem0, only if you want the third row:

```bash
pip install "mem0ai==2.2.1"   # pulls torch CPU + sentence-transformers, ~1 GB
python harness.py --system mem0 --all --facts-dir obs    # 68 s
```

The harness creates one Mem0 store per conversation, because Mem0's local qdrant refuses a second
client on the same path (`storage folder ... already accessed by another instance`). If you import
`harness.py` and loop over samples in one process, give each sample its own tag string for the same
reason.

## 3. What you should see

Corpus B, `--system neuro --all`, pooled, on main at 23e33fb:

```
answer_containment_at_5                 189/1,540 (12.3%)
false_abstention_on_answerable          500/1,540 (32.5%)
abstention_on_unanswerable              261/446   (58.5%)
plausible_wrong_answer_on_unanswerable   22/446    (4.9%)
unanswerable_partition: abstained 261 (58.5%), plausible 54 (12.1%), under-half 131 (29.4%)
```

Corpus A is unchanged from 0.3.0: 177/1,540 (11.5%), 726/1,540 (47.1%), 312/446 (70.0%), 18/446 (4.0%).

Provenance note: two independent runs at the same commit give 54/446 and 53/446 plausible-wrong on
that row (12.1% and 11.9%). The cause is one borderline question whose token overlap sits on the 0.5
boundary; no ratio in any table changes. 12.1% is the quoted figure and this note is its provenance.

If your numbers differ, check three things in order: you are on `main` at or after 23e33fb (the
speaker-prefix supersession fix moves corpus B by more than ten points); you did not prefix dates
onto the corpus (the trap is documented in `README.md`); and `numpy` is a 2.x build, since the
neocortex table is int8 quantised and 1.x rounding differs in the last decimal of the score.

## 4. Versions used

| component | version |
|---|---|
| Python | 3.10.12 |
| numpy | 2.2.6 |
| tiktoken | 0.14.0 (optional; without it tokens are estimated as chars/4) |
| mem0ai | 2.2.1 (only for `--system mem0`) |
| torch | 2.14.1+cpu |
| sentence-transformers | 6.3.0 (Mem0's embedder; also the dense baseline in `curve/`) |
| Neuro | main at 23e33fb |

## 5. Hardware

AMD EPYC 9655, **1 vCPU**, about 1 GB RAM, no GPU. Every number here and in `curve/` was produced on
that single core, so the latency figures are an upper bound for any normal machine; nothing else
depends on the hardware.

## 6. Cost

Zero. No API keys, no accounts, no paid services. Mem0 runs in storage mode because its extraction
mode needs an OpenAI key; that limitation is stated in the results, not worked around.
