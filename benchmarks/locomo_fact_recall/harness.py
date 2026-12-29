#!/usr/bin/env python3
"""LoCoMo fact-ingestion recall benchmark: Neuro vs plain BM25 vs Mem0.

This is the harness that produced the numbers quoted in the top-level README
(11.5% answer containment for Neuro, 18.7% BM25, 28.1% Mem0; 47.1% false
abstention; 70.0% abstention on unanswerable questions; 4.0% adversarial-answer leak,
7.0% plausible-but-wrong).

What it measures
----------------
Each conversation is ingested as a set of dated facts (see facts/*.txt), the way an
agent would call a memory tool, then every LoCoMo question for that conversation is
asked and the returned text is graded by deterministic token matching. No LLM judge,
no API keys, CPU only.

Systems
-------
  neuro   brain_memory.mcp_server.PersistentNeuroMCP (this repository), default settings
  bm25    plain SQLite FTS5 over the same fact lines (keyword baseline)
  mem0    Mem0 OSS in storage mode (infer=False), local MiniLM-L6-v2 embeddings

Metrics (one line each, the name in this file is the name in the README)
  answer_containment_at_1              the same test on the top-1 returned line only; this is the
                                       metric to compare systems that return different amounts of text
  answer_containment_at_5              every content token of the gold answer appears
                                       in the 5 returned lines
  false_abstention_on_answerable       answerable question, system returned nothing
  abstention_on_unanswerable           LoCoMo category 5, system returned nothing
  plausible_wrong_answer_on_unanswerable
                                       LoCoMo category 5, returned text contains the
                                       question's adversarial_answer
  tokens_per_query_mean                cl100k tokens of the returned text
  lines_returned_mean / chars_returned_mean
                                       how much text the system hands back; containment@5 rewards it
  latency_ms_p50                       wall clock per query

Usage
-----
  python fetch_locomo.py                       # downloads data/locomo10.json
  python harness.py --system neuro --sample conv-26
  python harness.py --system bm25  --sample conv-26
  python harness.py --system mem0  --sample conv-26     # needs: pip install mem0ai
  python harness.py --system neuro --all                # every sample with a facts file
"""
from __future__ import annotations

import argparse
import json
import re
import sqlite3
import statistics
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = HERE / "data"
FACTS = HERE / "facts"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

try:
    import tiktoken
    _enc = tiktoken.get_encoding("cl100k_base")
except Exception:                                    # optional
    _enc = None


def ntokens(text: str) -> int:
    return len(_enc.encode(text)) if _enc else max(1, len(text) // 4)


WORD = re.compile(r"[a-z0-9]+")
STOP = {
    "the", "a", "an", "of", "in", "on", "at", "to", "and", "is", "was", "were",
    "for", "her", "his", "their", "it", "that", "with", "by", "from", "as", "be", "been",
}


def norm(text: str) -> str:
    return " ".join(WORD.findall(str(text).lower()))


def answer_hit(answer, texts) -> bool:
    """True when every content token of the gold answer is present in the returned text.

    Deterministic by design: an LLM judge would be a paid API call per question and
    would make the numbers unreproducible.
    """
    toks = [t for t in WORD.findall(str(answer).lower()) if t not in STOP]
    if not toks:
        return False
    hay = set(norm(" \n ".join(texts)).split())
    return bool(hay) and all(t in hay for t in toks)


# --------------------------------------------------------------------------- systems
class Neuro:
    name = "neuro"

    def __init__(self, tag: str):
        from brain_memory.mcp_server import PersistentNeuroMCP   # this repo
        self.dir = tempfile.mkdtemp(prefix=f"neuro_{tag}_")
        self.m = PersistentNeuroMCP(store_path=Path(self.dir) / "mem.json")

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        for line in lines:
            self.m.remember(line)
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        result = self.m.recall(question, top_k=k)
        ms = (time.perf_counter() - t0) * 1000
        return [h["text"] for h in result.get("hits", [])], bool(result.get("abstained")), ms


class BM25:
    name = "bm25"

    def __init__(self, tag: str):
        self.path = Path(tempfile.mkdtemp(prefix=f"bm25_{tag}_")) / "fts.db"
        self.con = sqlite3.connect(self.path)
        self.con.execute("CREATE VIRTUAL TABLE m USING fts5(text)")

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        self.con.executemany("INSERT INTO m(text) VALUES (?)", [(l,) for l in lines])
        self.con.commit()
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        toks = WORD.findall(question.lower())
        texts = []
        if toks:
            expr = " OR ".join(f'"{t}"' for t in toks[:12])
            try:
                texts = [r[0] for r in self.con.execute(
                    "SELECT text FROM m WHERE m MATCH ? ORDER BY bm25(m) LIMIT ?", (expr, k))]
            except Exception:
                texts = []
        return texts, len(texts) == 0, (time.perf_counter() - t0) * 1000


class Mem0:
    """Mem0 OSS in storage mode. No LLM: add(..., infer=False) stores the raw line and
    embeds it locally. Mem0's extraction / update / contradiction logic needs an LLM and
    is therefore NOT exercised here; every Mem0 number is retrieval-only."""

    name = "mem0"

    def __init__(self, tag: str):
        try:
            from mem0 import Memory
        except ImportError as exc:
            raise SystemExit("mem0 not installed: pip install mem0ai") from exc
        self.dir = tempfile.mkdtemp(prefix=f"mem0_{tag}_")
        cfg = {
            "vector_store": {"provider": "qdrant",
                             "config": {"collection_name": f"c_{tag}", "path": self.dir,
                                        "embedding_model_dims": 384}},
            "embedder": {"provider": "huggingface",
                         "config": {"model": "sentence-transformers/all-MiniLM-L6-v2",
                                    "embedding_dims": 384}},
            "llm": {"provider": "ollama",
                    "config": {"model": "qwen2.5:1.5b-instruct",
                               "ollama_base_url": "http://localhost:11434"}},
        }
        self.m = Memory.from_config(cfg)
        self.user = f"u_{tag}"

    def ingest(self, lines) -> float:
        t0 = time.perf_counter()
        for line in lines:
            self.m.add(line, user_id=self.user, infer=False)
        return time.perf_counter() - t0

    def query(self, question: str, k: int = 5):
        t0 = time.perf_counter()
        try:
            result = self.m.search(question, filters={"user_id": self.user}, limit=k)
            items = result.get("results", []) if isinstance(result, dict) else result
            texts = [str(i.get("memory", "")) for i in items]
        except Exception:
            texts = []
        return texts, len(texts) == 0, (time.perf_counter() - t0) * 1000


SYSTEMS = {"neuro": Neuro, "bm25": BM25, "mem0": Mem0}


# --------------------------------------------------------------------------- dataset
def load_locomo(sample_id: str):
    path = DATA / "locomo10.json"
    if not path.exists():
        raise SystemExit(f"{path} missing - run: python fetch_locomo.py")
    data = json.load(open(path))
    for sample in data:
        if sample["sample_id"] != sample_id:
            continue
        return [q for q in sample["qa"]]
    raise SystemExit(f"sample {sample_id} not in locomo10.json (available: "
                     f"{[s['sample_id'] for s in data]})")


# --------------------------------------------------------------------------- grading
def question_overlap(question: str, texts) -> float:
    """Fraction of the question's content tokens that appear in the returned text."""
    toks = {t for t in WORD.findall(question.lower()) if t not in STOP}
    if not toks:
        return 0.0
    hay = set(norm(" \n ".join(texts)).split())
    return len(toks & hay) / len(toks)


def unanswerable_bucket(qa, texts, abstained, overlap_threshold: float = 0.5) -> str:
    """Four-way partition for a LoCoMo category-5 (unanswerable) question.

    abstained        nothing returned (the correct behaviour here)
    plausible_wrong  returned text carries the dataset's adversarial_answer, or at
                     least half of the question's content tokens (on-topic, confident)
    irrelevant_wrong returned text is off-topic: no adversarial answer and under half
                     of the question's tokens
    correct          cannot occur by construction: for an unanswerable question the
                     only correct behaviour is abstaining, which is the first bucket
    """
    if abstained or not texts:
        return "abstained"
    if answer_hit(qa.get("adversarial_answer"), texts):
        return "plausible_wrong"
    if question_overlap(qa["question"], texts) >= overlap_threshold:
        return "plausible_wrong"
    return "irrelevant_wrong"


def grade(qa_rows, results):
    """qa_rows: LoCoMo qa entries. results: [(texts, abstained, ms), ...]."""
    rows = []
    for qa, (texts, abstained, ms) in zip(qa_rows, results):
        category = qa["category"]
        adversarial = qa.get("adversarial_answer")
        rows.append({
            "category": category,
            "answerable": category != 5,
            "abstained": abstained,
            "answer_hit": answer_hit(qa["answer"], texts) if qa.get("answer") is not None else None,
            "top1_hit": answer_hit(qa["answer"], texts[:1]) if qa.get("answer") is not None else None,
            "n_lines": len(texts),
            "n_chars": sum(len(t) for t in texts),
            "plausible_wrong": answer_hit(adversarial, texts) if adversarial else None,
            "bucket": unanswerable_bucket(qa, texts, abstained) if category == 5 else None,
            "overlap": round(question_overlap(qa["question"], texts), 3) if category == 5 else None,
            "ms": ms,
            "tokens": ntokens("\n".join(texts)),
        })
    return rows


def summarize(rows, system: str, sample: str):
    pct = lambda x, y: f"{x}/{y} ({100.0 * x / y:.1f}%)" if y else "n/a"
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    ms = sorted(r["ms"] for r in rows)
    return {
        "system": system,
        "sample": sample,
        "questions": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
        "answer_containment_at_5": pct(sum(1 for r in answerable if r["answer_hit"]), len(answerable)),
        "answer_containment_at_1": pct(sum(1 for r in answerable if r["top1_hit"]), len(answerable)),
        "false_abstention_on_answerable": pct(sum(1 for r in answerable if r["abstained"]), len(answerable)),
        "abstention_on_unanswerable": pct(sum(1 for r in unanswerable if r["abstained"]), len(unanswerable)),
        "plausible_wrong_answer_on_unanswerable": pct(
            sum(1 for r in unanswerable if r["plausible_wrong"]), len(unanswerable)),
        "unanswerable_partition": {
            b: pct(sum(1 for r in unanswerable if r["bucket"] == b), len(unanswerable))
            for b in ("abstained", "plausible_wrong", "irrelevant_wrong")
        },
        "tokens_per_query_mean": round(sum(r["tokens"] for r in rows) / len(rows), 1),
        "lines_returned_mean": round(sum(r["n_lines"] for r in rows) / len(rows), 2),
        "chars_returned_mean": round(sum(r["n_chars"] for r in rows) / len(rows), 1),
        "latency_ms_p50": round(statistics.median(ms), 2),
    }


# --------------------------------------------------------------------------- main
def run(system: str, sample: str, quiet: bool = False, facts_dir=None):
    facts_file = (Path(facts_dir) if facts_dir else FACTS) / f"{sample}.txt"
    if not facts_file.exists():
        raise SystemExit(f"{facts_file} missing")
    lines = [l.strip() for l in facts_file.read_text().splitlines() if l.strip()]
    qa = load_locomo(sample)
    engine = SYSTEMS[system](re.sub(r"\W", "", sample)[:12])
    ingest_s = engine.ingest(lines)
    results = [engine.query(q["question"], 5) for q in qa]
    rows = grade(qa, results)
    summary = summarize(rows, system, sample)
    summary["facts"] = len(lines)
    summary["ingest_seconds"] = round(ingest_s, 2)
    if not quiet:
        print(json.dumps(summary, indent=1))
    return summary, rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    ap.add_argument("--sample", help="e.g. conv-26")
    ap.add_argument("--all", action="store_true", help="every sample that has a facts file")
    ap.add_argument("--json-out", help="write {summary, rows} for each sample to this path")
    ap.add_argument("--facts-dir", help="directory of <sample>.txt corpus files (default: facts/)")
    args = ap.parse_args()

    corpus = Path(args.facts_dir) if args.facts_dir else FACTS
    samples = sorted(p.stem for p in corpus.glob("*.txt")) if args.all else [args.sample]
    if not samples or samples == [None]:
        ap.error("give --sample conv-26 or --all")

    out = []
    for sample in samples:
        summary, rows = run(args.system, sample, facts_dir=args.facts_dir)
        out.append({"summary": summary, "rows": rows})

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out, indent=1))

    if len(out) > 1:                       # pooled across samples
        all_rows = [r for entry in out for r in entry["rows"]]
        pooled = summarize(all_rows, args.system, "pooled")
        pooled["samples"] = samples
        print(json.dumps(pooled, indent=1))


if __name__ == "__main__":
    main()
