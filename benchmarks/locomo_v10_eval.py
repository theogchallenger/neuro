"""Reproducible LoCoMo-10 evaluation for the 0.5.0 Split CA3/CA1 engine (brain_memory/v10/).

Usage:
    python3 benchmarks/locomo_v10_eval.py --data /path/to/locomo10.json --out benchmarks/locomo_v10_summary.json
"""
import argparse
import json
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from brain_memory.v10.neuro_engine import NeuroEngine, tokenize_clean


def answer_contained(text: str, answer: str) -> bool:
    t_toks = tokenize_clean(text)
    a_toks = tokenize_clean(str(answer))
    if not a_toks:
        return False
    t_str = " " + " ".join(t_toks) + " "
    a_str = " " + " ".join(a_toks) + " "
    if a_str in t_str:
        return True
    if len(a_toks) <= 4 and all(tok in set(t_toks) for tok in a_toks):
        return True
    return False


def roc_auc(pos, neg):
    if not pos or not neg:
        return 0.5
    comb = [(s, 1) for s in pos] + [(s, 0) for s in neg]
    comb.sort(key=lambda x: x[0])
    rs = 0.0
    i = 0
    n = len(comb)
    while i < n:
        j = i
        while j < n and comb[j][0] == comb[i][0]:
            j += 1
        avg = 0.5 * (i + 1 + j)
        for k in range(i, j):
            if comb[k][1] == 1:
                rs += avg
        i = j
    return (rs - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))


def evaluate(data_path: str, thresh: float = 0.65):
    with open(data_path, encoding="utf-8") as f:
        locomo = json.load(f)

    t0 = time.time()
    cached = []
    lat_ms = []

    for c_idx, conv in enumerate(locomo):
        eng = NeuroEngine()
        raw_conv = conv.get("conversation", {})
        turn_by_did = {}
        for k, v in raw_conv.items():
            if k.startswith("session_") and not k.endswith("date_time") and isinstance(v, list):
                for t in v:
                    if isinstance(t, dict) and t.get("dia_id"):
                        turn_by_did[t["dia_id"].strip()] = t.get("text", "").strip()

        for sk, sv in sorted(conv.get("observation", {}).items()):
            if not isinstance(sv, dict):
                continue
            base = sk.replace("_observation", "")
            dt = raw_conv.get(f"{base}_date_time", "")
            for sp, rows in sv.items():
                for row in rows:
                    if not (isinstance(row, list) and len(row) >= 2):
                        continue
                    dids = [str(x).strip() for x in row[1]] if isinstance(row[1], list) else [str(row[1]).strip()]
                    raw_ctx = " ".join(turn_by_did[d] for d in dids if d in turn_by_did)
                    eng.ingest_packet(row[0], speaker=sp, date_time=dt, raw_context=raw_ctx,
                                      dia_ids=dids, conv_id=f"c{c_idx}")

        for qa in conv["qa"]:
            tq = time.perf_counter()
            _, top_p, conf = eng.recall(qa["question"], conv_id=f"c{c_idx}", top_k=5, thresh=0.0)
            lat_ms.append((time.perf_counter() - tq) * 1000.0)
            # Enforce the top_k=5 contract so no engine can inflate gold@5 (#72)
            assert len(top_p) <= 5, f"Engine returned {len(top_p)} packets for top_k=5"
            cached.append((qa, conf, top_p))

    lat_ms.sort()
    p50 = lat_ms[len(lat_ms) // 2]
    p95 = lat_ms[int(0.95 * len(lat_ms))]

    pos_c = [c for qa, c, _ in cached if qa["category"] != 5]
    neg_c = [c for qa, c, _ in cached if qa["category"] == 5]
    na, nu = len(pos_c), len(neg_c)
    auc = roc_auc(pos_c, neg_c)

    g1 = g5 = gtot = 0
    c5 = c1 = fa = ab = pw = lk = 0
    for qa, conf, top_p in cached:
        acc = bool(top_p) and conf >= thresh
        if qa["category"] == 5:
            if not acc:
                ab += 1
            else:
                pw += 1
                adv = str(qa.get("adversarial_answer", ""))
                if adv and any(answer_contained(p["text"], adv) for p in top_p):
                    lk += 1
        else:
            ev = {e.strip() for e in qa.get("evidence", [])}
            if ev:
                gtot += 1
                if top_p and (set(top_p[0]["dia_ids"]) & ev):
                    g1 += 1
                if any(set(p["dia_ids"]) & ev for p in top_p):
                    g5 += 1
            ans = str(qa.get("answer", ""))
            if not acc:
                fa += 1
            else:
                if any(answer_contained(p["text"], ans) for p in top_p):
                    c5 += 1
                if top_p and answer_contained(top_p[0]["text"], ans):
                    c1 += 1

    return {
        "engine": "brain_memory.v10.NeuroEngine",
        "version": "0.5.0",
        "dataset": "locomo10 (observation + linked raw turn, 10 conversations)",
        "threshold": thresh,
        "answerable": na,
        "unanswerable": nu,
        "auc": round(auc, 4),
        "gold_at_1": round(g1 / max(gtot, 1), 4),
        "gold_at_5": round(g5 / max(gtot, 1), 4),
        "containment_at_5": round(c5 / max(na, 1), 4),
        "containment_at_1": round(c1 / max(na, 1), 4),
        "false_abstention": round(fa / max(na, 1), 4),
        "abstain": round(ab / max(nu, 1), 4),
        "answered_unanswerable": round(pw / max(nu, 1), 4),
        "adversarial_leak": round(lk / max(nu, 1), 4),
        "note": "answered_unanswerable is (1 - abstain) on category 5; it is not a content-classified plausible_wrong partition.",
        "p50_ms": round(p50, 3),
        "p95_ms": round(p95, 3),
        "elapsed_s": round(time.time() - t0, 2),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to locomo10.json")
    parser.add_argument("--threshold", type=float, default=0.65)
    parser.add_argument("--out", default="", help="Optional path to write JSON summary")
    args = parser.parse_args()
    summary = evaluate(args.data, thresh=args.threshold)
    text = json.dumps(summary, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
