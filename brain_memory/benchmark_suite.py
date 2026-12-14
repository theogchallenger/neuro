"""Reproducible real-world benchmark suite for the pure biological cortical neuron stack.

Runs with zero backpropagation, zero replay buffers, zero pre-trained transformers,
and zero memory-bank shortcuts.
"""

from __future__ import annotations

import csv
import io
import json
import math
import os
import urllib.request
from collections import defaultdict
from typing import Dict, List

from . import (
    HumanCorticalLayer,
    HumanCorticalNeuron,
    NumericReceptorBank,
    SelfTaughtCorticalSystem,
    SelfTaughtL4Cortex,
    SpikingEpropCortex,
    VisionPatchReceptorBank,
)


def run_single_cell_dcaap_xor() -> None:
    n = HumanCorticalNeuron(neuron_id="xor_cell", max_branches=4)
    n.branches = [n.branches[0]]
    n.branches[0].silent_filopodia = False
    n.branches[0].weights = [0.4, 0.4]
    xor_data = [([1.0, 0.0], 1.0), ([0.0, 1.0], 1.0), ([1.0, 1.0], 0.0), ([0.0, 0.0], 0.0)]
    for _ in range(150):
        for x, y in xor_data:
            n.urbanczik_senn_step(x, soma_target=y, lr=0.15, beta=6.0, use_dcaap=True, top_k=1)
    ok = sum(
        1
        for x, y in xor_data
        if (1.0 if n.dendritic_potential(x, use_dcaap=True, top_k=1) >= 0.35 else 0.0) == y
    )
    print(f"[1] Single-Cell dCaAP XOR (0 hidden layers): {ok}/4 ({100 * ok / 4:.0f}%)")


def run_uci_wine_cil() -> None:
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine/wine.data"
    raw = urllib.request.urlopen(url, timeout=15).read().decode("utf-8").strip().splitlines()
    by_c: Dict[int, List[List[float]]] = defaultdict(list)
    for line in raw:
        parts = [float(x) for x in line.split(",")]
        by_c[int(parts[0]) - 1].append(parts[1:])

    rec = NumericReceptorBank(num_features=13, bins_per_feature=16, sigma=0.25)
    rec.fit_range([x for c in range(3) for x in by_c[c][:25]])
    l4 = SelfTaughtL4Cortex(input_dim=rec.dim, n_columns=64, skip_weight=0.7)
    l23 = HumanCorticalLayer(num_neurons=3, input_dim=l4.output_dim, k_active=1, use_flyhash=False)
    for c in range(3):
        vecs = [rec.encode(x) for x in by_c[c][:25]]
        l4.observe_batch(vecs, epochs=1)
        l4.consolidate()
        for v in vecs:
            l23.train_step(l4.encode(v), target_idx=c)
        l23.sleep()

    ok = sum(1 for c in range(3) for x in by_c[c][25:] if l23.predict(l4.encode(rec.encode(x))) == c)
    tot = sum(len(by_c[c][25:]) for c in range(3))
    print(f"[2] UCI Wine 3-Class CIL (NumericReceptor -> L4 -> Urbanczik-Senn): {ok}/{tot} ({100 * ok / tot:.1f}%)")


def run_uci_optdigits_cil() -> None:
    tr_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tra"
    te_url = "https://archive.ics.uci.edu/ml/machine-learning-databases/optdigits/optdigits.tes"

    def load(url: str, cap: int) -> Dict[int, List[List[float]]]:
        raw = urllib.request.urlopen(url, timeout=15).read().decode("utf-8").strip().splitlines()
        out: Dict[int, List[List[float]]] = defaultdict(list)
        for line in raw:
            parts = [float(x) for x in line.split(",")]
            c = int(parts[-1])
            if len(out[c]) < cap:
                out[c].append([p / 16.0 for p in parts[:-1]])
        return out

    tr, te = load(tr_url, 40), load(te_url, 50)
    v_rec = VisionPatchReceptorBank(height=8, width=8)
    l4 = SelfTaughtL4Cortex(input_dim=v_rec.dim, n_columns=128, skip_weight=0.7)
    l23_a = SelfTaughtL4Cortex(input_dim=l4.output_dim, n_columns=64, skip_weight=0.7)
    l23_b = HumanCorticalLayer(num_neurons=10, input_dim=l23_a.output_dim, k_active=1, use_flyhash=False, pv_alpha=0.5)

    for task_cls in ([0, 1, 2, 3, 4], [5, 6, 7, 8, 9]):
        all_v = [v_rec.encode(img) for c in task_cls for img in tr[c]]
        l4.observe_batch(all_v, epochs=1)
        l4.consolidate()
        l23_a.observe_batch([l4.encode(v) for v in all_v], epochs=1)
        l23_a.consolidate()
        for c in task_cls:
            for img in tr[c]:
                l23_b.train_step(l23_a.encode(l4.encode(v_rec.encode(img))), target_idx=c)
        l23_b.sleep()

    ok = sum(1 for c in range(10) for img in te[c] if l23_b.predict(l23_a.encode(l4.encode(v_rec.encode(img)))) == c)
    print(f"[3] UCI Optdigits 10-Digit CIL (3-Layer Vision Hierarchy): {ok}/500 ({100 * ok / 500:.1f}%)")


def run_spiking_eprop_lme(lme_path: str) -> None:
    if not os.path.exists(lme_path):
        print(f"[4] LongMemEval SpikingEpropCortex: skipped ({lme_path} not found)")
        return
    with open(lme_path) as f:
        data = json.load(f)
    by_t: Dict[str, List[str]] = defaultdict(list)
    for item in data:
        by_t[item["question_type"]].append(item["question"])
    types6 = sorted(by_t.keys())[:6]

    spiking = SpikingEpropCortex(input_dim=1024, n_columns=512, k_wta=32, skip_weight=0.6)
    for t in types6:
        for q in by_t[t][:15]:
            spiking.observe_sequence(q)
    l23 = HumanCorticalLayer(num_neurons=6, input_dim=spiking.output_dim, k_active=1, use_flyhash=False, pv_alpha=0.5)
    for c, t in enumerate(types6):
        for q in by_t[t][:15]:
            l23.train_step(spiking.encode(q), target_idx=c)
        l23.sleep()
    ok = sum(1 for c, t in enumerate(types6) for q in by_t[t][15:40] if l23.predict(spiking.encode(q)) == c)
    print(f"[4] LongMemEval 6-Task CIL (SpikingEpropCortex + L1 Skip): {ok}/140 ({100 * ok / 140:.1f}%)")


def run_ag_news_cil() -> None:
    url = "https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv"
    raw = urllib.request.urlopen(url, timeout=15).read().decode("utf-8")
    rows = list(csv.reader(io.StringIO(raw)))
    ag_c: Dict[int, List[str]] = defaultdict(list)
    for label_str, title, desc in rows:
        ag_c[int(label_str) - 1].append(f"{title}. {desc}")

    sys = SelfTaughtCorticalSystem(num_classes=0, receptor_dim=16384, n_l4_columns=256, skip_weight=0.85)
    sys.l23.syn_habituation = 1.5
    for c in range(4):
        qs = ag_c[c][:25]
        sys.observe_unlabeled(qs, epochs=2)
        for txt in qs:
            sys.learn_label(txt, str(c))
        sys.sleep()
    ok = sum(1 for c in range(4) for txt in ag_c[c][25:125] if sys.predict_label(txt) == str(c))
    print(f"[5] AG News 4-Task CIL (16K-D SelfTaughtCorticalSystem): {ok}/400 ({100 * ok / 400:.1f}%)")


if __name__ == "__main__":
    default_lme = "/Users/atul/.gemini/antigravity/brain/4f0dde17-67f3-430b-afe0-9abc8386a260/scratch/longmemeval_s_cleaned.json"
    run_single_cell_dcaap_xor()
    run_uci_wine_cil()
    run_uci_optdigits_cil()
    run_spiking_eprop_lme(default_lme)
    run_ag_news_cil()
