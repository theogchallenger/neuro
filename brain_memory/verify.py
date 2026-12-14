"""1-Command Reproducible Verification Suite for Neuro (Zero LLMs, Zero Backprop, CPU Only).

Run:
    python3 -m brain_memory.verify
"""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
import numpy as np

from .hippocampus import BiophysicalHippocampalMemory
from .human_neuron import HumanCorticalNeuron
from .mcp_server import PersistentNeuroMCP
from .vectorized_cortex import VectorizedHumanCorticalPopulation


def verify_single_cell_xor() -> None:
    t0 = time.perf_counter()
    n = HumanCorticalNeuron(neuron_id="xor_cell", max_branches=4)
    n.branches = [n.branches[0]]
    n.branches[0].silent_filopodia = False
    n.branches[0].weights = [0.4, 0.4]
    xor_data = [([1.0, 0.0], 1.0), ([0.0, 1.0], 1.0), ([1.0, 1.0], 0.0), ([0.0, 0.0], 0.0)]
    for _ in range(150):
        for x, y in xor_data:
            n.urbanczik_senn_step(x, soma_target=y, lr=0.15, beta=6.0, use_dcaap=True, top_k=1)
    ok = sum(
        1 for x, y in xor_data
        if (1.0 if n.dendritic_potential(x, use_dcaap=True, top_k=1) >= 0.35 else 0.0) == y
    )
    ms = (time.perf_counter() - t0) * 1000.0
    print(f"[1/3] Single-Cell dCaAP XOR (0 hidden layers): {ok}/4 ({ms:.2f} ms)")
    assert ok == 4, f"Expected 4/4 XOR, got {ok}/4"


def verify_vectorized_1024_cpu() -> None:
    pop = VectorizedHumanCorticalPopulation(num_neurons=1024, input_dim=64, seed=42)
    rng = np.random.default_rng(7)
    samples = rng.uniform(0.0, 1.0, size=(50, 64))
    t0 = time.perf_counter()
    spikes = 0
    for s in samples:
        res = pop.step_population(s, plastic=True)
        spikes += int(np.sum(res["spikes"]))
    ms_per_step = ((time.perf_counter() - t0) * 1000.0) / 50.0
    print(f"[2/3] 1,024 Living Neurons on CPU: {ms_per_step:.3f} ms/step ({spikes} spikes, mean ATP={np.mean(pop.atp):.3f})")
    assert ms_per_step < 50.0


def verify_episodic_10k_and_abstention() -> None:
    mem = BiophysicalHippocampalMemory(syn_depression=0.20)
    t0 = time.perf_counter()
    for i in range(10000):
        txt = "Critical override code is 994411 for vault alpha." if i == 5000 else f"Record {i}: routine heartbeat normal at node {i % 16}."
        mem.absorb_turn(txt, session_id="verify", turn_idx=i)
    ingest_s = time.perf_counter() - t0

    t1 = time.perf_counter()
    hit = mem.recall("What is the critical override code for vault alpha?", top_k=1, use_ca3_hop=False)[0]
    recall_ms = (time.perf_counter() - t1) * 1000.0

    # Also verify PersistentNeuroMCP standalone
    tmp_store = Path(tempfile.gettempdir()) / "neuro_verify_mcp.json"
    if tmp_store.exists():
        tmp_store.unlink()
    mcp = PersistentNeuroMCP(store_path=tmp_store, abstain_mv=2.5)
    mcp.remember("My Wi-Fi password is BlueSky99.")
    w = mcp.recall("What is my Wi-Fi password?", top_k=1)
    if tmp_store.exists():
        tmp_store.unlink()

    print(f"[3/3] 10,000-Line CPU Ingest & Recall: {ingest_s:.2f}s ingest | {recall_ms:.1f} ms recall -> '{hit['text']}' ({hit['score_mv']} mV)")
    assert "994411" in str(hit["text"])
    assert not w["abstained"] and "BlueSky99" in str(w["hits"][0]["text"])


def main() -> None:
    print("=== NEURO Verification Suite (0 LLMs, 0 Backprop, CPU Only) ===")
    verify_single_cell_xor()
    verify_vectorized_1024_cpu()
    verify_episodic_10k_and_abstention()
    print("=== ALL VERIFICATION CHECKS PASSED ===")


if __name__ == "__main__":
    main()
