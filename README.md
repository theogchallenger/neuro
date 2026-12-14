<p align="center">
  <img src="./neuro_mascot.svg" width="96" alt="Neuro Mascot" />
</p>

<h1 align="center">NEURO</h1>

<p align="center">
  <strong>Introducing Neuro — a new kind of digital neuron that can learn by itself.</strong><br/>
  Zero LLMs · Zero Backpropagation · Zero Cloud GPUs · CPU Only
</p>

---

## Quickstart (3 Lines of Python)

```python
from brain_memory.neuro_plugin import NeuroMemoryPlugin

neuro = NeuroMemoryPlugin()
neuro.observe("I live in Jaipur. My Wi-Fi password is BlueSky99.")
print(neuro.wake("What is my Wi-Fi password?"))
```

## Verify Everything Locally in 1 Command

```bash
pip install -e .
python3 -m brain_memory.verify
```

This runs live on your CPU (`0` API keys, `0` LLMs) and verifies:
1. **Single-Cell Nonlinear Logic (`dCaAP` XOR):** `4/4 (100%)` in a single neuron (`0` hidden layers).
2. **`1,024` Living Biophysical Neurons on CPU:** `~2.5–3.5 ms/step` (`HodgkinHuxleyHumanSoma` + `ConductanceDendrite` + `ATP`).
3. **`10,000`-Line Episodic Ingest & Needle Recall:** Sub-second recall + clean abstention (`0` LLMs).

## Run the Interactive Local Platform

```bash
python3 neuro_sensory_demo.py
# Open http://127.0.0.1:8765
```

## Verified Benchmarks

| Benchmark | Result | Notes |
| :--- | :--- | :--- |
| **Allen Brain Atlas (`n=199` *Homo sapiens* L2/3)** | **`4 / 4` INSIDE** | `V_rest`, `Fast Trough`, `Up/Down Ratio`, `Adaptation Index` |
| **Single-Cell `XOR` / `(A&B)\|(C&D)`** | **`4/4` · `16/16`** | `0` hidden layers, `0` backprop |
| **Zero-Label `UCI Optdigits`** | **`83.2% (416/500)`** | `0` training labels (`VectorizedHumanCorticalPopulation`) |
| **`LongMemEval` (`500/500`, `246,738` turns)** | **`76.4% R@1` / `94.6% R@10`** | `0` LLMs, `0` Vector DBs (`92.3% R@1` on `knowledge-update`) |
| **`100,000`-Line Live HTTP Ingest** | **`~8s` on CPU** | Needle recall + `DG` unknown abstention |

## Honest Current Limitations
* **Not an essay-writing chatbot:** Non-LLM text synthesis (`BrocaCorticalGenerator`) is early-stage (`Mean Token-F1 = 0.093`). `Neuro` excels at self-learning patterns and exact memory recall, not writing long essays.
* **Zero-word-overlap paraphrases:** Queries sharing zero words with stored facts (`"Honda Civic"` vs `"car"`) require deeper semantic hierarchy (next milestone).
* **Current Scale:** `1,024` dense vectorized neurons on CPU; sparse `100K+` CPU scaling is next.
