"""Interactive CLI to teach and test ONE real Self-Learning DigitalNeuron live."""

from .embedder import GeminiEmbedder
from .neuron import DigitalNeuron


def _print_state(n: DigitalNeuron) -> None:
    dims = len(n.weights)
    print(
        f"[Neuron: {n.neuron_id}] dims={dims} | energy={n.energy:.2f}/{n.threshold:.2f} | "
        f"strength={n.strength:.2f} | fires={n.fire_count} | learned={n.learn_count}"
    )


def main() -> None:
    print("=== Real Self-Learning DigitalNeuron (256-dim Gemini Embeddings + Oja's Rule) ===")
    embedder = GeminiEmbedder()

    nid = input("Neuron ID [devfest_jaipur]: ").strip() or "devfest_jaipur"
    content = input(
        "1-line memory [User is researching upcoming DevFest in Jaipur.]: "
    ).strip() or "User is researching upcoming DevFest in Jaipur."

    neuron = DigitalNeuron(
        neuron_id=nid,
        content=content,
        synapses={"jaipur_events": 0.9},
    )

    seed = input(
        "Teach initial example (or 'blank' to start empty) [researching devfest in jaipur]: "
    ).strip()
    if seed.lower() != "blank":
        seed_text = seed or "researching devfest in jaipur"
        neuron.learn(embedder.embed(seed_text), reward=1.0)
        print(f"Learned initial pattern from: '{seed_text}'")

    _print_state(neuron)
    print("\nType ANY sentence (even with zero matching words!) to test if it fires.")
    print("After each test, type '+' to reinforce, '-' to push away, or Enter to skip.\n")

    while True:
        msg = input("Signal> ").strip()
        if not msg or msg.lower() in {"quit", "exit"}:
            break
        if msg.startswith("/decay"):
            parts = msg.split()
            hrs = float(parts[1]) if len(parts) > 1 else 168.0
            print(f"  [Decay] {hrs}h passed -> strength={neuron.apply_decay(hrs):.2f}")
            _print_state(neuron)
            continue

        vec = embedder.embed(msg)
        res = neuron.stimulate(vec)
        if res.fired:
            print(f"  >>> FIRED! (similarity={res.similarity:.3f})")
            print(f"      Memory Emitted : {res.memory_output}")
            print(f"      Signals Sent   : {res.emitted_signals}")
        else:
            print(f"  ... ASLEEP (similarity={res.similarity:.3f})")
        print(f"      Energy: {res.energy_before:.2f} -> {res.energy_after:.2f}")
        _print_state(neuron)

        fb = input("  Feedback (+ to reinforce / - to push away / Enter to skip)> ").strip()
        if fb == "+":
            neuron.learn(vec, reward=1.0)
            print("  [Learned +1] Weights pulled closer to that meaning.")
            _print_state(neuron)
        elif fb == "-":
            neuron.learn(vec, reward=-0.6)
            print("  [Learned -1] Weights pushed away from that meaning.")
            _print_state(neuron)
        print()


if __name__ == "__main__":
    main()
