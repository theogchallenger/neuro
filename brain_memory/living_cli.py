"""Interactive CLI to test LivingNeuron v2 (Active Dendrites + FlyHash + BCM + TTT/BTSP + STC)."""

from .embedder import GeminiEmbedder
from .living_neuron import DopamineSurpriseGate, FlyHash, LivingNeuron


def main() -> None:
    print("=== LivingNeuron v2 Live Tester ===")
    embedder = GeminiEmbedder()
    fly = FlyHash(input_dim=256, expand_dim=512, top_k_bits=16)
    dopamine = DopamineSurpriseGate()

    pune = LivingNeuron(neuron_id="user_city", content="User lives in Pune.")
    # Two independent basal dendritic branches (no blurring!):
    pune.btsp_capture(
        embedder.embed("User lives in Pune."),
        fly_hash=fly,
        apical_vec=embedder.embed("personal life, home, local recommendations"),
    )
    pune.btsp_capture(
        embedder.embed("home address, near my home, local area, city I live in"),
        fly_hash=fly,
    )

    print(
        f"Loaded '{pune.neuron_id}' | branches={len(pune.basal_branches)} | "
        f"fly_bits={len(pune.fly_bits)} | theta_m={pune.theta_m:.3f}"
    )
    print("Try: 'Recommend a good local biryani spot near my home.' or 'hey bro what is up lol' or 'quit'\n")

    while True:
        msg = input("You> ").strip()
        if not msg or msg.lower() in {"quit", "exit"}:
            break

        surprise, reason = dopamine.score(msg)
        print(f"  [Dopamine Gate] surprise={surprise:.2f} ({reason})")

        vec = embedder.embed(msg)
        q_bits = fly.encode(vec)
        overlap = len(q_bits & pune.fly_bits)

        res = pune.stimulate(basal_vec=vec, apical_vec=vec)
        status = ">>> FIRED" if res.fired else "... ASLEEP"
        print(
            f"  [{status}] branch={res.best_branch_idx} | sim={res.raw_sim:.3f} | "
            f"charge={res.basal_charge:.3f} | apical={res.apical_gain:.2f}x | "
            f"score={res.final_score:.3f} | theta_m={res.theta_m:.3f} | "
            f"fly_overlap={overlap}/16 | rewires={pune.rewire_count}"
        )
        if res.memory_output:
            print(f"  [Memory] {res.memory_output}")
        print()


if __name__ == "__main__":
    main()
