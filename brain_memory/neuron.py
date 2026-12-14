"""Real Self-Learning Digital Memory Neuron (Semantic Vectors + Oja's Rule + LIF)."""

from dataclasses import dataclass, field
import math
import time
from typing import Dict, List, Optional

from .embedder import cosine_similarity, normalize


@dataclass
class FireResult:
    """Observable outcome of stimulating a DigitalNeuron with a meaning vector."""

    neuron_id: str
    fired: bool
    similarity: float
    charge: float
    energy_before: float
    energy_after: float
    emitted_signals: Dict[str, float]
    memory_output: Optional[str] = None


@dataclass
class DigitalNeuron:
    """A stateful, self-learning, sparse memory neuron (zero hardcoded keywords)."""

    neuron_id: str
    content: str
    weights: List[float] = field(default_factory=list)
    synapses: Dict[str, float] = field(default_factory=dict)
    energy: float = 0.0
    threshold: float = 0.65
    leak_rate: float = 0.25
    baseline_sim: float = 0.76
    strength: float = 1.0
    fire_count: int = 0
    learn_count: int = 0
    last_fired_at: float = field(default_factory=time.time)

    def stimulate(self, input_vec: List[float], incoming_signal: float = 0.0) -> FireResult:
        """Apply leak, compute calibrated semantic charge + incoming signal, and fire if >= threshold."""
        energy_before = round(self.energy, 4)
        leaked = max(0.0, self.energy - self.leak_rate)

        sim = max(0.0, cosine_similarity(input_vec, self.weights)) if self.weights else 0.0
        if 0.0 < self.baseline_sim < 1.0:
            charge = max(0.0, (sim - self.baseline_sim) / (1.0 - self.baseline_sim))
            charge = min(1.0, charge * 1.6)
        else:
            charge = sim

        # incoming_signal can be positive (excitatory) or negative (inhibitory).
        total = max(0.0, min(1.0, leaked + (charge * self.strength) + incoming_signal))

        if total >= self.threshold:
            self.fire_count += 1
            self.last_fired_at = time.time()
            self.strength = min(1.0, self.strength + 0.03)
            # Synapses can carry positive (excitatory) or negative (inhibitory) weights.
            emitted = {t: round(w * total, 4) for t, w in self.synapses.items()}
            self.energy = 0.15  # slightly warm for immediate follow-up
            return FireResult(
                neuron_id=self.neuron_id,
                fired=True,
                similarity=round(sim, 4),
                charge=round(charge, 4),
                energy_before=energy_before,
                energy_after=round(self.energy, 4),
                emitted_signals=emitted,
                memory_output=self.content,
            )

        self.energy = round(total, 4)
        return FireResult(
            neuron_id=self.neuron_id,
            fired=False,
            similarity=round(sim, 4),
            charge=round(charge, 4),
            energy_before=energy_before,
            energy_after=self.energy,
            emitted_signals={},
            memory_output=None,
        )

    def learn(self, input_vec: List[float], reward: float = 1.0, learning_rate: float = 0.35) -> None:
        """Update learned weights via Reward-Modulated Oja's Rule (+1 pulls toward, -1 pushes away)."""
        x = normalize(input_vec)
        if not x:
            return

        if not self.weights:
            if reward > 0:
                self.weights = x
                self.learn_count += 1
            return

        if len(self.weights) != len(x):
            raise ValueError(f"Dimension mismatch: neuron={len(self.weights)} vs input={len(x)}")

        if reward >= 0:
            y = max(0.1, cosine_similarity(x, self.weights))
            updated = [
                w + learning_rate * reward * y * (xi - y * w)
                for w, xi in zip(self.weights, x)
            ]
        else:
            # Negative feedback pushes the neuron's weights away from this unwanted pattern.
            updated = [
                w + learning_rate * reward * xi
                for w, xi in zip(self.weights, x)
            ]

        self.weights = normalize(updated)
        self.learn_count += 1

    def wire_to(self, target_id: str, boost: float = 0.15) -> float:
        """Hebbian learning: positive boost = excitatory link, negative = inhibitory link."""
        default_w = 0.3 if boost >= 0 else -0.3
        current = self.synapses.get(target_id, default_w)
        updated = round(max(-1.0, min(1.0, current + boost)), 4)
        self.synapses[target_id] = updated
        return updated

    def apply_decay(self, hours_elapsed: float, half_life_hours: float = 168.0) -> float:
        """Natural forgetting: unused strength and weak synapses decay over time."""
        if hours_elapsed <= 0:
            return self.strength
        factor = math.pow(0.5, hours_elapsed / half_life_hours)
        self.strength = round(max(0.05, self.strength * factor), 4)
        self.synapses = {
            k: round(v * factor, 4)
            for k, v in self.synapses.items()
            if abs(v * factor) >= 0.05
        }
        return self.strength

    def to_dict(self) -> dict:
        return {
            "neuron_id": self.neuron_id,
            "content": self.content,
            "weights": list(self.weights),
            "synapses": dict(self.synapses),
            "energy": self.energy,
            "threshold": self.threshold,
            "leak_rate": self.leak_rate,
            "baseline_sim": self.baseline_sim,
            "strength": self.strength,
            "fire_count": self.fire_count,
            "learn_count": self.learn_count,
            "last_fired_at": self.last_fired_at,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "DigitalNeuron":
        return cls(**data)
