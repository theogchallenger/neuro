"""Pure bio-inspired cortical neural network layer built from HumanCorticalNeuron units.

Zero text storage, zero regexes, zero LLMs: operates strictly on dense vectors,
sparse FlyHash bitmasks, k-WTA lateral inhibition, apical-basal coincidence,
and 3-factor dopamine error-driven plasticity.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .embedder import RunningMeanCenterer, normalize
from .living_neuron import FlyHash
from .human_neuron import DendriticBranch, HumanCorticalNeuron, HumanFireResult


@dataclass
class LayerForwardResult:
    """Population spike pattern & compute telemetry from a cortical layer pass."""

    winner_ids: List[int]
    outputs: List[HumanFireResult]
    similarity_ops: int
    flyhash_skipped: int
    mean_prediction_error: float


class HumanCorticalLayer:
    """Competitive sparse cortical column layer with k-WTA and 3-factor plasticity."""

    def __init__(
        self,
        num_neurons: int,
        input_dim: int,
        k_active: int = 1,
        max_branches: int = 24,
        use_flyhash: bool = True,
        use_centerer: Optional[bool] = None,
        syn_habituation: Optional[float] = None,
        pv_alpha: Optional[float] = None,
        learning_rule: str = "urbanczik_senn",
    ):
        self.num_neurons = num_neurons
        self.input_dim = input_dim
        self.k_active = max(1, k_active)
        self.use_flyhash = use_flyhash
        self.use_centerer = False if use_centerer is None else use_centerer
        self.learning_rule = learning_rule
        self.syn_habituation = (0.5 if input_dim >= 512 else 0.0) if syn_habituation is None else syn_habituation
        self.pv_alpha = (0.5 if input_dim >= 64 else 0.0) if pv_alpha is None else pv_alpha
        self._syn_rate: List[float] = [0.0] * input_dim
        self._syn_seen: int = 0
        self._readout_dirty: bool = True
        self._cached_gains: List[float] = []
        self._cached_g_cent: List[float] = []
        self._cached_adj_cents: List[List[float]] = []
        self._cached_g_dot_adj: List[float] = []
        self._cached_g_base: float = 0.0
        self._cached_hab_baselines: List[float] = []
        self.centerer = RunningMeanCenterer(warmup=4)
        self.neurons: List[HumanCorticalNeuron] = [
            HumanCorticalNeuron(
                neuron_id=f"col_{i}",
                role="cortical_column",
                max_branches=max_branches,
            )
            for i in range(num_neurons)
        ]
        expand_dim = 512 if input_dim >= 16 else 32
        top_k_bits = 24 if input_dim >= 16 else 6
        self._flyhash = FlyHash(
            input_dim=input_dim,
            expand_dim=expand_dim,
            top_k_bits=top_k_bits,
            seed=42,
        )

    def add_column(self) -> int:
        """Open-world cortical neurogenesis: dynamically births a new column."""
        new_idx = len(self.neurons)
        self.neurons.append(
            HumanCorticalNeuron(
                neuron_id=f"col_{new_idx}",
                role="cortical_column",
                max_branches=self.neurons[0].max_branches if self.neurons else 24,
            )
        )
        self.num_neurons = len(self.neurons)
        return new_idx

    def _mask(self, vec: List[float]) -> int:
        bits = self._flyhash.encode(vec)
        m = 0
        for idx in bits:
            m |= 1 << idx
        return m

    def _refresh_centroid(self, idx: int) -> None:
        n = self.neurons[idx]
        n.update_centroid()
        n.centroid_fly_mask = self._mask(n.centroid) if n.centroid else 0

    def forward(
        self,
        x: List[float],
        context_vec: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        threshold_override: Optional[float] = 0.45,
        _pre_centered: bool = False,
        read_only: bool = False,
    ) -> LayerForwardResult:
        """Evaluates input vector across columns with FlyHash pre-gating and k-WTA inhibition."""
        norm_x = normalize(x) if _pre_centered else (self.centerer.center(x, update=False) if self.use_centerer else normalize(x))
        q_mask = self._mask(norm_x) if self.use_flyhash else 0
        sim_ops = 0
        fly_skipped = 0
        fired_list: List[Tuple[int, HumanFireResult]] = []

        for idx, n in enumerate(self.neurons):
            if not n._active_branches():
                continue
            if self.use_flyhash and q_mask and n.centroid_fly_mask and (q_mask & n.centroid_fly_mask) == 0:
                fly_skipped += 1
                continue
            sim_ops += len(n._active_branches())
            res = n.receive(
                norm_x,
                center_input=False,
                now_ts=now_ts,
                threshold_override=threshold_override,
                context_vec=context_vec,
                reset_latch=True,
                pool_top_k=5 if context_vec is None else 1,
                read_only=read_only,
            )
            if res.fired:
                fired_list.append((idx, res))

        # Fallback if FlyHash skipped all columns on a noisy query
        if not fired_list and fly_skipped > 0:
            for idx, n in enumerate(self.neurons):
                if not n._active_branches():
                    continue
                sim_ops += len(n._active_branches())
                res = n.receive(
                    norm_x,
                    center_input=False,
                    now_ts=now_ts,
                    threshold_override=threshold_override,
                    context_vec=context_vec,
                    reset_latch=True,
                    pool_top_k=5 if context_vec is None else 1,
                    read_only=read_only,
                )
                if res.fired:
                    fired_list.append((idx, res))

        # PV+ k-WTA lateral inhibition with Turrigiano homeostatic scaling + predictive error
        active_baselines = [self.neurons[idx]._baseline_sim for idx, _ in fired_list if self.neurons[idx]._baseline_count > 0]
        g_base = (sum(active_baselines) / len(active_baselines)) if active_baselines else 0.0

        def _calibrated_drive(item: Tuple[int, HumanFireResult]) -> float:
            idx, r = item
            n = self.neurons[idx]
            h_adj = 0.5 * (n._baseline_sim - g_base) if n._baseline_count > 0 else 0.0
            return r.drive - h_adj - 0.2 * r.prediction_error_norm

        fired_list.sort(key=_calibrated_drive, reverse=True)
        winners = fired_list[: self.k_active]
        winner_ids = [idx for idx, _ in winners]

        # Hebbian lateral assembly wiring among co-active winners
        if not read_only and len(winner_ids) >= 2:
            for i, a in enumerate(winner_ids):
                for b in winner_ids[i + 1 :]:
                    na, nb = self.neurons[a], self.neurons[b]
                    na.hebbian_links[nb.neuron_id] = round(min(1.0, na.hebbian_links.get(nb.neuron_id, 0.0) + 0.15), 3)
                    nb.hebbian_links[na.neuron_id] = round(min(1.0, nb.hebbian_links.get(na.neuron_id, 0.0) + 0.15), 3)

        errs = [res.prediction_error_norm for _, res in winners]
        mean_err = round(sum(errs) / len(errs), 4) if errs else 1.0
        return LayerForwardResult(
            winner_ids=winner_ids,
            outputs=[res for _, res in winners],
            similarity_ops=sim_ops,
            flyhash_skipped=fly_skipped,
            mean_prediction_error=mean_err,
        )

    def predict(
        self,
        x: List[float],
        context_vec: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
        threshold_override: Optional[float] = -1.0,
    ) -> Optional[int]:
        """Returns top-1 winning column index via competitive k-WTA (or None if below threshold)."""
        if (self.syn_habituation > 0.0 or self.pv_alpha > 0.0) and context_vec is None and len(self.neurons) >= 2:
            if self._readout_dirty:
                gains = (
                    [1.0 / (1.0 + self.syn_habituation * 50.0 * (self._syn_rate[i] / max(1, self._syn_seen))) for i in range(self.input_dim)]
                    if self.syn_habituation > 0.0 and self._syn_seen > 0
                    else [1.0] * self.input_dim
                )
                cents = [
                    normalize([n.centroid[i] * gains[i] for i in range(self.input_dim)]) if n.centroid else []
                    for n in self.neurons
                ]
                valid_c = [ct for ct in cents if ct]
                g_cent = (
                    [sum(ct[i] for ct in valid_c) / len(valid_c) for i in range(self.input_dim)]
                    if self.pv_alpha > 0.0 and valid_c
                    else [0.0] * self.input_dim
                )
                adj_cents = [
                    normalize([ct[i] - self.pv_alpha * g_cent[i] for i in range(self.input_dim)]) if ct else []
                    for ct in cents
                ]
                self._cached_gains = gains
                self._cached_g_cent = g_cent
                self._cached_adj_cents = adj_cents
                self._cached_g_dot_adj = [
                    sum(g_cent[i] * ct[i] for i in range(self.input_dim)) if ct else 0.0
                    for ct in adj_cents
                ]
                active_bases = [n._baseline_sim for n in self.neurons if n._baseline_count > 0]
                self._cached_g_base = sum(active_bases) / len(active_bases) if active_bases else 0.0
                # Compute habituated baseline familiarity per column from its consolidated dendritic branches
                hab_bases: List[float] = []
                for idx, n in enumerate(self.neurons):
                    ct = cents[idx]
                    ab = [b for b in n._active_branches() if len(b.weights) == self.input_dim and any(b.weights)]
                    if ct and ab:
                        sims = []
                        for b in ab:
                            bw = normalize([b.weights[i] * gains[i] for i in range(self.input_dim)])
                            sims.append(sum(a * c_v for a, c_v in zip(bw, ct)))
                        hab_bases.append(sum(sims) / len(sims))
                    else:
                        hab_bases.append(0.1)
                self._cached_hab_baselines = hab_bases
                self._readout_dirty = False

            nx = self.centerer.center(x, update=False) if self.use_centerer else normalize(x)
            gains = self._cached_gains
            nz_raw = [(i, nx[i] * gains[i]) for i in range(self.input_dim) if nx[i] != 0.0]
            norm_vh = math.sqrt(sum(v * v for _, v in nz_raw)) or 1.0
            nz_hab = [(i, v / norm_vh) for i, v in nz_raw]
            # Exact dot(vh - pv_alpha * g_cent, adj_cent) using normalized vh + cached g_dot_adj
            scores = []
            for idx, ct in enumerate(self._cached_adj_cents):
                if not ct:
                    continue
                dot_vh = sum(val * ct[i] for i, val in nz_hab)
                sim = dot_vh - self.pv_alpha * self._cached_g_dot_adj[idx]
                n = self.neurons[idx]
                h_adj = 0.2 * (n._baseline_sim - self._cached_g_base) if n._baseline_count > 0 else 0.0
                scores.append((sim - h_adj, idx))
            if not scores:
                return None
            scores.sort(reverse=True)
            k1 = scores[0][1]
            if len(scores) >= 2:
                k2 = scores[1][1]
                c1, c2 = self._cached_adj_cents[k1], self._cached_adj_cents[k2]
                # 2-Pass Top-Down Biased Competition: suppress shared expectation between top-2 hypotheses
                s1 = sum(val * (c1[i] - 0.3 * c2[i]) for i, val in nz_hab)
                s2 = sum(val * (c2[i] - 0.3 * c1[i]) for i, val in nz_hab)
                if (scores[1][0] + 0.3 * s2) > (scores[0][0] + 0.3 * s1):
                    return k2
            return k1
        res = self.forward(x, context_vec=context_vec, now_ts=now_ts, threshold_override=threshold_override, read_only=True)
        return res.winner_ids[0] if res.winner_ids else None

    def train_step(
        self,
        x: List[float],
        target_idx: int,
        context_vec: Optional[List[float]] = None,
        now_ts: Optional[float] = None,
    ) -> Dict[str, object]:
        """3-factor error-driven cortical learning: reward correct winner, LTD false winner, teach target."""
        self._readout_dirty = True
        norm_x = self.centerer.center(x, update=True) if self.use_centerer else normalize(x)
        if self.syn_habituation > 0.0 and len(norm_x) == self.input_dim:
            self._syn_seen += 1
            for i, val in enumerate(norm_x):
                if val != 0.0:
                    self._syn_rate[i] += abs(val)
        fwd = self.forward(norm_x, context_vec=context_vec, now_ts=now_ts, threshold_override=0.30, _pre_centered=True)
        pred = fwd.winner_ids[0] if fwd.winner_ids else None

        if self.learning_rule == "urbanczik_senn" and context_vec is None:
            t_neuron = self.neurons[target_idx]
            if not [b for b in t_neuron._active_branches() if len(b.weights) == self.input_dim]:
                t_neuron.branches = []
                for _ in range(min(8, t_neuron.max_branches)):
                    t_neuron.branches.append(
                        DendriticBranch(
                            branch_id=t_neuron._alloc_id(),
                            weights=[0.0] * self.input_dim,
                            context_tag=f"col_{target_idx}",
                            trapped_ampa=0.5,
                            pkmzeta=0.5,
                            silent_filopodia=False,
                        )
                    )
            us_res = t_neuron.urbanczik_senn_step(norm_x, soma_target=1.0, lr=0.20, beta=4.0, top_k=2)
            t_neuron.urbanczik_senn_step(norm_x, soma_target=1.0, lr=0.20, beta=4.0, top_k=2)
            # Update column readout centroid from active plastic dendritic branches (pure cellular, 0 update_soma)
            active_b = [normalize(b.weights) for b in t_neuron._active_branches() if any(b.weights)]
            if active_b:
                mean_w = [sum(bw[i] for bw in active_b) / len(active_b) for i in range(self.input_dim)]
                t_neuron.centroid = normalize(mean_w)
                sim = sum(a * b for a, b in zip(norm_x, t_neuron.centroid))
                t_neuron._baseline_count += 1
                t_neuron._baseline_sim += (sim - t_neuron._baseline_sim) / t_neuron._baseline_count
            return {"correct": pred == target_idx, "pred": pred, "urbanczik_senn": us_res}

        self.neurons[target_idx].update_soma(norm_x)
        if pred == target_idx:
            dop = self.neurons[target_idx].apply_dopamine(reward=1.0)
            self._refresh_centroid(target_idx)
            return {"correct": True, "pred": pred, "dopamine": dop}

        if pred is not None and pred != target_idx:
            self.neurons[pred].apply_dopamine(reward=-0.5, lr=0.10)
            self._refresh_centroid(pred)

        learned = self.neurons[target_idx].learn(
            norm_x,
            context_tag=f"col_{target_idx}",
            center_input=False,
            context_vec=context_vec,
            now_ts=now_ts,
        )
        self._refresh_centroid(target_idx)
        return {"correct": False, "pred": pred, "target": target_idx, "learned": learned}

    def sleep(self) -> Dict[str, int]:
        """Runs glial sleep consolidation & resets M-current/ATP across all cortical columns."""
        self._readout_dirty = True
        pruned = 0
        for idx, n in enumerate(self.neurons):
            rep = n.sleep_consolidate()
            pruned += len(rep["c1q_pruned_branches"])
            n.centroid_fly_mask = self._mask(n.centroid) if n.centroid else 0
        return {"columns": len(self.neurons), "pruned_branches": pruned}
