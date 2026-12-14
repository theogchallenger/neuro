"""Mode-free, continuous-time human cortical pyramidal neuron & spiking microcircuit.

Zero separate train()/predict()/observe() modes:
- ONE unified `live_step()` physical loop running every dt_ms.
- 21-compartment cable tree (16 distal basal twigs -> 4 proximal basal trunks + 4 distal apical twigs -> dCaAP nexus -> HH human soma).
- Real biophysical integration from `biophysics.py` (Cm=0.5, Na/K/HCN/ATP/K_ATP/I_M/SK, AMPA/NMDA/GABA-A/GABA-B, TripartiteAstrocyte).
- Unified local plasticity: STDP/BTSP eligibility + spine [Ca2+] CaMKII/Calcineurin + Dopamine/ACh gating + Turrigiano scaling.
"""

from __future__ import annotations

import math
import random
from typing import Dict, List, Optional, Tuple

from .biophysics import ConductanceDendrite, DendriticCompartment, HodgkinHuxleyHumanSoma, TripartiteAstrocyte


class LivingHumanNeuron:
    """Single mode-free human L2/3-L5 pyramidal neuron with 21 cable-coupled dendritic compartments."""

    def __init__(
        self,
        input_dim: int,
        n_trunks: int = 4,
        twigs_per_trunk: int = 4,
        n_apical_twigs: int = 4,
        tau_elig_ms: float = 120.0,
        r_neck_mohm: float = 65.0,
        release_prob: float = 1.0,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.n_trunks = n_trunks
        self.twigs_per_trunk = twigs_per_trunk
        self.n_basal_twigs = n_trunks * twigs_per_trunk
        self.n_apical_twigs = n_apical_twigs
        self.tau_elig_ms = tau_elig_ms
        self.r_neck_mohm = r_neck_mohm  # Human spine neck resistance (50-80 MOhm)
        self.release_prob = release_prob
        self._rng = random.Random(seed)

        # 21+ compartments: distal basal twigs -> proximal basal trunks -> soma; apical twigs -> dCaAP nexus -> soma
        self.basal_twigs: List[ConductanceDendrite] = [ConductanceDendrite(g_hcn=0.04) for _ in range(self.n_basal_twigs)]
        self.basal_trunks: List[ConductanceDendrite] = [ConductanceDendrite(g_hcn=0.04) for _ in range(self.n_trunks)]
        self.apical_twigs: List[ConductanceDendrite] = [ConductanceDendrite(g_hcn=0.06) for _ in range(self.n_apical_twigs)]
        self.apical_nexus = ConductanceDendrite(g_hcn=0.08)

        self.soma = HodgkinHuxleyHumanSoma(c_m=0.5, g_hcn=0.15, g_katp=1.2, g_m=0.4, g_sk=0.6)
        self.astrocyte = TripartiteAstrocyte()

        # Sparse synaptic weights & per-twig clustered weights + spine [Ca2+] + BTSP eligibility
        self.weights: List[float] = [0.0] * input_dim
        self.twig_weights: List[Dict[int, float]] = [{} for _ in range(self.n_basal_twigs)]
        self.apical_weights: List[float] = [0.0] * input_dim
        self.ca_traces: Dict[int, float] = {}
        self.eligibility: Dict[int, float] = {}
        self.apical_eligibility: Dict[int, float] = {}

        self.bap_trace: float = 0.0
        self.ais_offset_mv: float = 0.0
        self.firing_rate_ema: float = 0.08
        self.last_spiked: bool = False

    def _dcaap_nexus(self, v_mv: float) -> float:
        """Gidon et al. (2020) human L2/3 non-monotonic dendritic Ca2+ action potential."""
        if v_mv < -52.0:
            return 0.0
        if v_mv <= -42.0:
            return 2.0 * (v_mv + 52.0) / 10.0
        diff = v_mv - (-42.0)
        return 2.0 * math.exp(-(diff * diff) / (2.0 * 7.0 * 7.0))

    def live_step(
        self,
        basal_spikes: List[float],
        apical_spikes: Optional[List[float]] = None,
        soma_gaba_a: float = 0.0,
        dend_gaba_b: float = 0.0,
        dopamine: float = 0.0,
        ach: float = 0.0,
        i_teacher: float = 0.0,
        plastic: bool = True,
        dt_ms: float = 2.0,
    ) -> Dict[str, object]:
        """ONE mode-free continuous-time physical step: integrate -> spike -> bAP/BAC -> local plasticity."""
        nz_basal = [
            (i, val) for i, val in enumerate(basal_spikes)
            if val != 0.0 and (self.release_prob >= 1.0 or self._rng.random() < self.release_prob)
        ]
        nz_apical = [(i, val) for i, val in enumerate(apical_spikes) if val != 0.0] if apical_spikes else []

        # 1. Decay STDP/BTSP eligibility traces continuously
        decay = math.exp(-dt_ms / self.tau_elig_ms)
        for elig_map in (self.eligibility, self.apical_eligibility):
            dead = []
            for idx in elig_map:
                elig_map[idx] *= decay
                if elig_map[idx] < 1e-4:
                    dead.append(idx)
            for idx in dead:
                del elig_map[idx]

        for idx, val in nz_basal:
            if val > 0.0:
                self.eligibility[idx] = min(2.0, self.eligibility.get(idx, 0.0) + val)
        for idx, val in nz_apical:
            if val > 0.0:
                self.apical_eligibility[idx] = min(2.0, self.apical_eligibility.get(idx, 0.0) + val)

        # 2. Astrocyte senses glutamate spillover & modulates NMDA via D-serine
        glu = (sum(abs(v) for _, v in nz_basal) + sum(abs(v) for _, v in nz_apical)) * 0.15
        d_ser = self.astrocyte.step(synaptic_glu=glu, dt_ms=dt_ms)["d_serine"]

        # 3. Route basal spikes through Spine Neck Resistance (R_neck) into 16 distal basal twigs
        # High R_neck (50-80 MOhm) creates large local spine-head depolarization (~13 mV) for NMDA while attenuating to twig/soma
        neck_atten = 50.0 / (50.0 + self.r_neck_mohm)
        spine_head_mv = 0.0
        twig_sums = [0.0] * self.n_basal_twigs
        inv_tw = 1.0 / self.n_basal_twigs
        for tw_idx in range(self.n_basal_twigs):
            tw_w = self.twig_weights[tw_idx]
            s = 0.0
            for i, val in nz_basal:
                w_eff = tw_w[i] if i in tw_w else self.weights[i] * inv_tw
                local_epsp = val * w_eff
                spine_head_mv = max(spine_head_mv, abs(local_epsp) * (self.r_neck_mohm * 0.22))
                s += local_epsp * (1.5 * neck_atten)
            twig_sums[tw_idx] = s

        trunk_drive = [0.0] * self.n_trunks
        total_basal_nmda = 0.0
        twig_vs: List[float] = []
        for tw_idx, tw in enumerate(self.basal_twigs):
            exc = max(0.0, twig_sums[tw_idx])
            inh = max(0.0, -twig_sums[tw_idx]) + dend_gaba_b * 0.35
            res_tw = tw.step(ampa_in=0.14 * exc, nmda_in=0.10 * exc, gaba_b_in=inh, dt_ms=dt_ms)
            twig_vs.append(res_tw["v_mv"])
            total_basal_nmda += res_tw["g_nmda"]
            # Attenuated axial current from distal twig -> proximal trunk
            trunk_drive[tw_idx // self.twigs_per_trunk] += 0.35 * max(0.0, res_tw["v_mv"] - tw.v_rest)

        total_trunk_ax = 0.0
        for tr_idx, tr in enumerate(self.basal_trunks):
            tr_in = trunk_drive[tr_idx] * 0.06
            res_tr = tr.step(ampa_in=tr_in, nmda_in=tr_in * 0.8, gaba_b_in=dend_gaba_b * 0.5, dt_ms=dt_ms)
            total_trunk_ax += 0.32 * max(0.0, res_tr["v_mv"] - tr.v_rest)

        # 4. Route top-down apical spikes into 4 distal apical twigs -> dCaAP nexus
        ap_twig_sums = [0.0] * self.n_apical_twigs
        for i, val in nz_apical:
            ap_twig_sums[i % self.n_apical_twigs] += val * self.apical_weights[i]

        nexus_drive = 0.0
        for aw_idx, aw in enumerate(self.apical_twigs):
            exc = max(0.0, ap_twig_sums[aw_idx])
            res_aw = aw.step(ampa_in=0.12 * exc, nmda_in=0.10 * exc, gaba_b_in=dend_gaba_b, dt_ms=dt_ms)
            nexus_drive += 0.35 * max(0.0, res_aw["v_mv"] - aw.v_rest)

        res_nex = self.apical_nexus.step(
            ampa_in=0.05 * nexus_drive + 0.03 * total_trunk_ax,
            nmda_in=0.06 * nexus_drive + 0.03 * total_trunk_ax,
            gaba_b_in=dend_gaba_b,
            dt_ms=dt_ms,
        )
        dcaap = self._dcaap_nexus(self.apical_nexus.v_mv)
        bac = min(1.0, max(0.0, (self.apical_nexus.v_mv + 60.0) / 25.0) * self.bap_trace)

        # 5. Somatic HH integration (cables + dCaAP + Larkum BAC - PV+ GABA-A shunt - AIS offset)
        gaba_soma_cur = soma_gaba_a * max(0.0, self.soma.v_mv - (-70.0))
        i_soma = max(0.0, total_trunk_ax + 0.45 * dcaap + 1.8 * bac + i_teacher - gaba_soma_cur - self.ais_offset_mv * 0.25)
        soma_res = self.soma.step(i_ext=i_soma, dt_ms=dt_ms)
        spiked = soma_res["spikes"] > 0
        self.last_spiked = spiked
        if spiked:
            self.bap_trace = 1.0
        else:
            self.bap_trace *= math.exp(-dt_ms / 25.0)

        # AIS homeostatic threshold adaptation (spikes + ACh novelty recruitment)
        self.firing_rate_ema = 0.96 * self.firing_rate_ema + 0.04 * (1.0 if spiked else 0.0)
        if ach > 0.0 and nz_basal and soma_gaba_a < 0.5:
            self.ais_offset_mv = min(4.0, self.ais_offset_mv + 0.35)
        else:
            self.ais_offset_mv = max(-4.0, min(4.0, self.ais_offset_mv + 0.05 * (self.firing_rate_ema - 0.08)))

        # 6. ONE unified local plasticity rule: STDP/BTSP + [Ca2+] + Dopamine/ACh + branch clustering
        ach_recruit = 0.35 * ach if (ach > 0.0 and nz_basal and soma_gaba_a < 0.5) else 0.0
        if plastic and (spiked or bac > 0.25 or dopamine != 0.0 or i_teacher > 0.0 or ach_recruit > 0.0):
            mod_gain = (1.0 + 0.6 * ach) * d_ser
            ltp_drive = (0.15 if (spiked or i_teacher > 0.0) else 0.0) + 0.25 * bac + 0.65 * max(0.0, dopamine) + ach_recruit
            ltd_drive = 0.12 * max(0.0, -dopamine)
            if ltp_drive > 0.0:
                # Cluster co-active synapses onto the winning (or first unused) basal twig
                unused_tw = [b for b in range(self.n_basal_twigs) if not self.twig_weights[b]]
                best_tw = max(range(self.n_basal_twigs), key=lambda b: twig_vs[b])
                win_tw = unused_tw[0] if (unused_tw and twig_vs[best_tw] < -65.0) else best_tw
                tw_map = self.twig_weights[win_tw]
                active_set = set(self.eligibility.keys())
                for idx, elig in self.eligibility.items():
                    ca = self.ca_traces.get(idx, 0.05) * 0.9 + (ltp_drive * elig * mod_gain) * (1.0 + spine_head_mv * 0.05)
                    self.ca_traces[idx] = ca
                    if ca >= 0.08:
                        delta = 0.35 * ltp_drive * elig * mod_gain
                        self.weights[idx] = min(2.0, self.weights[idx] + delta)
                        tw_map[idx] = min(2.0, tw_map.get(idx, 0.0) + delta)
                # Heterosynaptic plasticity: LTP on active cluster depresses unstimulated neighbor spines on the same twig
                for nb_idx in list(tw_map.keys()):
                    if nb_idx not in active_set and tw_map[nb_idx] > 0.0:
                        tw_map[nb_idx] = max(0.0, tw_map[nb_idx] - 0.06 * ltp_drive)
                        self.weights[nb_idx] = max(0.0, self.weights[nb_idx] - 0.03 * ltp_drive)
                for idx, elig in self.apical_eligibility.items():
                    self.apical_weights[idx] = min(2.0, self.apical_weights[idx] + 0.10 * ltp_drive * elig * mod_gain)
            if ltd_drive > 0.0:
                for idx, elig in self.eligibility.items():
                    self.weights[idx] = max(-0.5, self.weights[idx] - 0.10 * ltd_drive * elig)

            # Turrigiano homeostatic normalization
            n2 = math.sqrt(sum(w * w for w in self.weights))
            if n2 > 1.0:
                inv = 1.0 / n2
                self.weights = [w * inv for w in self.weights]
                for tw_map in self.twig_weights:
                    for idx in tw_map:
                        tw_map[idx] *= inv

        return {
            "v_soma": soma_res["v_mv"],
            "spikes": soma_res["spikes"],
            "spiked": spiked,
            "v_nexus": res_nex["v_mv"],
            "dcaap": round(dcaap, 4),
            "bac": round(bac, 4),
            "atp_level": soma_res["atp_level"],
            "basal_nmda": round(total_basal_nmda / self.n_basal_twigs, 4),
            "trunk_drive": round(total_trunk_ax, 4),
            "spine_head_mv": round(spine_head_mv, 3),
        }


class CorticalMicrocircuit:
    """Real spiking cortical microcircuit: N LivingHumanNeuron pyramidal cells + PV+ & SST+ interneurons."""

    def __init__(self, num_pyramidal: int, input_dim: int):
        self.num_pyramidal = num_pyramidal
        self.input_dim = input_dim
        self.pyramidal: List[LivingHumanNeuron] = [LivingHumanNeuron(input_dim=input_dim) for _ in range(num_pyramidal)]
        # Fast-spiking PV+ somatic, slow SST+ dendritic, and VIP+ disinhibitory interneurons
        self.pv_soma = HodgkinHuxleyHumanSoma(c_m=0.4, g_katp=0.0, g_m=0.0, g_sk=0.0)
        self.sst_soma = HodgkinHuxleyHumanSoma(c_m=0.6, g_katp=0.0, g_m=0.2, g_sk=0.2)
        self.vip_soma = HodgkinHuxleyHumanSoma(c_m=0.45, g_katp=0.0, g_m=0.0, g_sk=0.0)
        self.pv_rate: float = 0.0
        self.sst_rate: float = 0.0
        self.vip_rate: float = 0.0

    def step_circuit(
        self,
        sensory_spikes: List[float],
        apical_spikes: Optional[List[float]] = None,
        teacher_idx: Optional[int] = None,
        dopamine: float = 0.0,
        ach: float = 0.0,
        dt_ms: float = 2.0,
    ) -> Dict[str, object]:
        """Advances all Pyramidal, PV+, and SST+ neurons together in continuous time."""
        # Feedback inhibition from previous step's PV+ & SST+ spiking
        soma_inh = self.pv_rate * 2.2
        dend_inh = self.sst_rate * 0.25

        pyr_res = []
        total_pyr_spikes = 0
        # Instantaneous PV+ winner-take-most gating when teacher_idx is None
        best_match = None
        if teacher_idx is None and ach > 0.0:
            nz_s = [(i, v) for i, v in enumerate(sensory_spikes) if v != 0.0]
            if nz_s:
                best_match = max(
                    range(self.num_pyramidal),
                    key=lambda k: sum(v * self.pyramidal[k].weights[i] for i, v in nz_s) - self.pyramidal[k].ais_offset_mv * 0.4,
                )
        for k, pyr in enumerate(self.pyramidal):
            i_teach = 12.0 if (teacher_idx is not None and teacher_idx == k) else 0.0
            ach_k = ach if (teacher_idx is not None or best_match is None or k == best_match) else 0.0
            inh_k = soma_inh + (2.0 if (best_match is not None and k != best_match) else 0.0)
            r = pyr.live_step(
                basal_spikes=sensory_spikes,
                apical_spikes=apical_spikes,
                soma_gaba_a=inh_k if (teacher_idx is None or teacher_idx != k) else 0.0,
                dend_gaba_b=dend_inh if (teacher_idx is None or teacher_idx != k) else 0.0,
                dopamine=dopamine,
                ach=ach_k,
                i_teacher=i_teach,
                dt_ms=dt_ms,
            )
            pyr_res.append(r)
            total_pyr_spikes += int(r["spikes"])

        # Excitatory pyramidal output drives fast PV+ & slow SST+; ACh/attention drives VIP+ which inhibits SST+ (disinhibition)
        vip_r = self.vip_soma.step(i_ext=ach * 12.0, dt_ms=dt_ms)
        self.vip_rate = 0.7 * self.vip_rate + 0.3 * float(vip_r["spikes"])
        pv_r = self.pv_soma.step(i_ext=total_pyr_spikes * 9.0, dt_ms=dt_ms)
        sst_in = max(0.0, 2.0 + total_pyr_spikes * 4.5 - self.vip_rate * 12.0)
        sst_r = self.sst_soma.step(i_ext=sst_in, dt_ms=dt_ms)
        self.pv_rate = 0.7 * self.pv_rate + 0.3 * float(pv_r["spikes"])
        self.sst_rate = 0.88 * self.sst_rate + 0.12 * float(sst_r["spikes"])

        winner = max(range(self.num_pyramidal), key=lambda k: pyr_res[k]["v_soma"])
        return {
            "winner": winner,
            "pyr_spikes": [r["spikes"] for r in pyr_res],
            "pv_spikes": pv_r["spikes"],
            "sst_spikes": sst_r["spikes"],
            "vip_spikes": vip_r["spikes"],
            "sst_rate": round(self.sst_rate, 4),
            "v_somas": [r["v_soma"] for r in pyr_res],
        }


class LivingCorticalSheet:
    """Bidirectional continuous-time cortical tissue: L4 Microcircuit <-> L2/3 Microcircuit.

    - Bottom-up: L4 pyramidal spikes drive L2/3 basal dendrites.
    - Top-down: L2/3 pyramidal spikes project back to L4 apical tufts (BAC coincidence).
    - Zero separate train/predict/reconstruct modes: everything runs inside `step_stream()`.
    """

    def __init__(self, input_dim: int, n_l4: int = 4, n_l23: int = 2, seed: int = 42):
        self.input_dim = input_dim
        self.n_l4 = n_l4
        self.n_l23 = n_l23
        self.l4 = CorticalMicrocircuit(num_pyramidal=n_l4, input_dim=input_dim)
        self.l23 = CorticalMicrocircuit(num_pyramidal=n_l23, input_dim=n_l4)
        self.l23_prev_spikes: List[float] = [0.0] * n_l23
        # Biological stochastic spine variance (no hand-seeded prototype weights)
        rng = random.Random(seed)
        for pyr in self.l4.pyramidal:
            w = [rng.uniform(0.005, 0.035) for _ in range(input_dim)]
            n2 = math.sqrt(sum(v * v for v in w)) or 1.0
            pyr.weights = [0.2 * v / n2 for v in w]
        for pyr in self.l23.pyramidal:
            w = [rng.uniform(0.005, 0.035) for _ in range(n_l4)]
            n2 = math.sqrt(sum(v * v for v in w)) or 1.0
            pyr.weights = [0.2 * v / n2 for v in w]

    def step_stream(
        self,
        sensory_spikes: List[float],
        dopamine: float = 0.0,
        ach: float = 0.0,
        top_down_enabled: bool = True,
        dt_ms: float = 4.0,
    ) -> Dict[str, object]:
        """Advances L4 and L2/3 together in continuous time with bidirectional spiking feedback."""
        # Project previous L2/3 spikes back to L4 apical tufts
        if top_down_enabled and any(self.l23_prev_spikes):
            l4_apical = [0.0] * self.input_dim
            for j, sp in enumerate(self.l23_prev_spikes):
                if sp > 0.0:
                    l4_apical[j % self.input_dim] += sp
        else:
            l4_apical = None

        r_l4 = self.l4.step_circuit(
            sensory_spikes=sensory_spikes,
            apical_spikes=l4_apical,
            dopamine=dopamine,
            ach=ach,
            dt_ms=dt_ms,
        )
        # Bottom-up L4 spikes (or sub-threshold dendritic drive when quiet) feed L2/3 basal dendrites
        l4_out = [float(s) if s > 0 else max(0.0, (v + 65.0) * 0.05) for s, v in zip(r_l4["pyr_spikes"], r_l4["v_somas"])]
        r_l23 = self.l23.step_circuit(
            sensory_spikes=l4_out,
            dopamine=dopamine,
            ach=ach,
            dt_ms=dt_ms,
        )
        self.l23_prev_spikes = [float(s) for s in r_l23["pyr_spikes"]]
        l4_bacs = [round(p.bap_trace * max(0.0, (p.apical_nexus.v_mv + 60.0) / 25.0), 4) for p in self.l4.pyramidal]
        return {
            "l4_winner": r_l4["winner"],
            "l23_winner": r_l23["winner"],
            "l4_spikes": r_l4["pyr_spikes"],
            "l23_spikes": r_l23["pyr_spikes"],
            "l4_v_somas": r_l4["v_somas"],
            "l23_v_somas": r_l23["v_somas"],
            "l4_pv_sst": (r_l4["pv_spikes"], r_l4["sst_spikes"]),
            "l23_pv_sst": (r_l23["pv_spikes"], r_l23["sst_spikes"]),
            "l4_max_bac": max(l4_bacs) if l4_bacs else 0.0,
        }
