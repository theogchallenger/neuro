"""Biophysical continuous-time membrane dynamics for a single human cortical neuron.

Models real leaky integrate-and-fire ODE with:
- Resting potential V_rest = -70 mV, threshold V_thr = -50 mV
- Kir2 inward-rectifier K+ bistability (DOWN-state noise gate / UP-state latch)
- M-current (KCNQ) slow spike-frequency adaptation lifted by ACh
- HCN (I_h) sag / rebound current
- Refractory period & burst DAP (depolarizing afterpotential)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass
class MembraneStepResult:
    """Output of a single continuous-time membrane integration step."""

    v_mv: float
    spiked: bool
    burst: bool
    kir2_state: str
    i_kir2: float
    i_m: float
    w_m: float


class MembraneDynamics:
    """Continuous-time Hodgkin-Huxley-reduced / AdEx-style membrane compartment."""

    def __init__(
        self,
        v_rest: float = -70.0,
        v_thr: float = -50.0,
        v_reset: float = -65.0,
        tau_m_ms: float = 20.0,
        tau_w_ms: float = 120.0,
    ):
        self.v_rest = v_rest
        self.v_thr = v_thr
        self.v_reset = v_reset
        self.tau_m_ms = tau_m_ms
        self.tau_w_ms = tau_w_ms

        self.v_mv: float = v_rest
        self.w_m: float = 0.0  # M-current adaptation state (mV equivalent)
        self.refractory_until_ms: float = -1e9
        self.last_t_ms: float = 0.0
        self.kir2_state: str = "DOWN"

    def reset(self, t_ms: float = 0.0) -> None:
        self.v_mv = self.v_rest
        self.w_m = 0.0
        self.refractory_until_ms = -1e9
        self.last_t_ms = t_ms
        self.kir2_state = "DOWN"

    def step(
        self,
        i_dend_mv: float,
        dt_ms: float = 1.0,
        ach_novelty: float = 0.0,
        now_ms: float = None,
    ) -> MembraneStepResult:
        """Advances membrane ODE by dt_ms (sub-stepped at <= 1.0 ms for stability)."""
        t = self.last_t_ms + dt_ms if now_ms is None else now_ms
        elapsed = max(0.0, t - self.last_t_ms)
        self.last_t_ms = t

        # Sub-step if elapsed > 1.0 ms so exponential decay is exact
        if elapsed > 0.0:
            n_sub = max(1, min(200, int(math.ceil(elapsed / 1.0))))
            sub_dt = elapsed / n_sub
            for s_idx in range(n_sub):
                cur_t = t - elapsed + (s_idx + 1) * sub_dt
                # External pulse applied only on the arrival sub-step
                pulse = i_dend_mv if s_idx == n_sub - 1 else 0.0
                if cur_t < self.refractory_until_ms:
                    self.w_m *= math.exp(-sub_dt / self.tau_w_ms)
                    continue
                # Kir2 inward rectifier: active hyperpolarizing conductance below -60 mV, closes in UP state
                g_kir2 = 0.35 / (1.0 + math.exp((self.v_mv + 60.0) / 3.0))
                i_kir2 = g_kir2 * (self.v_mv - (-75.0))
                # ACh suppresses M-current outward brake (muscarinic KCNQ block)
                i_m = self.w_m * (1.0 - 0.85 * max(0.0, min(1.0, ach_novelty)))
                dv = (-(self.v_mv - self.v_rest) - i_kir2 - i_m) * (sub_dt / self.tau_m_ms) + pulse
                self.v_mv += dv
                self.w_m *= math.exp(-sub_dt / self.tau_w_ms)
        else:
            self.v_mv += i_dend_mv

        self.kir2_state = "UP" if self.v_mv >= -60.0 else "DOWN"
        i_kir2_now = (0.35 / (1.0 + math.exp((self.v_mv + 60.0) / 3.0))) * (self.v_mv - (-75.0))
        i_m_now = self.w_m * (1.0 - 0.85 * max(0.0, min(1.0, ach_novelty)))

        spiked = False
        burst = False
        if self.v_mv >= self.v_thr:
            spiked = True
            burst = self.v_mv >= (self.v_thr + 6.0)
            self.v_mv = -58.0 if burst else self.v_reset
            self.w_m = min(25.0, self.w_m + (6.0 if burst else 4.0))
            self.refractory_until_ms = t + 2.0
            self.kir2_state = "UP"

        return MembraneStepResult(
            v_mv=round(self.v_mv, 3),
            spiked=spiked,
            burst=burst,
            kir2_state=self.kir2_state,
            i_kir2=round(i_kir2_now, 3),
            i_m=round(i_m_now, 3),
            w_m=round(self.w_m, 3),
        )


class DendriticCompartment:
    """Real dendritic cable compartment with AMPA, voltage-gated NMDA (Mg2+ block), dCaAP, and bAP."""

    def __init__(
        self,
        compartment_id: str,
        v_rest: float = -70.0,
        tau_d_ms: float = 15.0,
        tau_nmda_ms: float = 60.0,
        g_axial: float = 0.25,
        dcaap_enabled: bool = False,
    ):
        self.compartment_id = compartment_id
        self.v_rest = v_rest
        self.tau_d_ms = tau_d_ms
        self.tau_nmda_ms = tau_nmda_ms
        self.g_axial = g_axial
        self.dcaap_enabled = dcaap_enabled
        self.v_mv: float = v_rest
        self.g_nmda: float = 0.0
        self.bap_trace: float = 0.0

    @staticmethod
    def mg_block(v_mv: float) -> float:
        """Jahr & Stevens (1990) voltage-dependent NMDA Mg2+ unblock factor."""
        z = max(-40.0, min(40.0, -0.062 * v_mv))
        return 1.0 / (1.0 + 0.28 * math.exp(z))

    def dcaap_current(self) -> float:
        """Gidon et al. (2020) human L2/3 non-monotonic dendritic Ca2+ spike (peaks ~ -42 mV, dampens above)."""
        if not self.dcaap_enabled or self.v_mv < -52.0:
            return 0.0
        if self.v_mv <= -42.0:
            return 14.0 * (self.v_mv + 52.0) / 10.0
        diff = self.v_mv - (-42.0)
        return 14.0 * math.exp(-(diff * diff) / (2.0 * 7.0 * 7.0))

    def step(
        self,
        i_syn: float,
        v_soma_mv: float,
        dt_ms: float = 1.0,
        bap_arrived: bool = False,
    ) -> float:
        """Advances compartment ODE and returns axial current flowing into the soma."""
        self.g_nmda = self.g_nmda * math.exp(-dt_ms / self.tau_nmda_ms) + max(0.0, i_syn) * 0.35
        self.bap_trace = min(1.0, self.bap_trace * math.exp(-dt_ms / 20.0) + (1.0 if bap_arrived else 0.0))
        b_mg = self.mg_block(self.v_mv)
        i_nmda = self.g_nmda * b_mg * (0.0 - self.v_mv) * 0.12
        i_dcaap = self.dcaap_current()
        i_axial_from_soma = self.g_axial * (v_soma_mv - self.v_mv)
        dv = (-(self.v_mv - self.v_rest) + i_syn + i_nmda + i_dcaap + i_axial_from_soma) * (dt_ms / self.tau_d_ms)
        self.v_mv = max(-85.0, min(20.0, self.v_mv + dv))
        return self.g_axial * max(0.0, self.v_mv - v_soma_mv)

    @property
    def bac_coincidence(self) -> float:
        """Larkum BAC coincidence between local NMDA/Ca2+ depolarization and somatic bAP."""
        depol = max(0.0, min(1.0, (self.v_mv - (-60.0)) / 25.0))
        return round(depol * self.bap_trace, 4)


class PyramidalCompartmentNeuron:
    """Multi-compartment human pyramidal neuron coupling basal/apical dendrites to somatic MembraneDynamics."""

    def __init__(self, n_basal: int = 4, dcaap_basal: bool = False):
        self.soma = MembraneDynamics()
        self.basal: List[DendriticCompartment] = [
            DendriticCompartment(f"basal_{i}", dcaap_enabled=dcaap_basal)
            for i in range(n_basal)
        ]
        self.apical = DendriticCompartment("apical_tuft", tau_d_ms=20.0, g_axial=0.10, dcaap_enabled=False)
        self._last_spiked: bool = False

    def step(
        self,
        basal_currents: List[float],
        apical_current: float = 0.0,
        dt_ms: float = 1.0,
        ach_novelty: float = 0.0,
    ) -> Dict[str, object]:
        total_axial = 0.0
        for idx, comp in enumerate(self.basal):
            i_in = basal_currents[idx] if idx < len(basal_currents) else 0.0
            total_axial += comp.step(i_in, self.soma.v_mv, dt_ms=dt_ms, bap_arrived=self._last_spiked)
        ap_ax = self.apical.step(apical_current, self.soma.v_mv, dt_ms=dt_ms, bap_arrived=self._last_spiked)
        # Attenuated distal apical tuft only boosts soma strongly when coinciding with a somatic bAP (Larkum BAC)
        total_axial += ap_ax * (2.5 if self.apical.bap_trace > 0.1 else 0.25)
        soma_res = self.soma.step(total_axial, dt_ms=dt_ms, ach_novelty=ach_novelty)
        self._last_spiked = soma_res.spiked
        return {
            "soma": soma_res,
            "basal_mv": [round(c.v_mv, 2) for c in self.basal],
            "apical_mv": round(self.apical.v_mv, 2),
            "bac_coincidence": [c.bac_coincidence for c in self.basal],
        }


class BranchedNMDANeuron:
    """Single human pyramidal neuron with a 2-level branched tree (distal NMDA twigs -> proximal trunks -> soma).

    Models Beniaguev, Segev & London (2021): localized NMDA spikes in distal twigs feed
    non-linearly into proximal trunks (with dCaAP/NMDA gating) before reaching the soma.
    """

    def __init__(self, n_trunks: int = 2, twigs_per_trunk: int = 2, dcaap_trunks: bool = True, nexus_dcaap: bool = False):
        self.soma = MembraneDynamics()
        self.nexus_dcaap = nexus_dcaap
        self.nexus = DendriticCompartment("nexus_dcaap", tau_d_ms=10.0, g_axial=0.35, dcaap_enabled=True)
        self.trunks: List[DendriticCompartment] = [
            DendriticCompartment(f"trunk_{t}", tau_d_ms=14.0, g_axial=0.25, dcaap_enabled=dcaap_trunks)
            for t in range(n_trunks)
        ]
        self.twigs: List[List[DendriticCompartment]] = [
            [
                DendriticCompartment(f"twig_{t}_{w}", tau_d_ms=10.0, g_axial=0.35, dcaap_enabled=False)
                for w in range(twigs_per_trunk)
            ]
            for t in range(n_trunks)
        ]
        self._last_spiked: bool = False

    def reset(self) -> None:
        self.soma.reset()
        self.nexus.v_mv = self.nexus.v_rest
        self.nexus.g_nmda = 0.0
        self.nexus.bap_trace = 0.0
        self._last_spiked = False
        for t_idx, trunk in enumerate(self.trunks):
            trunk.v_mv = trunk.v_rest
            trunk.g_nmda = 0.0
            trunk.bap_trace = 0.0
            for twig in self.twigs[t_idx]:
                twig.v_mv = twig.v_rest
                twig.g_nmda = 0.0
                twig.bap_trace = 0.0

    def step(
        self,
        twig_currents: List[List[float]],
        dt_ms: float = 1.0,
        ach_novelty: float = 0.0,
    ) -> Dict[str, object]:
        total_soma_axial = 0.0
        for t_idx, trunk in enumerate(self.trunks):
            t_inputs = twig_currents[t_idx] if t_idx < len(twig_currents) else []
            trunk_in = 0.0
            for w_idx, twig in enumerate(self.twigs[t_idx]):
                i_in = t_inputs[w_idx] if w_idx < len(t_inputs) else 0.0
                trunk_in += twig.step(i_in, trunk.v_mv, dt_ms=dt_ms, bap_arrived=self._last_spiked)
            total_soma_axial += trunk.step(trunk_in * 4.0, self.soma.v_mv, dt_ms=dt_ms, bap_arrived=self._last_spiked)
        if self.nexus_dcaap:
            # Gidon et al. (2020) proximal dCaAP nexus: fires at optimal single-trunk drive, dampens when over-driven
            self.nexus.v_mv = max(-85.0, min(0.0, -70.0 + total_soma_axial * 2.2))
            soma_in = self.nexus.dcaap_current() * 0.65
        else:
            soma_in = total_soma_axial
        soma_res = self.soma.step(soma_in, dt_ms=dt_ms, ach_novelty=ach_novelty)
        self._last_spiked = soma_res.spiked
        return {
            "soma": soma_res,
            "trunk_mv": [round(tr.v_mv, 2) for tr in self.trunks],
            "twig_mv": [[round(tw.v_mv, 2) for tw in row] for row in self.twigs],
        }


class HodgkinHuxleyHumanSoma:
    """Continuous-time Hodgkin-Huxley human soma with Na_v (m^3*h), K_dr (n^4), HCN (I_h), and Cm=0.5 uF/cm^2."""

    def __init__(
        self,
        c_m: float = 0.5,
        g_na: float = 135.0,
        g_k: float = 54.0,
        g_leak: float = 0.3,
        g_hcn: float = 0.032,
        g_katp: float = 1.2,
        g_m: float = 1.6,
        g_sk: float = 2.2,
    ):
        self.c_m = c_m  # Human specific membrane capacitance (~0.5 uF/cm^2, Eyal et al. 2016)
        self.g_na = g_na
        self.g_k = g_k
        self.g_leak = g_leak
        self.g_hcn = g_hcn
        self.g_katp = g_katp
        self.g_m = g_m
        self.g_sk = g_sk
        self.e_na = 50.0
        self.e_k = -68.0
        self.e_k_slow = -77.0
        self.e_leak = -71.5
        self.e_hcn = -30.0
        self.v_shift = 0.0
        self.v_mv: float = -71.5
        self.m: float = 0.0529
        self.h: float = 0.5961
        self.n: float = 0.3177
        self.r_hcn: float = 0.05
        self.m_kcnq: float = 0.0
        self.ca_soma: float = 0.05
        self.atp_level: float = 1.0
        self._above_thr: bool = False

    @staticmethod
    def _safe_exp(x: float) -> float:
        return math.exp(max(-50.0, min(50.0, x)))

    @classmethod
    def _vtrap(cls, x: float, y: float) -> float:
        if abs(x / y) < 1e-6:
            return y * (1.0 - x / (2.0 * y))
        return x / (cls._safe_exp(x / y) - 1.0)

    def step(self, i_ext: float = 0.0, dt_ms: float = 1.0, sub_dt_ms: float = 0.025) -> Dict[str, object]:
        """Integrates Na_v, K_dr, and HCN ODEs over dt_ms; returns real AP waveform peak & spike count."""
        n_steps = max(1, int(round(dt_ms / sub_dt_ms)))
        sub_dt = dt_ms / n_steps
        spikes = 0
        v_peak = self.v_mv
        v_min = self.v_mv
        for _ in range(n_steps):
            v = self.v_mv
            vs = v + self.v_shift
            # Human L2/3 shifted HH rate functions
            am = 0.1 * self._vtrap(-(vs + 40.0), 10.0)
            bm = 4.0 * self._safe_exp(-(vs + 65.0) / 18.0)
            ah = 0.07 * self._safe_exp(-(vs + 65.0) / 20.0)
            bh = 1.0 / (self._safe_exp(-(vs + 35.0) / 10.0) + 1.0)
            an = 0.01 * self._vtrap(-(vs + 55.0), 10.0)
            bn = 0.125 * self._safe_exp(-(vs + 65.0) / 80.0)

            # Human HCN (I_h) activation gate: opens on hyperpolarization, tau ~ 40ms
            r_inf = 1.0 / (1.0 + self._safe_exp((v + 78.0) / 7.0))
            self.r_hcn += ((r_inf - self.r_hcn) / 40.0) * sub_dt

            # Somatic I_M (KCNQ / Kv7) slow adaptation gate + Ca2+-activated SK (I_AHP)
            m_kcnq_inf = 1.0 / (1.0 + self._safe_exp(-(v + 35.0) / 10.0))
            self.m_kcnq += ((m_kcnq_inf - self.m_kcnq) / 100.0) * sub_dt
            ca_in = 0.04 if v >= -10.0 else 0.0
            self.ca_soma = max(0.05, self.ca_soma + (ca_in - (self.ca_soma - 0.05) / 80.0) * sub_dt)
            sk_open = (self.ca_soma * self.ca_soma) / (self.ca_soma * self.ca_soma + 0.25)

            self.m += (am * (1.0 - self.m) - bm * self.m) * sub_dt
            self.h += (ah * (1.0 - self.h) - bh * self.h) * sub_dt
            self.n += (an * (1.0 - self.n) - bn * self.n) * sub_dt

            i_na = self.g_na * (self.m ** 3) * self.h * (v - self.e_na)
            i_k = self.g_k * (self.n ** 4) * (v - self.e_k)
            i_l = self.g_leak * (v - self.e_leak)
            i_h = self.g_hcn * self.r_hcn * (v - self.e_hcn)
            i_m = self.g_m * self.m_kcnq * (v - self.e_k_slow)
            i_sk = self.g_sk * sk_open * (v - self.e_k_slow)

            # Cellular metabolism: Na+/K+-ATPase consumes ATP on Na+ influx; K_ATP opens under low ATP
            atp_use = abs(i_na) * 0.000025 * sub_dt
            atp_regen = 0.012 * (1.0 - self.atp_level) * sub_dt
            self.atp_level = max(0.0, min(1.0, self.atp_level - atp_use + atp_regen))
            open_katp = max(0.0, (0.45 - self.atp_level) / 0.45)
            i_katp = self.g_katp * open_katp * (v - self.e_k_slow)

            dv = (i_ext - i_na - i_k - i_l - i_h - i_katp - i_m - i_sk) / self.c_m
            self.v_mv = max(-110.0, min(60.0, v + dv * sub_dt))
            if self.v_mv > v_peak:
                v_peak = self.v_mv
            if self.v_mv < v_min:
                v_min = self.v_mv
            if self.v_mv >= 0.0 and not self._above_thr:
                self._above_thr = True
                spikes += 1
            elif self.v_mv < -20.0:
                self._above_thr = False

        return {
            "v_mv": round(self.v_mv, 3),
            "v_peak": round(v_peak, 3),
            "v_min": round(v_min, 3),
            "spikes": spikes,
            "r_hcn": round(self.r_hcn, 4),
            "m_kcnq": round(self.m_kcnq, 4),
            "ca_soma": round(self.ca_soma, 4),
            "atp_level": round(self.atp_level, 4),
        }


class ConductanceDendrite:
    """Conductance-based dendrite with AMPA, NMDA (Mg2+), GABA-A shunting (-70mV), and GABA-B (-95mV)."""

    def __init__(self, v_rest: float = -70.0, c_m: float = 0.5, g_leak: float = 0.05, g_hcn: float = 0.04):
        self.v_rest = v_rest
        self.v_mv = v_rest
        self.c_m = c_m
        self.g_leak = g_leak
        self.g_hcn = g_hcn
        self._r_rest = 1.0 / (1.0 + math.exp((v_rest + 78.0) / 7.0))
        self.r_hcn: float = self._r_rest
        self.g_ampa: float = 0.0
        self.g_nmda: float = 0.0
        self.g_gaba_a: float = 0.0
        self.g_gaba_b: float = 0.0

    def step(
        self,
        ampa_in: float = 0.0,
        nmda_in: float = 0.0,
        gaba_a_in: float = 0.0,
        gaba_b_in: float = 0.0,
        dt_ms: float = 1.0,
        sub_dt_ms: float = 0.1,
    ) -> Dict[str, float]:
        n_sub = max(1, int(round(dt_ms / sub_dt_ms)))
        sub_dt = dt_ms / n_sub
        self.g_ampa += ampa_in
        self.g_nmda += nmda_in
        self.g_gaba_a += gaba_a_in
        self.g_gaba_b += gaba_b_in
        for _ in range(n_sub):
            self.g_ampa *= math.exp(-sub_dt / 2.0)
            self.g_nmda *= math.exp(-sub_dt / 60.0)
            self.g_gaba_a *= math.exp(-sub_dt / 6.0)
            self.g_gaba_b *= math.exp(-sub_dt / 150.0)
            r_inf = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, (self.v_mv + 78.0) / 7.0))))
            self.r_hcn += ((r_inf - self.r_hcn) / 45.0) * sub_dt
            i_hcn = self.g_hcn * (self.r_hcn * (-30.0 - self.v_mv) - self._r_rest * (-30.0 - self.v_rest))
            b_mg = DendriticCompartment.mg_block(self.v_mv)
            i_ampa = self.g_ampa * (0.0 - self.v_mv)
            i_nmda = self.g_nmda * b_mg * (0.0 - self.v_mv)
            i_gaba_a = self.g_gaba_a * (-70.0 - self.v_mv)
            i_gaba_b = self.g_gaba_b * (-95.0 - self.v_mv)
            i_l = self.g_leak * (self.v_rest - self.v_mv)
            dv = (i_ampa + i_nmda + i_gaba_a + i_gaba_b + i_l + i_hcn) / self.c_m
            self.v_mv = max(-100.0, min(20.0, self.v_mv + dv * sub_dt))
        return {
            "v_mv": round(self.v_mv, 3),
            "g_ampa": round(self.g_ampa, 4),
            "g_nmda": round(self.g_nmda, 4),
            "g_gaba_a": round(self.g_gaba_a, 4),
            "g_gaba_b": round(self.g_gaba_b, 4),
            "r_hcn": round(self.r_hcn, 4),
        }


class SpineCa2Plasticity:
    """Isolated dendritic spine biochemical [Ca2+] cascade: Calcineurin (LTD) vs. CaMKII (LTP)."""

    def __init__(self, initial_weight: float = 0.5, theta_d: float = 0.25, theta_p: float = 0.65):
        self.weight: float = initial_weight
        self.theta_d = theta_d
        self.theta_p = theta_p
        self.ca_um: float = 0.05
        self.camkii: float = 0.0
        self.calcineurin: float = 0.0

    def step(
        self,
        g_nmda: float,
        v_spine_mv: float,
        d_serine: float = 1.0,
        dt_ms: float = 1.0,
        lr: float = 0.02,
    ) -> Dict[str, float]:
        b_mg = DendriticCompartment.mg_block(v_spine_mv)
        ca_influx = max(0.0, g_nmda * b_mg * d_serine * (0.0 - v_spine_mv) * 0.03)
        self.ca_um = max(0.05, self.ca_um * math.exp(-dt_ms / 40.0) + ca_influx * dt_ms)

        # Shouval-Bear-Cooper biochemical [Ca2+] switch
        if self.ca_um >= self.theta_p:
            self.camkii = min(1.0, self.camkii + 0.15 * (self.ca_um - self.theta_p))
            self.calcineurin *= 0.85
            dw = lr * self.camkii
        elif self.ca_um >= self.theta_d:
            self.calcineurin = min(1.0, self.calcineurin + 0.15 * (self.ca_um - self.theta_d))
            self.camkii *= 0.85
            dw = -lr * 0.6 * self.calcineurin
        else:
            self.camkii *= math.exp(-dt_ms / 100.0)
            self.calcineurin *= math.exp(-dt_ms / 100.0)
            dw = 0.0

        self.weight = max(0.05, min(2.0, self.weight + dw))
        return {
            "ca_um": round(self.ca_um, 4),
            "camkii": round(self.camkii, 4),
            "calcineurin": round(self.calcineurin, 4),
            "weight": round(self.weight, 4),
        }


class TripartiteAstrocyte:
    """Human cortical astrocyte wrapping synapses: slow Ca2+ wave, glutamate clearance, and D-serine LTP gating."""

    def __init__(self, tau_ca_ms: float = 2000.0):
        self.tau_ca_ms = tau_ca_ms
        self.ca_wave: float = 0.0
        self.d_serine: float = 0.25
        self.cleared_glu: float = 0.0

    def step(self, synaptic_glu: float, dt_ms: float = 10.0) -> Dict[str, float]:
        # Perisynaptic glutamate uptake prevents excitotoxicity; drives slow astroglial Ca2+ wave
        clearance = min(synaptic_glu, 0.8 * synaptic_glu + 0.05)
        self.cleared_glu = clearance
        self.ca_wave = min(1.0, self.ca_wave * math.exp(-dt_ms / self.tau_ca_ms) + 0.12 * synaptic_glu)
        # Astroglial Ca2+ wave releases D-serine co-agonist required for NMDA LTP
        self.d_serine = max(0.15, min(1.0, 0.20 + 0.80 * self.ca_wave))
        return {
            "ca_wave": round(self.ca_wave, 4),
            "d_serine": round(self.d_serine, 4),
            "cleared_glu": round(self.cleared_glu, 4),
        }


class HumanPyramidalNeuron:
    """Unified human L2/3-L5 pyramidal neuron:
    - Branched basal ConductanceDendrite subunits (AMPA, Mg2+-gated NMDA, GABA-A/B)
    - Apical ConductanceDendrite + Gidon et al. (2020) dCaAP nexus + Larkum BAC coincidence
    - HodgkinHuxleyHumanSoma (Cm=0.5, Na_v, K_dr, HCN Ih)
    - Persistent continuous-time state + sparse BTSP eligibility traces
    - Spine [Ca2+] CaMKII/Calcineurin plasticity + TripartiteAstrocyte D-serine + Turrigiano scaling
    """

    def __init__(
        self,
        input_dim: int,
        n_branches: int = 4,
        dcaap_enabled: bool = True,
        tau_elig_ms: float = 120.0,
    ):
        self.input_dim = input_dim
        self.n_branches = max(1, n_branches)
        self.dcaap_enabled = dcaap_enabled
        self.tau_elig_ms = tau_elig_ms

        self.soma = HodgkinHuxleyHumanSoma(c_m=0.5)
        self.basal_branches: List[ConductanceDendrite] = [
            ConductanceDendrite() for _ in range(self.n_branches)
        ]
        self.apical = ConductanceDendrite()
        self.astrocyte = TripartiteAstrocyte()

        self.weights: List[float] = [0.0] * input_dim
        self.branch_weights: List[Dict[int, float]] = [{} for _ in range(self.n_branches)]
        self.apical_weights: List[float] = [0.0] * input_dim
        self.ca_traces: List[float] = [0.05] * input_dim
        self.eligibility: Dict[int, float] = {}
        self.early_tags: Dict[int, float] = {}
        self._prev_ctx: Dict[int, float] = {}
        self.branch_shunted: List[bool] = [False] * self.n_branches
        self.ais_offset_mv: float = 0.0
        self.firing_rate_ema: float = 0.15
        self.bap_trace: float = 0.0
        self.plateau_mv: float = -70.0
        self.frozen: bool = False

    def reset_state(self) -> None:
        """Reset transient membrane/conductance/eligibility state for a new temporal episode."""
        self.soma = HodgkinHuxleyHumanSoma(c_m=0.5)
        for b in self.basal_branches:
            b.v_mv = b.v_rest
            b.g_ampa = 0.0
            b.g_nmda = 0.0
            b.g_gaba_a = 0.0
            b.g_gaba_b = 0.0
        self.apical.v_mv = self.apical.v_rest
        self.apical.g_ampa = 0.0
        self.apical.g_nmda = 0.0
        self.apical.g_gaba_a = 0.0
        self.apical.g_gaba_b = 0.0
        self.eligibility.clear()
        self.early_tags.clear()
        self._prev_ctx.clear()
        self.bap_trace = 0.0
        self.plateau_mv = -70.0

    def _dcaap_nexus(self, v_mv: float) -> float:
        """Gidon et al. (2020) non-monotonic human L2/3 dendritic Ca2+ spike."""
        if not self.dcaap_enabled or v_mv < -52.0:
            return 0.0
        if v_mv <= -42.0:
            return 1.2 * (v_mv + 52.0) / 10.0
        diff = v_mv - (-42.0)
        return 1.2 * math.exp(-(diff * diff) / (2.0 * 7.0 * 7.0))

    def _integrate_branches(
        self,
        nz_x: List[tuple],
        weights: Optional[List[float]] = None,
        apical_in: float = 0.0,
        gaba_a_shunt: float = 0.0,
        gaba_b_inh: float = 0.0,
        pv_bias: float = 0.0,
        dt_ms: float = 4.0,
        reset_compartments: bool = False,
    ) -> Dict[str, float]:
        w = self.weights if weights is None else weights
        nb = self.n_branches
        branch_sums = [0.0] * nb
        for i, val in nz_x:
            branch_sums[i % nb] += val * w[i]

        total_branch_depol = 0.0
        total_nmda = 0.0
        max_branch_v = -100.0
        neg_inh = pv_bias
        for b_idx, b in enumerate(self.basal_branches):
            if reset_compartments:
                b.v_mv = b.v_rest
                b.g_ampa = 0.0
                b.g_nmda = 0.0
                b.g_gaba_a = 0.0
                b.g_gaba_b = 0.0
            s_b = branch_sums[b_idx]
            if s_b < 0.0:
                neg_inh += -s_b
            exc_b = 0.0 if self.branch_shunted[b_idx] else max(0.0, s_b)
            shunt_b = gaba_a_shunt + (1.5 if self.branch_shunted[b_idx] else 0.0)
            res_b = b.step(
                ampa_in=0.08 * exc_b,
                nmda_in=0.06 * exc_b,
                gaba_a_in=shunt_b,
                gaba_b_in=gaba_b_inh,
                dt_ms=dt_ms,
            )
            total_branch_depol += max(0.0, res_b["v_mv"] - b.v_rest)
            total_nmda += res_b["g_nmda"]
            if res_b["v_mv"] > max_branch_v:
                max_branch_v = res_b["v_mv"]

        # Proximal GABA-A/PV+ subtraction acts on the combined dendritic drive
        net_depol = max(0.0, total_branch_depol - 2.0 * neg_inh)

        if reset_compartments:
            self.apical.v_mv = self.apical.v_rest
            self.apical.g_ampa = 0.0
            self.apical.g_nmda = 0.0
            self.apical.g_gaba_a = 0.0
            self.apical.g_gaba_b = 0.0

        # Apical tuft integrates top-down context + recurrent bAP + dendritic drive
        ap_drive = max(0.0, apical_in) + 0.025 * net_depol
        ap_res = self.apical.step(
            ampa_in=0.06 * ap_drive,
            nmda_in=0.08 * ap_drive,
            gaba_a_in=gaba_a_shunt * 0.5,
            gaba_b_in=gaba_b_inh,
            dt_ms=dt_ms,
        )
        dcaap = self._dcaap_nexus(self.apical.v_mv) if apical_in > 0.0 else 0.0
        bac = min(1.0, max(0.0, (self.apical.v_mv + 60.0) / 25.0) * self.bap_trace)
        mean_v_dend = -70.0 + (net_depol / nb) + 3.5 * dcaap + 6.0 * bac
        self.plateau_mv = mean_v_dend
        i_soma = max(0.0, (mean_v_dend + 65.0 - self.ais_offset_mv) * 0.45)
        soma_res = self.soma.step(i_ext=i_soma, dt_ms=min(2.0, dt_ms))
        if soma_res["spikes"] > 0:
            self.bap_trace = 1.0
        else:
            self.bap_trace *= math.exp(-dt_ms / 25.0)

        return {
            "v_dend": mean_v_dend,
            "max_branch_v": max_branch_v,
            "v_apical": ap_res["v_mv"],
            "g_nmda": total_nmda / nb,
            "dcaap": dcaap,
            "bac": bac,
            "v_soma": soma_res["v_mv"],
            "spikes": soma_res["spikes"],
        }

    def step_temporal(
        self,
        x: List[float],
        apical_in: float = 0.0,
        plateau_teacher: float = 0.0,
        gaba_a_shunt: float = 0.0,
        gaba_b_inh: float = 0.0,
        dt_ms: float = 15.0,
    ) -> Dict[str, float]:
        """Continuous-time step: preserves NMDA/HCN/BAC state & BTSP eligibility traces across time."""
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        decay = math.exp(-dt_ms / self.tau_elig_ms)
        dead = []
        for idx in self.eligibility:
            self.eligibility[idx] *= decay
            if self.eligibility[idx] < 1e-4:
                dead.append(idx)
        for idx in dead:
            del self.eligibility[idx]

        for idx, val in nz_x:
            if val > 0.0:
                self.eligibility[idx] = min(2.0, self.eligibility.get(idx, 0.0) + val)

        glu = sum(abs(val) for _, val in nz_x) * 0.15
        astro_res = self.astrocyte.step(synaptic_glu=glu, dt_ms=dt_ms)
        d_ser = astro_res["d_serine"]

        res = self._integrate_branches(
            nz_x,
            apical_in=apical_in + plateau_teacher,
            gaba_a_shunt=gaba_a_shunt,
            gaba_b_inh=gaba_b_inh,
            dt_ms=dt_ms,
            reset_compartments=False,
        )

        # BTSP: when dendritic plateau (teacher or BAC coincidence) fires, bind eligible past synapses
        if not self.frozen and (plateau_teacher > 0.0 or res["bac"] > 0.35):
            strength = max(plateau_teacher, res["bac"]) * 0.20 * d_ser
            for idx, elig in self.eligibility.items():
                self.weights[idx] = min(2.0, self.weights[idx] + strength * elig)
            self._turrigiano_normalize()

        res["d_serine"] = d_ser
        return res

    def _turrigiano_normalize(self) -> None:
        n2 = math.sqrt(sum(wi * wi for wi in self.weights))
        if n2 > 1e-9:
            inv = 1.0 / n2
            self.weights = [wi * inv for wi in self.weights]

    def prune_spines(self, min_abs_w: float = 0.01) -> int:
        """Structural plasticity: prunes weak/silent dendritic spines to maintain sparse wiring."""
        pruned = 0
        for i, w in enumerate(self.weights):
            if w != 0.0 and abs(w) < min_abs_w:
                self.weights[i] = 0.0
                self.ca_traces[i] = 0.05
                pruned += 1
        self._turrigiano_normalize()
        return pruned

    def active_spine_count(self) -> int:
        return sum(1 for w in self.weights if w != 0.0)

    def shunt_branch(self, branch_idx: int, shunted: bool = True) -> None:
        """SST+ interneuron branch-specific GABA-A shunting inhibition."""
        if 0 <= branch_idx < self.n_branches:
            self.branch_shunted[branch_idx] = shunted

    def adapt_ais(self, fired: bool, target_rate: float = 0.15, lr: float = 0.25) -> float:
        """Axon Initial Segment homeostatic threshold adaptation."""
        self.firing_rate_ema = 0.90 * self.firing_rate_ema + 0.10 * (1.0 if fired else 0.0)
        self.ais_offset_mv = max(-6.0, min(6.0, self.ais_offset_mv + lr * (self.firing_rate_ema - target_rate)))
        return self.ais_offset_mv

    def tag_synapses(self, x: List[float], strength: float = 0.5) -> None:
        """Frey & Morris (1997) early-LTP synaptic tagging for later dopamine/novelty capture."""
        for i, val in enumerate(x):
            if val > 0.0:
                self.early_tags[i] = min(2.0, self.early_tags.get(i, 0.0) + val * strength)

    def apply_dopamine(self, reward: float, lr: float = 0.15) -> int:
        """3-factor reward plasticity + Synaptic Tagging & Capture (STC)."""
        if self.frozen or (not self.eligibility and not self.early_tags):
            return 0
        updated = 0
        for idx, elig in self.eligibility.items():
            self.weights[idx] = max(-0.5, min(2.0, self.weights[idx] + lr * reward * elig))
            updated += 1
        if reward > 0.0 and self.early_tags:
            for idx, tag in self.early_tags.items():
                self.weights[idx] = min(2.0, self.weights[idx] + lr * reward * tag)
                updated += 1
            self.early_tags.clear()
        self._turrigiano_normalize()
        return updated

    def _eval_clustered_branches(self, nz_x: List[tuple], dt_ms: float = 4.0) -> Dict[str, object]:
        """Evaluates independent co-active dendritic branches + apical dCaAP nexus."""
        branch_v: List[float] = []
        branch_nmda: List[float] = []
        for b_idx, b in enumerate(self.basal_branches):
            b.v_mv = b.v_rest
            b.g_ampa = 0.0
            b.g_nmda = 0.0
            b.g_gaba_a = 0.0
            b.g_gaba_b = 0.0
            bw = self.branch_weights[b_idx]
            s_b = sum(val * bw.get(i, 0.0) for i, val in nz_x)
            exc_b = 0.0 if self.branch_shunted[b_idx] else max(0.0, s_b)
            inh_b = (1.5 if self.branch_shunted[b_idx] else 0.0) + max(0.0, -s_b)
            res_b = b.step(ampa_in=0.14 * exc_b, nmda_in=0.12 * exc_b, gaba_a_in=inh_b, dt_ms=dt_ms)
            branch_v.append(res_b["v_mv"])
            branch_nmda.append(res_b["g_nmda"])

        # Each branch fires a local NMDA spike above the Mg2+ unblock knee (-52 mV)
        branch_spikes = [max(0.0, v - (-52.0)) for v in branch_v]
        total_drive = sum(branch_spikes)
        # Map total dendritic drive into apical nexus (-70 to -15 mV) for Gidon dCaAP gating
        v_nexus = max(-70.0, min(-15.0, -70.0 + total_drive * 1.35))
        dcaap = self._dcaap_nexus(v_nexus) if self.dcaap_enabled else max(0.0, (v_nexus + 62.0) / 10.0)
        return {
            "branch_v": branch_v,
            "branch_nmda": branch_nmda,
            "branch_spikes": branch_spikes,
            "v_nexus": v_nexus,
            "dcaap": dcaap,
            "fired": (dcaap >= 0.45) if self.dcaap_enabled else (total_drive >= 13.0),
        }

    def learn_branched(self, x: List[float], target_active: bool, lr: float = 0.25) -> Dict[str, object]:
        """Branch-local NMDA clustering: co-active inputs cluster onto a winning branch; dCaAP gates conflict."""
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        ev = self._eval_clustered_branches(nz_x)
        branch_v = ev["branch_v"]
        if target_active and not ev["fired"] and nz_x:
            # Recruit an unused branch if no active branch matches strongly, else refine best branch
            unused = [b for b in range(self.n_branches) if not self.branch_weights[b]]
            best_b = max(range(self.n_branches), key=lambda b: branch_v[b])
            if unused and branch_v[best_b] < -60.0:
                winner_b = unused[0]
            else:
                winner_b = best_b
            bw = self.branch_weights[winner_b]
            for i, val in nz_x:
                bw[i] = min(2.0, bw.get(i, 0.0) + lr * val)
            # Inhibit competing branches slightly on this pattern for clean branch specialization
            for b in range(self.n_branches):
                if b != winner_b and self.branch_weights[b]:
                    for i, val in nz_x:
                        if i in self.branch_weights[b]:
                            self.branch_weights[b][i] = max(-0.5, self.branch_weights[b][i] - 0.05 * val)
            n2 = math.sqrt(sum(v * v for v in bw.values()))
            if n2 > 1e-9:
                for i in bw:
                    bw[i] = (bw[i] / n2) * 1.6
        elif not target_active and ev["fired"] and nz_x:
            # False somatic spike -> Calcineurin LTD on active branches
            for b in range(self.n_branches):
                if ev["branch_spikes"][b] > 0.0:
                    bw = self.branch_weights[b]
                    for i, val in nz_x:
                        bw[i] = max(-1.0, bw.get(i, 0.0) - lr * 0.5 * val)
        return ev

    def predict_branched(self, x: List[float]) -> Dict[str, object]:
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        return self._eval_clustered_branches(nz_x)

    def step_predictive(
        self,
        x: List[float],
        basal_target: Optional[float] = None,
        dt_ms: float = 15.0,
        lr_apical: float = 0.25,
    ) -> Dict[str, float]:
        """Self-supervised apical-basal predictive coding step (zero external class labels)."""
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        apical_pred = max(0.0, min(1.5, sum(c * self.apical_weights[j] for j, c in self._prev_ctx.items())))
        res = self._integrate_branches(nz_x, apical_in=apical_pred, dt_ms=dt_ms, reset_compartments=False)
        basal_reality = max(0.0, min(1.5, (res["v_dend"] + 70.0) / 4.0)) if basal_target is None else basal_target
        pred_error = basal_reality - apical_pred

        if not self.frozen and self._prev_ctx:
            for j, c in self._prev_ctx.items():
                self.apical_weights[j] = max(-1.0, min(2.0, self.apical_weights[j] + lr_apical * pred_error * c))

        decay = math.exp(-dt_ms / self.tau_elig_ms) * 0.5
        dead = []
        for j in self._prev_ctx:
            self._prev_ctx[j] *= decay
            if self._prev_ctx[j] < 1e-4:
                dead.append(j)
        for j in dead:
            del self._prev_ctx[j]
        nv = math.sqrt(sum(v * v for _, v in nz_x)) or 1.0
        for i, val in nz_x:
            self._prev_ctx[i] = self._prev_ctx.get(i, 0.0) + (val / nv)

        return {
            "basal": basal_reality,
            "apical_pred": apical_pred,
            "pred_error": pred_error,
            "surprise": abs(pred_error),
            "v_dend": res["v_dend"],
        }


class BiophysicalHumanCorticalLayer:
    """Cortical layer tiled from N unified HumanPyramidalNeuron cells + PV+ lateral inhibition + presynaptic depression."""

    def __init__(self, num_neurons: int = 0, input_dim: int = 64, pv_alpha: float = 0.5, syn_depression: Optional[float] = None, n_branches: int = 4):
        self.num_neurons = num_neurons
        self.input_dim = input_dim
        self.pv_alpha = pv_alpha
        self.n_branches = n_branches
        self.syn_depression = (1.0 if input_dim >= 512 else 0.0) if syn_depression is None else syn_depression
        self.neurons: List[HumanPyramidalNeuron] = [
            HumanPyramidalNeuron(input_dim=input_dim, n_branches=n_branches, dcaap_enabled=True)
            for _ in range(num_neurons)
        ]
        self.label_to_idx: Dict[object, int] = {}
        self.idx_to_label: Dict[int, object] = {}
        self._syn_rate: List[float] = [0.0] * input_dim
        self._syn_seen: int = 0
        self._cache_dirty: bool = True
        self._cached_gains: List[float] = []
        self._cached_adj: List[List[float]] = []
        self._cached_g_dot_adj: List[float] = []
        self._obs_v_ema: Optional[float] = None
        self._seq_ctx: Dict[int, float] = {}

    @property
    def weights(self) -> List[List[float]]:
        return [n.weights for n in self.neurons]

    @property
    def frozen(self) -> List[bool]:
        return [n.frozen for n in self.neurons]

    def _dendritic_drive(self, idx: int, nz_x: List[tuple], gaba_a_shunt: float = 0.0) -> Dict[str, float]:
        return self.neurons[idx]._integrate_branches(
            nz_x, gaba_a_shunt=gaba_a_shunt, dt_ms=4.0, reset_compartments=True
        )

    def _rebuild_pv_cache(self) -> None:
        if not self._cache_dirty:
            return
        dim = self.input_dim
        if self.syn_depression > 0.0 and self._syn_seen > 0:
            gains = [
                1.0 / (1.0 + self.syn_depression * 50.0 * (self._syn_rate[i] / self._syn_seen))
                for i in range(dim)
            ]
        else:
            gains = [1.0] * dim

        def _norm_vec(vec: List[float]) -> List[float]:
            n2 = math.sqrt(sum(v * v for v in vec))
            return [v / n2 for v in vec] if n2 > 1e-12 else vec

        dep_w = [
            _norm_vec([w[i] * gains[i] for i in range(dim)]) if any(w) else []
            for w in self.weights
        ]
        valid = [w for w in dep_w if w]
        if self.pv_alpha > 0.0 and len(valid) >= 2:
            g_cent = [sum(w[i] for w in valid) / len(valid) for i in range(dim)]
            adj = [_norm_vec([w[i] - self.pv_alpha * g_cent[i] for i in range(dim)]) if w else [] for w in dep_w]
            g_dot = [sum(g_cent[i] * w[i] for i in range(dim)) if w else 0.0 for w in adj]
        else:
            adj = dep_w
            g_dot = [0.0] * self.num_neurons
        self._cached_gains = gains
        self._cached_adj = adj
        self._cached_g_dot_adj = g_dot
        self._cache_dirty = False

    def train_step(self, x: List[float], target_idx: int) -> Dict[str, object]:
        self._cache_dirty = True
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        if self.syn_depression > 0.0:
            self._syn_seen += 1
            for i, val in nz_x:
                self._syn_rate[i] += abs(val)
        # 1. Astrocyte senses presynaptic glutamate spillover & releases D-serine
        glu_level = sum(abs(val) for _, val in nz_x) * 0.15
        astro_res = self.neurons[target_idx].astrocyte.step(synaptic_glu=glu_level, dt_ms=20.0)
        d_ser = astro_res["d_serine"]

        # 2. Evaluate all HumanPyramidalNeuron columns
        drives = [self._dendritic_drive(k, nz_x) for k in range(self.num_neurons)]
        pred = max(range(self.num_neurons), key=lambda k: drives[k]["v_dend"])

        # 3. Target neuron receives coincident teacher depolarization -> high spine [Ca2+] -> CaMKII LTP
        t_neuron = self.neurons[target_idx]
        if not t_neuron.frozen:
            t_drive = drives[target_idx]
            v_spine_ltp = max(-20.0, t_drive["v_dend"] + 45.0)
            b_mg = DendriticCompartment.mg_block(v_spine_ltp)
            w_t = t_neuron.weights
            ca_t = t_neuron.ca_traces
            for i, val in nz_x:
                ca_influx = max(0.0, (0.60 + t_drive["g_nmda"]) * b_mg * d_ser * val * 0.80)
                ca_t[i] = max(0.05, ca_t[i] * 0.85 + ca_influx)
                if ca_t[i] >= 0.08:
                    w_t[i] = min(2.0, w_t[i] + 0.15 * val * d_ser)
            t_neuron._turrigiano_normalize()

        # 4. False-firing plastic winner receives GABA-A shunting inhibition -> moderate [Ca2+] -> Calcineurin LTD
        p_neuron = self.neurons[pred]
        if pred != target_idx and not p_neuron.frozen:
            self._dendritic_drive(pred, nz_x, gaba_a_shunt=0.35)
            w_p = p_neuron.weights
            for i, val in nz_x:
                w_p[i] = max(-0.5, w_p[i] - 0.04 * val)

        return {"pred": pred, "target": target_idx, "d_serine": d_ser}

    def grow_neuron(self, label: Optional[object] = None) -> int:
        """Neurogenesis: dynamically spawns a new HumanPyramidalNeuron on demand."""
        idx = len(self.neurons)
        self.neurons.append(
            HumanPyramidalNeuron(input_dim=self.input_dim, n_branches=self.n_branches, dcaap_enabled=True)
        )
        self.num_neurons = len(self.neurons)
        if label is not None:
            self.label_to_idx[label] = idx
            self.idx_to_label[idx] = label
        self._cache_dirty = True
        return idx

    def train_open_world(self, x: List[float], label: object) -> Dict[str, object]:
        """Open-world continual training starting from 0 neurons; grows new neurons on novel labels."""
        ach_novelty = 0.0
        if label not in self.label_to_idx:
            ach_novelty = 1.0
            self.grow_neuron(label=label)
        target_idx = self.label_to_idx[label]
        res = self.train_step(x, target_idx=target_idx)
        res["ach_novelty"] = ach_novelty
        res["num_neurons"] = self.num_neurons
        return res

    def predict_label(self, x: List[float]) -> object:
        idx = self.predict(x)
        return self.idx_to_label.get(idx, idx)

    def observe_open_world(self, x: List[float], novelty_mv: float = -67.4, max_neurons: int = 64) -> Dict[str, object]:
        """Zero-label open-world neurogenesis: starts from 0 neurons and spawns new columns on ACh novelty."""
        self._cache_dirty = True
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        if not nz_x:
            return {"winner": 0, "neurogenesis": False, "ach_novelty": 0.0, "num_neurons": self.num_neurons}
        if self.syn_depression > 0.0:
            self._syn_seen += 1
            for i, val in nz_x:
                self._syn_rate[i] += abs(val)

        nv = math.sqrt(sum(v * v for _, v in nz_x)) or 1.0
        nz_norm = [(i, v / nv) for i, v in nz_x]
        drives = {k: self._dendritic_drive(k, nz_norm) for k in range(self.num_neurons)}
        best_k = max(drives, key=lambda k: drives[k]["v_dend"]) if drives else -1
        best_v = drives[best_k]["v_dend"] if best_k >= 0 else -70.0
        if best_k >= 0:
            self._obs_v_ema = best_v if self._obs_v_ema is None else (0.90 * self._obs_v_ema + 0.10 * best_v)
            thresh = max(novelty_mv, self._obs_v_ema - 0.05)
        else:
            thresh = novelty_mv

        neurogenesis = False
        ach_novelty = 0.0
        if self.num_neurons == 0 or (best_v < thresh and self.num_neurons < max_neurons):
            winner = self.grow_neuron()
            neurogenesis = True
            ach_novelty = 1.0
            t_drive = self._dendritic_drive(winner, nz_norm)
        else:
            winner = best_k
            t_drive = drives[winner]

        glu_level = sum(abs(val) for _, val in nz_norm) * 0.15
        d_ser = self.neurons[winner].astrocyte.step(synaptic_glu=glu_level, dt_ms=20.0)["d_serine"]
        w_n = self.neurons[winner]
        if not w_n.frozen:
            b_mg = DendriticCompartment.mg_block(max(-20.0, t_drive["v_dend"] + 45.0))
            w_t = w_n.weights
            ca_t = w_n.ca_traces
            lr_scale = 1.0 + 0.5 * ach_novelty
            for i, val in nz_norm:
                ca_influx = max(0.0, (0.60 + t_drive["g_nmda"]) * b_mg * d_ser * val * 0.80)
                ca_t[i] = max(0.05, ca_t[i] * 0.85 + ca_influx)
                if neurogenesis or ca_t[i] >= 0.06:
                    w_t[i] = min(2.0, w_t[i] + 0.15 * lr_scale * val * d_ser)
            w_n._turrigiano_normalize()

        return {
            "winner": winner,
            "neurogenesis": neurogenesis,
            "ach_novelty": ach_novelty,
            "num_neurons": self.num_neurons,
        }

    def prune_layer_spines(self, min_abs_w: float = 0.01) -> Dict[str, int]:
        """Prunes weak dendritic spines across all neurons in the layer."""
        pruned = sum(n.prune_spines(min_abs_w=min_abs_w) for n in self.neurons)
        active = sum(n.active_spine_count() for n in self.neurons)
        self._cache_dirty = True
        return {"pruned": pruned, "active_spines": active}

    def consolidate_column(self, idx: int) -> None:
        self.neurons[idx].frozen = True
        self._cache_dirty = True

    def sleep_consolidate(self, min_abs_w: float = 0.01) -> Dict[str, int]:
        """Offline sleep homeostasis (SHY): prunes weak spines, replays active engrams, and freezes stable columns."""
        prune_res = self.prune_layer_spines(min_abs_w=min_abs_w)
        consolidated = 0
        for k, n in enumerate(self.neurons):
            if any(n.weights) and not n.frozen:
                nz_self = [(i, w) for i, w in enumerate(n.weights) if w != 0.0]
                n._integrate_branches(nz_self, apical_in=0.2, dt_ms=4.0, reset_compartments=True)
                n.eligibility.clear()
                n.early_tags.clear()
                n.frozen = True
                consolidated += 1
        self._cache_dirty = True
        return {"consolidated": consolidated, "pruned": prune_res["pruned"], "active_spines": prune_res["active_spines"]}

    def rollout_sequence(self, seed_x: List[float], steps: int = 4, m_adaptation: float = 0.35) -> List[int]:
        """Closed-loop multi-step rollout using learned apical predictions + M-current (KCNQ) adaptation."""
        active_cols = [k for k in range(self.num_neurons) if any(self.neurons[k].weights)]
        if not active_cols:
            return []
        nz_seed = [(i, val) for i, val in enumerate(seed_x) if val != 0.0]
        nv = math.sqrt(sum(v * v for _, v in nz_seed)) or 1.0
        ctx = {i: val / nv for i, val in nz_seed}
        m_current = {k: 0.0 for k in active_cols}
        seq: List[int] = []
        for _ in range(steps):
            best_k = max(
                active_cols,
                key=lambda k: sum(c * self.neurons[k].apical_weights[j] for j, c in ctx.items()) - m_current[k],
            )
            seq.append(best_k)
            for k in active_cols:
                m_current[k] *= 0.5
            m_current[best_k] += m_adaptation
            w_best = self.neurons[best_k].weights
            ctx = {i: w for i, w in enumerate(w_best) if w != 0.0}
        return seq

    def observe_step(self, x: List[float], novelty_mv: float = -67.4) -> Dict[str, object]:
        """Label-free self-organization: recruits unused columns on novel inputs or refines winner via CaMKII + PV+ LTD."""
        self._cache_dirty = True
        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        if not nz_x:
            return {"winner": 0, "recruited": False}
        if self.syn_depression > 0.0:
            self._syn_seen += 1
            for i, val in nz_x:
                self._syn_rate[i] += abs(val)

        nv = math.sqrt(sum(v * v for _, v in nz_x)) or 1.0
        nz_norm = [(i, v / nv) for i, v in nz_x]
        active_cols = [k for k in range(self.num_neurons) if any(self.neurons[k].weights)]
        unused_cols = [k for k in range(self.num_neurons) if not any(self.neurons[k].weights)]

        drives = {k: self._dendritic_drive(k, nz_norm) for k in active_cols}
        best_k = max(active_cols, key=lambda k: drives[k]["v_dend"]) if active_cols else 0
        best_v = drives[best_k]["v_dend"] if active_cols else -70.0
        if active_cols:
            self._obs_v_ema = best_v if self._obs_v_ema is None else (0.90 * self._obs_v_ema + 0.10 * best_v)
            thresh = max(novelty_mv, self._obs_v_ema - 0.05)
        else:
            thresh = novelty_mv
        recruited = False
        if unused_cols and (not active_cols or best_v < thresh):
            winner = unused_cols[0]
            recruited = True
            t_drive = self._dendritic_drive(winner, nz_norm)
        else:
            winner = best_k
            t_drive = drives[winner]

        glu_level = sum(abs(val) for _, val in nz_norm) * 0.15
        d_ser = self.neurons[winner].astrocyte.step(synaptic_glu=glu_level, dt_ms=20.0)["d_serine"]
        w_n = self.neurons[winner]
        if not w_n.frozen:
            b_mg = DendriticCompartment.mg_block(max(-20.0, t_drive["v_dend"] + 45.0))
            w_t = w_n.weights
            ca_t = w_n.ca_traces
            for i, val in nz_norm:
                ca_influx = max(0.0, (0.60 + t_drive["g_nmda"]) * b_mg * d_ser * val * 0.80)
                ca_t[i] = max(0.05, ca_t[i] * 0.85 + ca_influx)
                if recruited or ca_t[i] >= 0.06:
                    w_t[i] = min(2.0, w_t[i] + 0.15 * val * d_ser)
            w_n._turrigiano_normalize()

        return {"winner": winner, "recruited": recruited, "v_dend": t_drive["v_dend"]}

    def encode(self, x: List[float], top_k: int = 8) -> List[float]:
        """Sparse k-WTA population code from HumanPyramidalNeuron dendritic depolarizations."""
        self._rebuild_pv_cache()
        gains = self._cached_gains
        nz_raw = [(i, x[i] * gains[i]) for i in range(self.input_dim) if x[i] != 0.0]
        nv = math.sqrt(sum(v * v for _, v in nz_raw)) or 1.0
        nz_dep = [(i, v / nv) for i, v in nz_raw]
        scores = []
        for k in range(self.num_neurons):
            wk = self._cached_adj[k]
            if not wk:
                continue
            res = self.neurons[k]._integrate_branches(
                nz_dep,
                weights=wk,
                pv_bias=self.pv_alpha * self._cached_g_dot_adj[k],
                dt_ms=4.0,
                reset_compartments=True,
            )
            depol = max(0.0, res["v_dend"] + 70.0)
            if depol > 0.0:
                scores.append((depol, k))
        scores.sort(reverse=True)
        out = [0.0] * self.num_neurons
        for depol, k in scores[:top_k]:
            out[k] = depol
        n2 = math.sqrt(sum(v * v for v in out))
        if n2 > 1e-9:
            inv = 1.0 / n2
            out = [v * inv for v in out]
        return out

    def reset_temporal(self) -> None:
        self._seq_ctx.clear()
        for n in self.neurons:
            n.reset_state()

    def observe_sequence_step(
        self,
        x: List[float],
        novelty_mv: float = -67.4,
        dt_ms: float = 15.0,
        lr_apical: float = 0.25,
    ) -> Dict[str, object]:
        """Self-supervised temporal sequence learning: discovers states + learns next-step apical predictions."""
        obs = self.observe_step(x, novelty_mv=novelty_mv)
        winner = int(obs["winner"])

        active_cols = [k for k in range(self.num_neurons) if any(self.neurons[k].weights)]
        ap_preds: Dict[int, float] = {}
        for k in active_cols:
            n = self.neurons[k]
            ap_p = max(0.0, min(1.5, sum(c * n.apical_weights[j] for j, c in self._seq_ctx.items())))
            ap_preds[k] = ap_p
            if not n.frozen and self._seq_ctx:
                target_k = 1.0 if k == winner else 0.0
                err = target_k - ap_p
                for j, c in self._seq_ctx.items():
                    n.apical_weights[j] = max(-1.0, min(2.0, n.apical_weights[j] + lr_apical * err * c))

        winner_pred = ap_preds.get(winner, 0.0)
        surprise = max(0.0, 1.0 - winner_pred) if self._seq_ctx else 0.0

        nz_x = [(i, val) for i, val in enumerate(x) if val != 0.0]
        nv = math.sqrt(sum(v * v for _, v in nz_x)) or 1.0
        self._seq_ctx = {i: val / nv for i, val in nz_x}
        next_pred = self.predict_next()
        return {
            "winner": winner,
            "recruited": obs["recruited"],
            "apical_pred_of_winner": winner_pred,
            "surprise": surprise,
            "predicted_next_col": next_pred,
        }

    def predict_next(self) -> int:
        """Predicts which column will fire next based purely on current apical context (no labels)."""
        active_cols = [k for k in range(self.num_neurons) if any(self.neurons[k].weights)]
        if not active_cols or not self._seq_ctx:
            return 0
        return max(
            active_cols,
            key=lambda k: sum(c * self.neurons[k].apical_weights[j] for j, c in self._seq_ctx.items()),
        )

    def predict(self, x: List[float]) -> int:
        return int(self.predict_with_confidence(x)["pred_idx"])

    def predict_with_confidence(self, x: List[float], min_depol_mv: float = 0.8, min_margin_mv: float = 0.08) -> Dict[str, object]:
        """Predicts winning neuron with dendritic depolarization & margin confidence (OOD abstention)."""
        self._rebuild_pv_cache()
        gains = self._cached_gains
        nz_raw = [(i, x[i] * gains[i]) for i in range(self.input_dim) if x[i] != 0.0]
        nv = math.sqrt(sum(v * v for _, v in nz_raw)) or 1.0
        nz_dep = [(i, v / nv) for i, v in nz_raw]
        scores = []
        for k in range(self.num_neurons):
            wk = self._cached_adj[k]
            if not wk:
                continue
            res = self.neurons[k]._integrate_branches(
                nz_dep,
                weights=wk,
                pv_bias=self.pv_alpha * self._cached_g_dot_adj[k],
                dt_ms=4.0,
                reset_compartments=True,
            )
            scores.append((res["v_dend"], k))
        if not scores:
            return {"pred_idx": 0, "label": None, "top_mv": -70.0, "margin_mv": 0.0, "confidence": 0.0, "abstain": True}
        scores.sort(reverse=True)
        top_v, best_k = scores[0]
        second_v = scores[1][0] if len(scores) > 1 else -70.0
        depol = max(0.0, top_v + 70.0)
        margin = max(0.0, top_v - second_v)
        abstain = (depol < min_depol_mv) or (len(scores) > 1 and margin < min_margin_mv)
        conf = min(1.0, (depol / 3.0) * (0.5 + 0.5 * min(1.0, margin / 0.5)))
        return {
            "pred_idx": best_k,
            "label": self.idx_to_label.get(best_k, best_k),
            "top_mv": round(top_v, 3),
            "margin_mv": round(margin, 3),
            "confidence": round(conf, 4),
            "abstain": abstain,
        }


class BiophysicalCorticalHierarchy:
    """Two-layer biophysical neocortical hierarchy: L4 (label-free HumanPyramidalNeuron columns) + L1 skip -> L2/3."""

    def __init__(
        self,
        input_dim: int,
        n_l4: int,
        n_classes: int,
        skip_weight: float = 1.0,
        l4_weight: float = 0.35,
        pv_alpha: float = 0.5,
        top_k: int = 8,
    ):
        self.input_dim = input_dim
        self.n_l4 = n_l4
        self.n_classes = n_classes
        self.skip_weight = skip_weight
        self.l4_weight = l4_weight
        self.top_k = top_k
        self.l4 = BiophysicalHumanCorticalLayer(num_neurons=n_l4, input_dim=input_dim, pv_alpha=pv_alpha)
        self.l23 = BiophysicalHumanCorticalLayer(
            num_neurons=n_classes,
            input_dim=input_dim + n_l4,
            pv_alpha=pv_alpha,
            syn_depression=(1.0 if input_dim >= 512 else 0.0),
        )

    def _l23_input(self, x: List[float]) -> List[float]:
        l4_code = self.l4.encode(x, top_k=self.top_k)
        return [self.skip_weight * v for v in x] + [self.l4_weight * v for v in l4_code]

    def observe_l4(self, x: List[float], novelty_mv: float = -67.4) -> Dict[str, object]:
        """Pure unsupervised L4 feature discovery (0 labels)."""
        return self.l4.observe_step(x, novelty_mv=novelty_mv)

    def train_l23(self, x: List[float], target_idx: int) -> Dict[str, object]:
        return self.l23.train_step(self._l23_input(x), target_idx=target_idx)

    def consolidate(self, target_idx: int) -> None:
        self.l23.consolidate_column(target_idx)

    def _top_down_expectation(self, x: List[float], top_m: int = 1) -> Dict[str, List[float]]:
        """Projects top L2/3 hypotheses back down to L4 and sensory space (apical feedback)."""
        l23_in = self._l23_input(x)
        self.l23._rebuild_pv_cache()
        gains = self.l23._cached_gains
        nz_raw = [(i, l23_in[i] * gains[i]) for i in range(self.l23.input_dim) if l23_in[i] != 0.0]
        nv = math.sqrt(sum(v * v for _, v in nz_raw)) or 1.0
        nz_dep = [(i, v / nv) for i, v in nz_raw]
        scores = []
        for k in range(self.l23.num_neurons):
            wk = self.l23._cached_adj[k]
            if not wk:
                continue
            res = self.l23.neurons[k]._integrate_branches(
                nz_dep,
                weights=wk,
                pv_bias=self.l23.pv_alpha * self.l23._cached_g_dot_adj[k],
                dt_ms=4.0,
                reset_compartments=True,
            )
            scores.append((max(0.0, res["v_dend"] + 70.0), k))
        scores.sort(reverse=True)
        top = scores[:top_m]
        denom = sum(s for s, _ in top) or 1.0
        td_x = [0.0] * self.input_dim
        td_l4 = [0.0] * self.n_l4
        for s, k in top:
            p = s / denom
            w_k = self.l23.neurons[k].weights
            for i in range(self.input_dim):
                if w_k[i] > 0.0:
                    td_x[i] += p * w_k[i]
            for c in range(self.n_l4):
                if w_k[self.input_dim + c] > 0.0:
                    td_l4[c] += p * w_k[self.input_dim + c]
        return {"td_x": td_x, "td_l4": td_l4}

    def reconstruct(self, x: List[float], steps: int = 2, feedback_alpha: float = 0.35) -> List[float]:
        """Closed-loop L2/3 -> L4 apical feedback fills in missing/occluded sensory features."""
        x_cur = list(x)
        for _ in range(steps):
            td = self._top_down_expectation(x_cur)
            td_x = td["td_x"]
            nx = math.sqrt(sum(v * v for v in x_cur)) or 1.0
            nt = math.sqrt(sum(v * v for v in td_x)) or 1.0
            # Fill missing/weak sensory features while preserving observed bottom-up evidence
            x_cur = [
                (1.0 - feedback_alpha) * (x[i] / nx) + feedback_alpha * (td_x[i] / nt)
                if x[i] == 0.0
                else (x[i] / nx) + 0.25 * feedback_alpha * (td_x[i] / nt)
                for i in range(self.input_dim)
            ]
        return x_cur

    def predict_bidirectional(self, x: List[float], steps: int = 2, feedback_alpha: float = 0.35) -> int:
        """Closed-loop bidirectional inference: settles bottom-up input with L2/3->L4 top-down feedback."""
        x_settled = self.reconstruct(x, steps=steps, feedback_alpha=feedback_alpha)
        return self.l23.predict(self._l23_input(x_settled))

    def predict(self, x: List[float]) -> int:
        return self.l23.predict(self._l23_input(x))
