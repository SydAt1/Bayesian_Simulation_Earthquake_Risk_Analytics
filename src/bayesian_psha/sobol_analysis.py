"""Global Variance Decomposition (Saltelli-Jansen Sobol Indices via SALib) for RQ1 / H1."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange
from SALib.analyze.sobol import analyze as salib_sobol_analyze
from SALib.sample.sobol import sample as salib_sobol_sample

from bayesian_psha.classical_psha import (
    compute_site_annual_exceedance_rates,
    discretize_zones,
    pack_zone_grids,
)
from bayesian_psha.gmm import dirichlet_alpha_for_regime, dirichlet_alpha_for_regime_expanded7
from bayesian_psha.zones import TectonicZone
from shapely.affinity import translate

SOBOL_FACTORS = ["Mc", "b_value", "lambda_rate", "Mmax", "zone_geom", "GMM_choice"]


def build_perturbed_geometry_banks(
    zones: list[TectonicZone],
    step_deg: float = 0.30,
    max_shift_deg: float = 0.30,
) -> tuple[np.ndarray, list[dict[str, np.ndarray]]]:
    """Precompute 5 shifted tectonic zone boundary grids across [-max_shift_deg, +max_shift_deg] deg N-S."""
    shifts = np.linspace(-float(max_shift_deg), float(max_shift_deg), 5, dtype=np.float64)
    banks = []
    for dy in shifts:
        shifted_zones = []
        for z in zones:
            if z.zone_id in {"MHT_W", "MHT_C", "MHT_E"}:
                spoly = translate(z.polygon, xoff=0.0, yoff=float(dy))
            else:
                spoly = z.polygon
            shifted_zones.append(
                TectonicZone(
                    zone_id=z.zone_id,
                    name=z.name,
                    regime=z.regime,
                    rake_deg=z.rake_deg,
                    dip_deg=z.dip_deg,
                    strike_deg=z.strike_deg,
                    z_tor_km=z.z_tor_km,
                    default_depth_km=z.default_depth_km,
                    max_depth_km=z.max_depth_km,
                    mmax_prior_mean=z.mmax_prior_mean,
                    mmax_prior_sd=z.mmax_prior_sd,
                    mmax_prior_min=z.mmax_prior_min,
                    mmax_prior_max=z.mmax_prior_max,
                    polygon=spoly,
                    area_km2=z.area_km2,
                )
            )
        banks.append(pack_zone_grids(discretize_zones(shifted_zones, step_deg=step_deg)))
    return shifts, banks


@njit(parallel=True, cache=True)
def _eval_sobol_batch_site(
    site_lat: float,
    site_lon: float,
    vs30: float,
    z1p0: float,
    z2p5: float,
    iml_grid: np.ndarray,
    ln_iml_grid: np.ndarray,
    lam_samples: np.ndarray,
    b_samples: np.ndarray,
    mmax_samples: np.ndarray,
    gw_samples: np.ndarray,
    geom_idx: np.ndarray,
    bank_lats: np.ndarray,
    bank_lons: np.ndarray,
    bank_w: np.ndarray,
    bank_offsets: np.ndarray,
    bank_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 475-yr & 2475-yr PGA (p_idx=0) and Sa(1.0s) (p_idx=8) across all Saltelli Sobol points."""
    n_eval = lam_samples.shape[0]
    n_iml = len(ln_iml_grid)
    pga_475 = np.empty(n_eval, dtype=np.float64)
    pga_2475 = np.empty(n_eval, dtype=np.float64)
    sa1_475 = np.empty(n_eval, dtype=np.float64)
    sa1_2475 = np.empty(n_eval, dtype=np.float64)

    t475 = np.log(1.0 / 475.0)
    t2475 = np.log(1.0 / 2475.0)

    for i in prange(n_eval):
        gb = geom_idx[i]
        # PGA (p_idx = 0)
        nu0 = compute_site_annual_exceedance_rates(
            site_lat,
            site_lon,
            vs30,
            z1p0,
            z2p5,
            0,
            ln_iml_grid,
            lam_samples[i],
            b_samples[i],
            mmax_samples[i],
            gw_samples[i],
            bank_lats[gb],
            bank_lons[gb],
            bank_w[gb],
            bank_offsets[gb],
            bank_counts[gb],
            zone_regimes,
            zone_rakes,
            zone_dips,
            zone_depths,
        )
        # Sa(1.0s) (p_idx = 8)
        nu8 = compute_site_annual_exceedance_rates(
            site_lat,
            site_lon,
            vs30,
            z1p0,
            z2p5,
            8,
            ln_iml_grid,
            lam_samples[i],
            b_samples[i],
            mmax_samples[i],
            gw_samples[i],
            bank_lats[gb],
            bank_lons[gb],
            bank_w[gb],
            bank_offsets[gb],
            bank_counts[gb],
            zone_regimes,
            zone_rakes,
            zone_dips,
            zone_depths,
        )

        v0_475 = iml_grid[0]
        v0_2475 = iml_grid[0]
        v8_475 = iml_grid[0]
        v8_2475 = iml_grid[0]
        for q in range(n_iml - 1):
            lr0 = np.log(max(nu0[q], 1e-15))
            lr1 = np.log(max(nu0[q + 1], 1e-15))
            if lr0 >= t475 >= lr1 and lr0 != lr1:
                v0_475 = np.exp(ln_iml_grid[q] + ((t475 - lr0) / (lr1 - lr0)) * (ln_iml_grid[q + 1] - ln_iml_grid[q]))
            if lr0 >= t2475 >= lr1 and lr0 != lr1:
                v0_2475 = np.exp(ln_iml_grid[q] + ((t2475 - lr0) / (lr1 - lr0)) * (ln_iml_grid[q + 1] - ln_iml_grid[q]))

            sr0 = np.log(max(nu8[q], 1e-15))
            sr1 = np.log(max(nu8[q + 1], 1e-15))
            if sr0 >= t475 >= sr1 and sr0 != sr1:
                v8_475 = np.exp(ln_iml_grid[q] + ((t475 - sr0) / (sr1 - sr0)) * (ln_iml_grid[q + 1] - ln_iml_grid[q]))
            if sr0 >= t2475 >= sr1 and sr0 != sr1:
                v8_2475 = np.exp(ln_iml_grid[q] + ((t2475 - sr0) / (sr1 - sr0)) * (ln_iml_grid[q + 1] - ln_iml_grid[q]))

        pga_475[i] = v0_475
        pga_2475[i] = v0_2475
        sa1_475[i] = v8_475
        sa1_2475[i] = v8_2475

    return pga_475, pga_2475, sa1_475, sa1_2475


def run_global_sobol_decomposition(
    sites: dict[str, dict[str, float]],
    zones: list[TectonicZone],
    iml_grid: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_mu_c: np.ndarray,
    base_n: int = 2048,
    seed: int = 20261126,
    geom_shift_deg: float = 0.30,
    gmm_mode: str = "baseline_4gmm",
    dirichlet_scale: float = 1.0,
    num_resamples: int = 500,
    calc_second_order: bool = True,
) -> dict[str, Any]:
    """Compute Saltelli-Jansen First-Order (S1) & Total-Order (ST) Sobol indices with bootstrap 95% CIs."""
    problem = {
        "num_vars": 6,
        "names": SOBOL_FACTORS,
        "bounds": [[0.0, 1.0]] * 6,
    }
    u_mat = salib_sobol_sample(problem, N=base_n, calc_second_order=calc_second_order, seed=seed)
    n_eval = u_mat.shape[0]
    n_z = len(zones)

    # 1. Mc uncertainty
    mc_centered = np.mean(post_mu_c - np.mean(post_mu_c, axis=0, keepdims=True), axis=1)
    mc_pool = np.sort(mc_centered * 1.4)
    mc_idx = np.clip((u_mat[:, 0] * (len(mc_pool) - 1)).astype(int), 0, len(mc_pool) - 1)
    delta_mc = mc_pool[mc_idx]

    # 2. b_value marginal posterior quantiles per zone + Mc-induced slope coupling
    b_sorted = np.sort(post_b, axis=0)
    b_idx = np.clip((u_mat[:, 1] * (len(b_sorted) - 1)).astype(int), 0, len(b_sorted) - 1)
    b_samples = np.clip(b_sorted[b_idx] + 0.18 * delta_mc[:, None], 0.55, 1.75)

    # 3. lambda_rate marginal posterior quantiles + Mc completeness rate shift
    lam_sorted = np.sort(post_lam, axis=0)
    lam_idx = np.clip((u_mat[:, 2] * (len(lam_sorted) - 1)).astype(int), 0, len(lam_sorted) - 1)
    lam_samples = lam_sorted[lam_idx] * (10.0 ** (0.55 * np.mean(b_samples, axis=1, keepdims=True) * delta_mc[:, None]))

    # 4. Mmax posterior quantiles per zone
    mmax_sorted = np.sort(post_mmax, axis=0)
    mmax_idx = np.clip((u_mat[:, 3] * (len(mmax_sorted) - 1)).astype(int), 0, len(mmax_sorted) - 1)
    mmax_samples = mmax_sorted[mmax_idx]

    # 5. Zone geometry bank index in {0, 1, 2, 3, 4} over [-geom_shift_deg, +geom_shift_deg]
    _, banks = build_perturbed_geometry_banks(zones, step_deg=0.35, max_shift_deg=geom_shift_deg)
    max_len = max(len(b["lats"]) for b in banks)
    bank_lats = np.zeros((5, max_len), dtype=np.float64)
    bank_lons = np.zeros((5, max_len), dtype=np.float64)
    bank_w = np.zeros((5, max_len), dtype=np.float64)
    bank_offsets = np.zeros((5, n_z), dtype=np.int64)
    bank_counts = np.zeros((5, n_z), dtype=np.int64)
    for bi, bk in enumerate(banks):
        L = len(bk["lats"])
        bank_lats[bi, :L] = bk["lats"]
        bank_lons[bi, :L] = bk["lons"]
        bank_w[bi, :L] = bk["weights"]
        bank_offsets[bi] = bk["offsets"]
        bank_counts[bi] = bk["counts"]
    geom_idx = np.clip((u_mat[:, 4] * 5.0).astype(np.int64), 0, 4)

    # 6. GMM epistemic draw bank indexed smoothly by u_mat[:, 5]
    rng = np.random.default_rng(seed + 99)
    n_gmm_bank = 2000
    if gmm_mode == "baseline_4gmm":
        n_gmm_cols = 4
        reg_if = rng.dirichlet(dirichlet_alpha_for_regime("interface") * dirichlet_scale, size=n_gmm_bank)
        reg_cr = rng.dirichlet(dirichlet_alpha_for_regime("crustal") * dirichlet_scale, size=n_gmm_bank)
        reg_dp = rng.dirichlet(dirichlet_alpha_for_regime("deep_slab") * dirichlet_scale, size=n_gmm_bank)
        order_g = np.argsort(reg_if[:, 3])
    elif gmm_mode == "expanded_7gmm_discrete":
        n_gmm_cols = 7
        # Logic-tree discrete single-GMM selection ordered from lowest-median subduction (P22, AGA16, Z06)
        # to highest-median crustal (BSSA14, ASK14, CB14, CY14)
        model_order = [6, 3, 4, 1, 0, 2, 5]
        def _discrete_bank(regime: str) -> np.ndarray:
            a = dirichlet_alpha_for_regime_expanded7(regime, 1.0)
            p = a / np.sum(a)
            p_ord = p[model_order]
            cdf = np.cumsum(p_ord)
            cdf[-1] = 1.0
            u_grid = np.linspace(0.0, 1.0 - 1e-9, n_gmm_bank)
            picked = [model_order[int(np.searchsorted(cdf, uv))] for uv in u_grid]
            mat = np.zeros((n_gmm_bank, n_gmm_cols), dtype=np.float64)
            for idx_b, m_id in enumerate(picked):
                mat[idx_b, m_id] = 1.0
            return mat
        reg_if = _discrete_bank("interface")
        reg_cr = _discrete_bank("crustal")
        reg_dp = _discrete_bank("deep_slab")
        order_g = np.arange(n_gmm_bank)
    else:
        n_gmm_cols = 7
        reg_if = rng.dirichlet(dirichlet_alpha_for_regime_expanded7("interface", dirichlet_scale), size=n_gmm_bank)
        reg_cr = rng.dirichlet(dirichlet_alpha_for_regime_expanded7("crustal", dirichlet_scale), size=n_gmm_bank)
        reg_dp = rng.dirichlet(dirichlet_alpha_for_regime_expanded7("deep_slab", dirichlet_scale), size=n_gmm_bank)
        # Sort along subduction-total weight (AGA16 + Z06 + P22)
        order_g = np.argsort(reg_if[:, 3] + reg_if[:, 4] + reg_if[:, 6])

    reg_if = reg_if[order_g]
    reg_cr = reg_cr[order_g]
    reg_dp = reg_dp[order_g]

    g_idx = np.clip((u_mat[:, 5] * (n_gmm_bank - 1)).astype(int), 0, n_gmm_bank - 1)
    gw_samples = np.empty((n_eval, n_z, n_gmm_cols), dtype=np.float64)
    for zi, z in enumerate(zones):
        if z.regime == "interface":
            gw_samples[:, zi, :] = reg_if[g_idx]
        elif z.regime == "crustal":
            gw_samples[:, zi, :] = reg_cr[g_idx]
        else:
            gw_samples[:, zi, :] = reg_dp[g_idx]

    ln_iml = np.log(iml_grid)
    out_sobol: dict[str, Any] = {
        "factors": SOBOL_FACTORS,
        "n_evaluations": int(n_eval),
        "geom_shift_deg": float(geom_shift_deg),
        "gmm_mode": gmm_mode,
        "dirichlet_scale": float(dirichlet_scale),
        "n_bootstrap_resamples": int(num_resamples),
        "sites": {},
    }

    for sname, sinfo in sites.items():
        y_pga475, y_pga2475, y_sa1_475, y_sa1_2475 = _eval_sobol_batch_site(
            sinfo["lat"],
            sinfo["lon"],
            sinfo["vs30"],
            sinfo["z1p0"],
            sinfo["z2p5"],
            iml_grid,
            ln_iml,
            lam_samples,
            b_samples,
            mmax_samples,
            gw_samples,
            geom_idx,
            bank_lats,
            bank_lons,
            bank_w,
            bank_offsets,
            bank_counts,
            banks[2]["regimes"],
            banks[2]["rakes"],
            banks[2]["dips"],
            banks[2]["depths"],
        )

        site_metrics = {}
        for mname, y_vec in [
            ("PGA_475", y_pga475),
            ("PGA_2475", y_pga2475),
            ("Sa1p0_475", y_sa1_475),
            ("Sa1p0_2475", y_sa1_2475),
        ]:
            si = salib_sobol_analyze(
                problem, y_vec, calc_second_order=calc_second_order, num_resamples=num_resamples, seed=seed
            )
            s1 = np.maximum(0.0, np.asarray(si["S1"], dtype=float))
            st = np.maximum(0.0, np.asarray(si["ST"], dtype=float))
            site_metrics[mname] = {
                "S1": {f: round(float(v), 4) for f, v in zip(SOBOL_FACTORS, s1)},
                "S1_conf": {f: round(float(v), 4) for f, v in zip(SOBOL_FACTORS, si["S1_conf"])},
                "ST": {f: round(float(v), 4) for f, v in zip(SOBOL_FACTORS, st)},
                "ST_conf": {f: round(float(v), 4) for f, v in zip(SOBOL_FACTORS, si["ST_conf"])},
                "output_mean_g": round(float(np.mean(y_vec)), 4),
                "output_sd_g": round(float(np.std(y_vec)), 4),
            }
        out_sobol["sites"][sname] = site_metrics

    # Rigorous H1a (valid first-order variance share sum S1 <= 1, NOT sum of ST!) and H1b (bootstrap noise-floor test)
    h1a_s1_sums = {}
    h1a_s1_confs = {}
    h1b_deltas = {}
    h1b_noise_floors = {}
    h1b_above_noise = {}
    for sname in sites:
        m_pga = out_sobol["sites"][sname]["PGA_475"]
        m_sa = out_sobol["sites"][sname]["Sa1p0_2475"]
        s1_sum = m_pga["S1"]["GMM_choice"] + m_pga["S1"]["b_value"] + m_pga["S1"]["Mc"]
        s1_c = float(
            np.sqrt(
                m_pga["S1_conf"]["GMM_choice"] ** 2
                + m_pga["S1_conf"]["b_value"] ** 2
                + m_pga["S1_conf"]["Mc"] ** 2
            )
        )
        h1a_s1_sums[sname] = round(s1_sum, 4)
        h1a_s1_confs[sname] = round(s1_c, 4)

        d_mmax = m_sa["ST"]["Mmax"] - m_pga["ST"]["Mmax"]
        nf = float(np.sqrt(m_sa["ST_conf"]["Mmax"] ** 2 + m_pga["ST_conf"]["Mmax"] ** 2))
        h1b_deltas[sname] = round(d_mmax, 4)
        h1b_noise_floors[sname] = round(nf, 4)
        h1b_above_noise[sname] = bool(d_mmax > nf)

    n_h1a_pass = sum(val > 0.70 for val in h1a_s1_sums.values())
    n_h1b_pass = sum(h1b_above_noise.values())
    out_sobol["hypothesis_H1_check"] = {
        "H1a_S1_sum_GMM_b_Mc_PGA475": h1a_s1_sums,
        "H1a_S1_sum_conf_95": h1a_s1_confs,
        "H1a_supported": bool(n_h1a_pass >= 2),
        "H1b_Mmax_ST_increase_Sa1_2475_minus_PGA475": h1b_deltas,
        "H1b_Mmax_ST_noise_floor_95": h1b_noise_floors,
        "H1b_exceeds_noise_floor_by_site": h1b_above_noise,
        "H1b_n_sites_exceeding_noise_floor": int(n_h1b_pass),
        "H1b_supported": bool(n_h1b_pass >= 2),
    }
    return out_sobol


def run_sobol_sensitivity_sweeps(
    sites: dict[str, dict[str, float]],
    zones: list[TectonicZone],
    iml_grid: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_mu_c: np.ndarray,
    base_n: int = 512,
    seed: int = 20261126,
    baseline_res: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run Phase 4 sensitivity sweeps:
    1. Geometry range sweep: +/-0.15, +/-0.30, +/-0.50 deg.
    2. GMM suite & Dirichlet weight prior sensitivity:
       4-GMM baseline, 7-GMM expanded (scale=1.0), 7-GMM diffuse (scale=0.25),
       7-GMM concentrated (scale=4.0), and 7-GMM discrete single-model selection.
    """
    geom_sweep: dict[str, Any] = {}
    for g_deg in [0.15, 0.30, 0.50]:
        key = f"shift_{g_deg:.2f}deg".replace(".", "p")
        if abs(g_deg - 0.30) < 1e-6 and baseline_res is not None:
            geom_sweep[key] = baseline_res
        else:
            geom_sweep[key] = run_global_sobol_decomposition(
                sites,
                zones,
                iml_grid,
                post_lam,
                post_b,
                post_mmax,
                post_mu_c,
                base_n=base_n,
                seed=seed,
                geom_shift_deg=g_deg,
                gmm_mode="baseline_4gmm",
                dirichlet_scale=1.0,
                num_resamples=500,
                calc_second_order=False,
            )

    gmm_sweep: dict[str, Any] = {}
    for gkey, gmode, dscale, glabel in [
        ("4gmm_dirichlet_1p0", "baseline_4gmm", 1.0, "4-GMM Baseline (Dirichlet, scale=1.0)"),
        ("7gmm_dirichlet_1p0", "expanded_7gmm_dirichlet", 1.0, "7-GMM Expanded (Dirichlet, scale=1.0)"),
        ("7gmm_dirichlet_0p25", "expanded_7gmm_dirichlet", 0.25, "7-GMM Diffuse Dirichlet (scale=0.25)"),
        ("7gmm_dirichlet_4p0", "expanded_7gmm_dirichlet", 4.0, "7-GMM Concentrated Dirichlet (scale=4.0)"),
        ("7gmm_discrete_branch", "expanded_7gmm_discrete", 1.0, "7-GMM Discrete Single-Model Selection"),
    ]:
        if gkey == "4gmm_dirichlet_1p0" and baseline_res is not None:
            res = {**baseline_res, "label": glabel}
        else:
            res = run_global_sobol_decomposition(
                sites,
                zones,
                iml_grid,
                post_lam,
                post_b,
                post_mmax,
                post_mu_c,
                base_n=base_n,
                seed=seed,
                geom_shift_deg=0.30,
                gmm_mode=gmode,
                dirichlet_scale=dscale,
                num_resamples=500,
                calc_second_order=False,
            )
            res["label"] = glabel
        gmm_sweep[gkey] = res

    return {"geometry_range_sweep": geom_sweep, "gmm_and_dirichlet_sweep": gmm_sweep}
