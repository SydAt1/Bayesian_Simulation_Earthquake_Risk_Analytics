"""Phase 4 Orchestrator: 10,000-Catalog MC, Hazard Curves, UHS, Spatial Maps, ETAS/Renewal, and Sobol."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from bayesian_psha.classical_psha import (
    discretize_zones,
    interpolate_return_period_iml,
    pack_zone_grids,
)
from bayesian_psha.etas_renewal import bpt_50yr_conditional_rate_multiplier
from bayesian_psha.gmm import period_index
from bayesian_psha.simulation import (
    compute_spatial_hazard_map_parallel,
    evaluate_posterior_site_curves_parallel,
    sample_gmm_weight_ensemble,
    simulate_etas_posterior_catalogs_hazard,
    simulate_joint_posterior_poisson_catalogs,
)
from bayesian_psha.sobol_analysis import run_global_sobol_decomposition, run_sobol_sensitivity_sweeps
from bayesian_psha.zones import load_tectonic_zones


def _regional_vs30_model(lat: float, lon: float) -> tuple[float, float, float]:
    """Topographic/geologic proxy Vs30 (m/s), Z1.0 (km), Z2.5 (km) across Nepal Himalaya.

    Captures transition from deep Indo-Gangetic Terai alluvial foreland (south of MFT ~27.2-28.4N,
    Vs30 ~ 250 m/s, Z2.5 ~ 3.4 km) across Lesser Himalaya (Vs30 ~ 480 m/s) to High Himalaya /
    Tibetan bedrock (Vs30 ~ 680 m/s), plus Kathmandu intermontane basin depression.
    """
    # Approximate MFT frontal trace latitude sloping WNW-ESE from 28.4N at 80E to 26.6N at 89E
    mft_lat = 28.45 - 0.205 * (lon - 80.0)
    # Kathmandu basin pocket around (27.70N, 85.32E)
    d_ktm = np.hypot(lat - 27.70, lon - 85.32)
    if d_ktm < 0.22:
        return 300.0, 0.45, 2.20
    if lat < mft_lat:
        return 260.0, 0.62, 3.40
    if lat < mft_lat + 0.90:
        return 480.0, 0.16, 1.00
    return 680.0, 0.06, 0.50


def run_phase4(cfg: dict[str, Any], logger: Any) -> dict[str, Any]:
    """Execute Phase 4 simulation, curves, UHS, maps, ETAS comparison, and Sobol decomposition."""
    root = Path(cfg["_project_root"])
    mode = cfg["mode"]
    seed = int(cfg["seed"])

    res_dir = root / "results" / mode
    interim_dir = root / "data" / "interim"
    res_dir.mkdir(parents=True, exist_ok=True)

    p3 = np.load(interim_dir / f"phase3_posteriors_{mode}.npz")
    zones = load_tectonic_zones(root / "data" / "processed" / "zones" / "himalayan_zones.geojson")
    grids = discretize_zones(zones, step_deg=0.25 if mode == "prod" else 0.50)
    packed = pack_zone_grids(grids)

    # Cumulative spatial weights per zone for Monte Carlo event sampling
    grid_cdf = np.zeros_like(packed["weights"])
    for z in range(len(zones)):
        off = packed["offsets"][z]
        cnt = packed["counts"][z]
        c = np.cumsum(packed["weights"][off : off + cnt])
        c[-1] = 1.0
        grid_cdf[off : off + cnt] = c

    post_lam_all = p3["hier_lambda"]
    post_b_all = p3["hier_b"]
    post_mmax_all = p3["hier_mmax"]
    post_mu_c_all = p3["hier_mu_c"]

    # Subsample S epistemic draws for analytical curve ensembles & full N_cat >= 10,000 for MC catalogs
    n_tot_post = post_lam_all.shape[0]
    n_curve_draws = min(n_tot_post, 250 if mode == "smoke" else 1500)
    idx_sub = np.linspace(0, n_tot_post - 1, n_curve_draws, dtype=int)
    post_lam = post_lam_all[idx_sub]
    post_b = post_b_all[idx_sub]
    post_mmax = post_mmax_all[idx_sub]
    post_gw = sample_gmm_weight_ensemble(zones, n_curve_draws, seed=seed + 400)

    iml_grid = np.asarray(cfg["simulation"]["iml_grid_g"], dtype=np.float64)
    ln_iml = np.log(iml_grid)
    uhs_periods = [float(p) for p in cfg["simulation"]["uhs_periods_s"]]
    sites_cfg = cfg["sites"]
    site_names = list(sites_cfg.keys())

    # 1. Site-Specific Hazard Curves (50%, 90%, 95% CIs) and Uniform Hazard Spectra (475 & 2475 yr)
    logger.info("Computing posterior hazard curves (50/90/95%% CIs) and UHS at 4 focus sites...")
    site_outputs: dict[str, Any] = {}
    for sname, sinfo in sites_cfg.items():
        pga_rates = evaluate_posterior_site_curves_parallel(
            sinfo["lat"],
            sinfo["lon"],
            sinfo["vs30"],
            sinfo["z1p0"],
            sinfo["z2p5"],
            0,
            ln_iml,
            post_lam,
            post_b,
            post_mmax,
            post_gw,
            packed["lats"],
            packed["lons"],
            packed["weights"],
            packed["offsets"],
            packed["counts"],
            packed["regimes"],
            packed["rakes"],
            packed["dips"],
            packed["depths"],
        )
        pexc50 = 1.0 - np.exp(-50.0 * pga_rates)

        # Return-period PGA posterior distributions across all S draws
        pga475_draws = np.array([interpolate_return_period_iml(iml_grid, r, 475.0) for r in pga_rates])
        pga2475_draws = np.array([interpolate_return_period_iml(iml_grid, r, 2475.0) for r in pga_rates])
        mean_rate_pga = np.mean(pga_rates, axis=0)

        # UHS across all oscillator periods
        uhs475_mean, uhs475_med, uhs475_lo50, uhs475_hi50, uhs475_lo90, uhs475_hi90, uhs475_lo95, uhs475_hi95 = (
            [], [], [], [], [], [], [], []
        )
        uhs2475_mean, uhs2475_med, uhs2475_lo90, uhs2475_hi90, uhs2475_lo95, uhs2475_hi95 = (
            [], [], [], [], [], []
        )

        # Use 400 draws for non-PGA spectral periods in prod for crisp UHS intervals
        n_uhs_d = min(n_curve_draws, 120 if mode == "smoke" else 500)
        for per in uhs_periods:
            pi = period_index(per)
            rates_per = pga_rates[:n_uhs_d] if pi == 0 else evaluate_posterior_site_curves_parallel(
                sinfo["lat"],
                sinfo["lon"],
                sinfo["vs30"],
                sinfo["z1p0"],
                sinfo["z2p5"],
                pi,
                ln_iml,
                post_lam[:n_uhs_d],
                post_b[:n_uhs_d],
                post_mmax[:n_uhs_d],
                post_gw[:n_uhs_d],
                packed["lats"],
                packed["lons"],
                packed["weights"],
                packed["offsets"],
                packed["counts"],
                packed["regimes"],
                packed["rakes"],
                packed["dips"],
                packed["depths"],
            )
            d475 = np.array([interpolate_return_period_iml(iml_grid, r, 475.0) for r in rates_per])
            d2475 = np.array([interpolate_return_period_iml(iml_grid, r, 2475.0) for r in rates_per])
            m_curve = np.mean(rates_per, axis=0)

            uhs475_mean.append(round(interpolate_return_period_iml(iml_grid, m_curve, 475.0), 4))
            uhs475_med.append(round(float(np.percentile(d475, 50)), 4))
            uhs475_lo50.append(round(float(np.percentile(d475, 25)), 4))
            uhs475_hi50.append(round(float(np.percentile(d475, 75)), 4))
            uhs475_lo90.append(round(float(np.percentile(d475, 5)), 4))
            uhs475_hi90.append(round(float(np.percentile(d475, 95)), 4))
            uhs475_lo95.append(round(float(np.percentile(d475, 2.5)), 4))
            uhs475_hi95.append(round(float(np.percentile(d475, 97.5)), 4))

            uhs2475_mean.append(round(interpolate_return_period_iml(iml_grid, m_curve, 2475.0), 4))
            uhs2475_med.append(round(float(np.percentile(d2475, 50)), 4))
            uhs2475_lo90.append(round(float(np.percentile(d2475, 5)), 4))
            uhs2475_hi90.append(round(float(np.percentile(d2475, 95)), 4))
            uhs2475_lo95.append(round(float(np.percentile(d2475, 2.5)), 4))
            uhs2475_hi95.append(round(float(np.percentile(d2475, 97.5)), 4))

        site_outputs[sname] = {
            "iml_grid_g": [float(x) for x in iml_grid],
            "annual_rate_mean": [float(x) for x in mean_rate_pga],
            "annual_rate_median": [float(x) for x in np.percentile(pga_rates, 50, axis=0)],
            "annual_rate_ci50": [
                [float(x) for x in np.percentile(pga_rates, 25, axis=0)],
                [float(x) for x in np.percentile(pga_rates, 75, axis=0)],
            ],
            "annual_rate_ci90": [
                [float(x) for x in np.percentile(pga_rates, 5, axis=0)],
                [float(x) for x in np.percentile(pga_rates, 95, axis=0)],
            ],
            "annual_rate_ci95": [
                [float(x) for x in np.percentile(pga_rates, 2.5, axis=0)],
                [float(x) for x in np.percentile(pga_rates, 97.5, axis=0)],
            ],
            "pexc50_mean": [float(x) for x in np.mean(pexc50, axis=0)],
            "pga_475_mean_curve_g": round(interpolate_return_period_iml(iml_grid, mean_rate_pga, 475.0), 4),
            "pga_475_median_g": round(float(np.percentile(pga475_draws, 50)), 4),
            "pga_475_ci50_g": [round(float(np.percentile(pga475_draws, 25)), 4), round(float(np.percentile(pga475_draws, 75)), 4)],
            "pga_475_ci90_g": [round(float(np.percentile(pga475_draws, 5)), 4), round(float(np.percentile(pga475_draws, 95)), 4)],
            "pga_475_ci95_g": [round(float(np.percentile(pga475_draws, 2.5)), 4), round(float(np.percentile(pga475_draws, 97.5)), 4)],
            "pga_2475_mean_curve_g": round(interpolate_return_period_iml(iml_grid, mean_rate_pga, 2475.0), 4),
            "pga_2475_median_g": round(float(np.percentile(pga2475_draws, 50)), 4),
            "pga_2475_ci90_g": [round(float(np.percentile(pga2475_draws, 5)), 4), round(float(np.percentile(pga2475_draws, 95)), 4)],
            "pga_2475_ci95_g": [round(float(np.percentile(pga2475_draws, 2.5)), 4), round(float(np.percentile(pga2475_draws, 97.5)), 4)],
            "uhs_periods_s": uhs_periods,
            "uhs_475": {
                "mean_g": uhs475_mean,
                "median_g": uhs475_med,
                "ci50_lo": uhs475_lo50,
                "ci50_hi": uhs475_hi50,
                "ci90_lo": uhs475_lo90,
                "ci90_hi": uhs475_hi90,
                "ci95_lo": uhs475_lo95,
                "ci95_hi": uhs475_hi95,
            },
            "uhs_2475": {
                "mean_g": uhs2475_mean,
                "median_g": uhs2475_med,
                "ci90_lo": uhs2475_lo90,
                "ci90_hi": uhs2475_hi90,
                "ci95_lo": uhs2475_lo95,
                "ci95_hi": uhs2475_hi95,
            },
        }

    # 2. Explicit 10,000-Catalog Joint Posterior Monte Carlo Simulation (Poisson vs ETAS vs BPT Renewal)
    n_catalogs = int(cfg["simulation"]["n_catalogs"])
    horizon_yr = float(cfg["simulation"]["horizon_years"])
    logger.info("Running %d-catalog joint posterior Monte Carlo simulations (Poisson & ETAS)...", n_catalogs)

    s_lats = np.array([sites_cfg[s]["lat"] for s in site_names], dtype=np.float64)
    s_lons = np.array([sites_cfg[s]["lon"] for s in site_names], dtype=np.float64)
    s_vs30 = np.array([sites_cfg[s]["vs30"] for s in site_names], dtype=np.float64)
    s_z1 = np.array([sites_cfg[s]["z1p0"] for s in site_names], dtype=np.float64)
    s_z25 = np.array([sites_cfg[s]["z2p5"] for s in site_names], dtype=np.float64)

    gw_all = sample_gmm_weight_ensemble(zones, n_tot_post, seed=seed + 500)
    pois_pga, pois_sa1, pois_counts, pois_maxm = simulate_joint_posterior_poisson_catalogs(
        n_catalogs,
        horizon_yr,
        s_lats,
        s_lons,
        s_vs30,
        s_z1,
        s_z25,
        post_lam_all,
        post_b_all,
        post_mmax_all,
        gw_all,
        packed["lats"],
        packed["lons"],
        grid_cdf,
        packed["offsets"],
        packed["counts"],
        packed["regimes"],
        packed["rakes"],
        packed["dips"],
        packed["depths"],
        4.5,
        seed + 600,
    )

    etas_pga, etas_sa1, etas_counts = simulate_etas_posterior_catalogs_hazard(
        n_catalogs,
        horizon_yr,
        s_lats,
        s_lons,
        s_vs30,
        s_z1,
        s_z25,
        p3["etas_mu_yr"],
        p3["etas_k0"],
        p3["etas_alpha"],
        p3["etas_c"],
        p3["etas_p"],
        p3["etas_d0"],
        p3["etas_q"],
        post_lam_all,
        post_b_all,
        post_mmax_all,
        gw_all,
        packed["lats"],
        packed["lons"],
        grid_cdf,
        packed["offsets"],
        packed["counts"],
        packed["regimes"],
        packed["rakes"],
        packed["dips"],
        packed["depths"],
        4.5,
        seed + 700,
    )

    # BPT Renewal comparison on MHT characteristic earthquakes (Mw >= 7.5 rate weighted by BPT multiplier)
    # Western Nepal gap (520 yr since 1505 -> 2.25x), Central (partial 2015 -> 0.55x blended), Eastern (91 yr since 1934 -> 0.35x blended)
    bpt_mult_vec = np.array(
        [
            0.70 + 0.30 * bpt_50yr_conditional_rate_multiplier(520.0, 500.0, 0.45, 50.0),
            0.70 + 0.30 * bpt_50yr_conditional_rate_multiplier(11.0, 450.0, 0.45, 50.0),
            0.70 + 0.30 * bpt_50yr_conditional_rate_multiplier(91.0, 500.0, 0.45, 50.0),
            1.00,
            1.00,
        ],
        dtype=np.float64,
    )
    bpt_pga, _, _, _ = simulate_joint_posterior_poisson_catalogs(
        n_catalogs,
        horizon_yr,
        s_lats,
        s_lons,
        s_vs30,
        s_z1,
        s_z25,
        post_lam_all * bpt_mult_vec[None, :],
        post_b_all,
        post_mmax_all,
        gw_all,
        packed["lats"],
        packed["lons"],
        grid_cdf,
        packed["offsets"],
        packed["counts"],
        packed["regimes"],
        packed["rakes"],
        packed["dips"],
        packed["depths"],
        4.5,
        seed + 800,
    )

    # Exact 50-year exceedance quantiles corresponding to 475-yr (P_exc50 = 1 - exp(-50/475) = 9.990%)
    # and 2475-yr (P_exc50 = 1 - exp(-50/2475) = 2.000%)
    q475 = 100.0 * np.exp(-50.0 / 475.0)    # 90.00999th percentile
    q2475 = 100.0 * np.exp(-50.0 / 2475.0)  # 97.99987th percentile

    clustering_comparison: dict[str, Any] = {}
    rel_diffs_475 = []
    rel_diffs_2475 = []
    for i, sname in enumerate(site_names):
        p_475 = float(np.percentile(pois_pga[:, i], q475))
        p_2475 = float(np.percentile(pois_pga[:, i], q2475))
        e_475 = float(np.percentile(etas_pga[:, i], q475))
        e_2475 = float(np.percentile(etas_pga[:, i], q2475))
        r_475 = float(np.percentile(bpt_pga[:, i], q475))
        r_2475 = float(np.percentile(bpt_pga[:, i], q2475))

        rd475 = (e_475 - p_475) / max(p_475, 1e-6)
        rd2475 = (e_2475 - p_2475) / max(p_2475, 1e-6)
        rel_diffs_475.append(abs(rd475))
        rel_diffs_2475.append(abs(rd2475))

        clustering_comparison[sname] = {
            "poisson_mc_pga475_g": round(p_475, 4),
            "etas_mc_pga475_g": round(e_475, 4),
            "bpt_renewal_mc_pga475_g": round(r_475, 4),
            "etas_vs_poisson_rel_diff_475": round(rd475, 4),
            "bpt_vs_poisson_rel_diff_475": round((r_475 - p_475) / max(p_475, 1e-6), 4),
            "poisson_mc_pga2475_g": round(p_2475, 4),
            "etas_mc_pga2475_g": round(e_2475, 4),
            "bpt_renewal_mc_pga2475_g": round(r_2475, 4),
            "etas_vs_poisson_rel_diff_2475": round(rd2475, 4),
            "poisson_mc_sa1_475_g": round(float(np.percentile(pois_sa1[:, i], q475)), 4),
            "etas_mc_sa1_475_g": round(float(np.percentile(etas_sa1[:, i], q475)), 4),
        }

    h3_check = {
        "max_abs_etas_rel_diff_475": round(float(max(rel_diffs_475)), 4),
        "mean_abs_etas_rel_diff_475": round(float(np.mean(rel_diffs_475)), 4),
        "mean_abs_etas_rel_diff_2475": round(float(np.mean(rel_diffs_2475)), 4),
        "H3a_supported_ge_10pct_shift": bool(max(rel_diffs_475) >= 0.10),
        "H3b_supported_smaller_at_2475": bool(np.mean(rel_diffs_2475) < np.mean(rel_diffs_475)),
    }

    # 3. Spatial Hazard & Epistemic Uncertainty Maps across Nepal Study Bounding Box
    bbox = cfg["region"]["bbox"]
    step = float(cfg["region"]["map_grid_step_deg"])
    lats_1d = np.round(np.arange(bbox["min_lat"], bbox["max_lat"] + 1e-6, step), 4)
    lons_1d = np.round(np.arange(bbox["min_lon"], bbox["max_lon"] + 1e-6, step), 4)
    lon_mesh, lat_mesh = np.meshgrid(lons_1d, lats_1d)
    flat_lats = lat_mesh.ravel()
    flat_lons = lon_mesh.ravel()

    vs_list, z1_list, z25_list = [], [], []
    for la, lo in zip(flat_lats, flat_lons):
        v, z1, z25 = _regional_vs30_model(float(la), float(lo))
        vs_list.append(v)
        z1_list.append(z1)
        z25_list.append(z25)

    n_map_draws = min(n_curve_draws, 80 if mode == "smoke" else 250)
    logger.info("Computing spatial hazard & uncertainty maps (%d grid nodes x %d posterior draws)...", len(flat_lats), n_map_draws)
    m475_mean, m475_med, m475_ci90w, m475_cov, m2475_mean, m2475_ci90w = compute_spatial_hazard_map_parallel(
        flat_lats,
        flat_lons,
        np.asarray(vs_list, dtype=np.float64),
        np.asarray(z1_list, dtype=np.float64),
        np.asarray(z25_list, dtype=np.float64),
        iml_grid,
        ln_iml,
        post_lam[:n_map_draws],
        post_b[:n_map_draws],
        post_mmax[:n_map_draws],
        post_gw[:n_map_draws],
        packed["lats"],
        packed["lons"],
        packed["weights"],
        packed["offsets"],
        packed["counts"],
        packed["regimes"],
        packed["rakes"],
        packed["dips"],
        packed["depths"],
    )

    shape_2d = lat_mesh.shape
    np.savez_compressed(
        res_dir / "spatial_hazard_maps.npz",
        lats_1d=lats_1d,
        lons_1d=lons_1d,
        pga475_mean=m475_mean.reshape(shape_2d),
        pga475_median=m475_med.reshape(shape_2d),
        pga475_ci90_width=m475_ci90w.reshape(shape_2d),
        pga475_cov=m475_cov.reshape(shape_2d),
        pga2475_mean=m2475_mean.reshape(shape_2d),
        pga2475_ci90_width=m2475_ci90w.reshape(shape_2d),
    )

    # 4. Global Sobol Variance Decomposition (SALib) + Phase 4 Geometry & GMM/Dirichlet Sweeps
    sobol_n = int(cfg["simulation"]["sobol_base_n"])
    logger.info("Running Saltelli-Jansen Sobol variance decomposition (N_base=%d)...", sobol_n)
    sobol_res = run_global_sobol_decomposition(
        sites_cfg,
        zones,
        iml_grid,
        post_lam_all,
        post_b_all,
        post_mmax_all,
        post_mu_c_all,
        base_n=sobol_n,
        seed=seed + 900,
    )
    sobol_sweeps = run_sobol_sensitivity_sweeps(
        sites_cfg,
        zones,
        iml_grid,
        post_lam_all,
        post_b_all,
        post_mmax_all,
        post_mu_c_all,
        base_n=min(sobol_n, 512),
        seed=seed + 900,
        baseline_res=sobol_res,
    )

    summary = {
        "mode": mode,
        "n_synthetic_catalogs": n_catalogs,
        "horizon_years": horizon_yr,
        "catalog_statistics": {
            "poisson_50yr_count_mean": round(float(np.mean(pois_counts)), 2),
            "poisson_50yr_count_ci90": [int(np.percentile(pois_counts, 5)), int(np.percentile(pois_counts, 95))],
            "poisson_50yr_max_mw_median": round(float(np.median(pois_maxm)), 2),
            "poisson_50yr_max_mw_ci90": [round(float(np.percentile(pois_maxm, 5)), 2), round(float(np.percentile(pois_maxm, 95)), 2)],
            "etas_50yr_count_mean": round(float(np.mean(etas_counts)), 2),
            "etas_50yr_count_ci90": [int(np.percentile(etas_counts, 5)), int(np.percentile(etas_counts, 95))],
        },
        "focus_sites_hazard": site_outputs,
        "clustering_vs_poisson": clustering_comparison,
        "hypothesis_H3_check": h3_check,
        "spatial_map_summary": {
            "grid_shape": list(shape_2d),
            "n_grid_nodes": int(len(flat_lats)),
            "pga475_mean_min_max_g": [round(float(np.min(m475_mean)), 4), round(float(np.max(m475_mean)), 4)],
            "pga475_cov_min_max": [round(float(np.min(m475_cov)), 4), round(float(np.max(m475_cov)), 4)],
        },
        "sobol_decomposition": sobol_res,
        "sobol_sensitivity_sweeps": sobol_sweeps,
    }
    (res_dir / "phase4_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Phase 4 complete (%s): KTM 475-yr PGA=%.3fg (90%% CI [%.3f, %.3f]g), Sobol H1a=%s, H1b=%s",
        mode,
        site_outputs["Kathmandu"]["pga_475_mean_curve_g"],
        site_outputs["Kathmandu"]["pga_475_ci90_g"][0],
        site_outputs["Kathmandu"]["pga_475_ci90_g"][1],
        sobol_res["hypothesis_H1_check"]["H1a_supported"],
        sobol_res["hypothesis_H1_check"]["H1b_supported"],
    )
    return summary
