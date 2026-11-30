"""Unified Pipeline Results Aggregator (`results/{mode}/results.json`).

Combines catalog metadata, model/prior constants, Phase 2-6 outputs, config parameters,
tectonic zone definitions, and derived comparisons into a single canonical `results.json`
from which every LaTeX macro (`paper/metrics.tex`), table (`paper/tables/*.tex`), figure,
and manuscript number audit check is programmatically derived.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def build_unified_results_json(root: Path, cfg: dict[str, Any], mode: str = "prod") -> Path:
    """Assemble and write `results/{mode}/results.json`."""
    res_dir = root / "results" / mode
    raw_meta_path = root / "data" / "raw" / "metadata.json"
    zones_path = root / "data" / "processed" / "zones" / "himalayan_zones.geojson"

    unified: dict[str, Any] = {
        "mode": mode,
        "config": {
            "seed": cfg["seed"],
            "region": cfg["region"],
            "sites": cfg["sites"],
            "catalog": cfg["catalog"],
            "mcmc": cfg["mcmc"],
            "simulation": cfg["simulation"],
            "csep": cfg["csep"],
            "classical_logic_tree": {
                "n_b_levels": 3,
                "n_lambda_levels": 3,
                "n_mmax_levels": 3,
                "n_source_branches": 27,
                "n_gmm_branches": 4,
                "n_total_branches": 108,
            },
        },
        "model_constants": {
            "arc_convergence_mm_yr": [17, 21],
            "historical_events": {
                "west_nepal_1505": {"year": 1505, "mw_approx": 8.6, "elapsed_years": 520},
                "bihar_nepal_1934": {"year": 1934, "mw_catalog": 8.0, "mw_lit_max": 8.4, "elapsed_years": 91},
                "udayapur_1988": {"year": 1988, "mw": 6.84, "depth_km": 58.1},
                "gorkha_2015": {"day": 25, "year": 2015, "mw": 7.8},
                "kodari_2015": {"day": 12, "year": 2015, "mw": 7.23},
                "dingri_2025": {"day": 7, "year": 2025, "mw": 7.1},
            },
            "zonation": {
                "n_zones": 5,
                "n_mht_segments": 3,
                "slab_depth_boundary_km": 38,
                "mht_w_lon_range": [79.5, 83.0],
                "mht_w_dip_deg": 10,
                "mht_c_lon_range": [83.0, 86.5],
                "mht_e_lon_range": [86.5, 89.0],
            },
            "catalog_processing": {
                "start_day": 1,
                "start_year": 1900,
                "end_day": 31,
                "end_year": 2025,
                "usgs_min_mag": 3.8,
                "isc_min_mag": 4.0,
                "n_isc_chunks": 6,
                "dedup_modern_dt_s": 16,
                "dedup_modern_dist_km": 55,
                "dedup_hist_dt_s": 45,
                "dedup_hist_dist_km": 100,
                "dedup_split_year": 1964,
                "scordilis_mb": {"slope": 0.85, "intercept": 1.03, "sigma": 0.29},
                "scordilis_ms_low": {"slope": 0.67, "intercept": 2.07, "sigma": 0.20, "split_ms": 6.1},
                "scordilis_ms_high": {"slope": 0.99, "intercept": 0.08, "sigma": 0.17},
                "regional_ml": {"slope": 0.96, "intercept": 0.18, "sigma": 0.32},
                "direct_mw_sigma": {"modern": 0.08, "historical": 0.18, "split_year": 1976},
                "conv_sigma_range": [0.17, 0.32],
                "maxc_correction": 0.2,
                "n_epochs": 4,
                "typical_declustering_removed_pct": [30, 60],
                "sparse_zone_obs_mw": 5.5,
            },
            "priors_and_models": {
                "gr_m0": 4.5,
                "unpooled_gamma_prior": [1.5, 0.5],
                "unpooled_b_prior": {"mean": 1.00, "sd": 0.20, "min": 0.50, "max": 1.80},
                "hier_b_prior": {
                    "mu_mean": 1.00,
                    "mu_sd": 0.12,
                    "tau_sd": 0.15,
                    "logit_min": 0.55,
                    "logit_span": 1.15,
                    "logit_scale": 0.28,
                },
                "hier_log_r_prior": {"mu_mean": -10.8, "mu_sd": 1.2, "tau_sd": 0.80},
                "mmax_priors": {
                    "frozen2014_mht_mean": 8.45,
                    "frozen2014_mht_sd": 0.22,
                    "frozen2014_mht_support": [8.0, 8.85],
                    "mht_mean_range": [8.60, 8.65],
                    "sd": 0.25,
                    "mht_support": [8.1, 9.1],
                    "ths_mean": 7.30,
                    "deep_mean": 7.20,
                },
                "sigma_c_prior": {"halfnormal_sd": 0.18, "min_offset": 0.08},
                "etas_config": {
                    "start_year": 1994,
                    "end_year": 2025,
                    "m0": 4.6,
                    "d_scale": 0.4,
                    "kde_bw_km": 35,
                    "branch_max": 0.95,
                },
                "bpt_config": {"alpha": 0.45, "mean_recurrence_yr_range": [450, 500]},
                "gmm_config": {
                    "n_periods": 12,
                    "min_period_s": 0.0,
                    "max_period_s": 3.0,
                    "sa_ref_period_s": 1.0,
                    "long_uhs_range_s": [1.0, 2.0],
                    "basin_z25_range_km": [2.2, 3.5],
                    "n_gmms": 4,
                    "n_crustal_gmms": 3,
                    "nga_max_mw": 8.5,
                    "nga_max_rrup_km": 300,
                    "aga_max_mw": 9.5,
                    "aga_max_depth_km": 120,
                    "z06_max_mw": 9.0,
                    "z06_max_depth_km": 130,
                    "dirichlet_mht": [2.5, 2.5, 2.5, 5.5],
                    "dirichlet_crust": [4, 4, 4, 1],
                    "dirichlet_deep": [2, 2, 2, 6],
                    "near_source_rrup_km": 40,
                    "large_mag_ref_mw": 7.0,
                    "sobol_mag_scale_mw": 6.5,
                    "ktm_basin_freq_hz": [0.2, 0.5],
                },
                "validation_gates": {
                    "ci_levels_pct": [50, 90, 95],
                    "rhat_max_gate": 1.01,
                    "ess_min_gate": 400,
                    "pareto_k_gate": 0.5,
                    "csep_alpha": 0.05,
                    "csep_pval_display_floor": 0.0001,
                    "h1a_threshold": 0.70,
                    "h3a_shift_threshold": 0.10,
                    "geom_shift_deg": 0.30,
                    "geom_shift_km": 33,
                    "geom_shift_sweep_deg": [0.15, 0.30, 0.50],
                    "geom_shift_min_km": 17,
                    "geom_shift_max_km": 56,
                    "n_gmms_expanded": 7,
                    "dirichlet_scales": [0.25, 1.0, 4.0],
                    "sobol_boot_resamples": 500,
                    "prior_b_widen_factor": 3,
                    "mmax_sens_shift_mag": 0.35,
                    "ths_swarm_vmr": 1.8,
                    "short_horizon_min_yr": 1,
                },
            },
        },
    }

    if raw_meta_path.exists():
        unified["raw_metadata"] = json.loads(raw_meta_path.read_text(encoding="utf-8"))
    if zones_path.exists():
        z_raw = json.loads(zones_path.read_text(encoding="utf-8"))
        unified["zones_geojson_properties"] = [f["properties"] for f in z_raw["features"]]
    zones_2014_path = root / "data" / "processed" / "zones" / "himalayan_zones_frozen2014.geojson"
    if zones_2014_path.exists():
        z14_raw = json.loads(zones_2014_path.read_text(encoding="utf-8"))
        unified["zones_frozen2014_geojson_properties"] = [f["properties"] for f in z14_raw["features"]]

    for key, fname in [
        ("phase2", "phase2_summary.json"),
        ("phase3", "phase3_summary.json"),
        ("classical", "classical_baseline.json"),
        ("phase4", "phase4_summary.json"),
        ("phase5", "phase5_summary.json"),
        ("phase6", "phase6_summary.json"),
    ]:
        fpath = res_dir / fname
        if fpath.exists():
            unified[key] = json.loads(fpath.read_text(encoding="utf-8"))

    # Compute exact derived quantities used in prose so zero mental arithmetic is ever needed
    if "phase3" in unified and "phase4" in unified and "phase5" in unified:
        p3 = unified["phase3"]
        p4 = unified["phase4"]
        p5 = unified["phase5"]
        sbc_pvals = [v["ks_pvalue"] for v in p3["sbc_calibration"]["ks_uniformity_tests"].values()]
        csep_fl = p5["csep_prospective_validation"]["full_undeclustered_evaluation"]
        csep_gk = p5["csep_prospective_validation"]["declustered_mainshock_evaluation"]

        z_sum = p3["hierarchical_posterior_summary"]["zones"]
        lam45_tot = sum(v["lambda_mean"] for v in z_sum.values())
        lam46_equiv = sum(v["lambda_mean"] * (10.0 ** (-v["b_mean"] * 0.1)) for v in z_sum.values())
        zone_bs = [v["b_mean"] for v in z_sum.values()]

        crps_b = csep_gk["bayesian_hierarchical"]["crps_spatial"]
        crps_c = csep_gk["classical_logic_tree"]["crps_spatial"]
        crps_rel_pct = 100.0 * abs(crps_b - crps_c) / max(crps_c, 1e-9)

        # UHS peak in Kathmandu at 475 yr
        ktm_uhs = p4["focus_sites_hazard"]["Kathmandu"]
        peak_idx = max(range(len(ktm_uhs["uhs_475"]["mean_g"])), key=lambda i: ktm_uhs["uhs_475"]["mean_g"][i])
        ktm_peak_T = ktm_uhs["uhs_periods_s"][peak_idx]
        ktm_peak_sa = ktm_uhs["uhs_475"]["mean_g"][peak_idx]

        # ETAS 475-yr relative shift min/max across 4 focus sites
        etas_shifts = [v["etas_vs_poisson_rel_diff_475"] for v in p4["clustering_vs_poisson"].values()]

        # Sobol ranges across sites
        sob_sites = p4["sobol_decomposition"]["sites"]
        h1a_vals = list(p4["sobol_decomposition"]["hypothesis_H1_check"]["H1a_S1_sum_GMM_b_Mc_PGA475"].values())
        geom_pga_vals = [sob_sites[s]["PGA_475"]["ST"]["zone_geom"] for s in sob_sites]
        geom_pga_s1_vals = [sob_sites[s]["PGA_475"]["S1"]["zone_geom"] for s in sob_sites]
        b_sa_all = [sob_sites[s]["Sa1p0_2475"]["ST"]["b_value"] for s in sob_sites]
        b_sa_dom = [
            sob_sites[s]["Sa1p0_2475"]["ST"]["b_value"]
            for s in sob_sites
            if sob_sites[s]["Sa1p0_2475"]["ST"]["b_value"]
            == max(sob_sites[s]["Sa1p0_2475"]["ST"].values())
        ]
        mmax_pga_vals = [sob_sites[s]["PGA_475"]["ST"]["Mmax"] for s in sob_sites]
        mmax_sa_vals = [sob_sites[s]["Sa1p0_2475"]["ST"]["Mmax"] for s in sob_sites]

        # Sensitivity max abs % shift across prior/Mmax variants
        sens = p5["sensitivity_analyses"]
        ref_ktm_s = sens["Reference_Hierarchical_GK"]["Kathmandu"]["pga475_mean_g"]
        prior_mmax_keys = [
            "Prior_Diffuse_b_sd0p35",
            "Prior_LowThrust_b_0p88",
            "Mmax_Conservative_minus0p35",
            "Mmax_Supercycle_plus0p35",
        ]
        prior_mmax_max_abs_pct = max(
            abs(100.0 * (sens[k]["Kathmandu"]["pga475_mean_g"] - ref_ktm_s) / max(ref_ktm_s, 1e-6))
            for k in prior_mmax_keys
        )

        unified["derived"] = {
            "sbc_min_ks_pvalue": round(min(sbc_pvals), 4),
            "sbc_max_ks_pvalue": round(max(sbc_pvals), 4),
            "min_ess_across_all_models": round(
                min(v["min_ess_bulk"] for v in p3["mcmc_diagnostics"].values()), 1
            ),
            "regional_hier_lambda_m45": round(lam45_tot, 2),
            "regional_hier_lambda_m46_equiv": round(lam46_equiv, 2),
            "frozen_vs_full_ktm_pga475_shift_pct": round(
                100.0
                * (
                    p4["focus_sites_hazard"]["Kathmandu"]["pga_475_mean_curve_g"]
                    - p3["frozen2014_sites_hazard"]["Kathmandu"]["pga_475_mean_curve_g"]
                )
                / max(p3["frozen2014_sites_hazard"]["Kathmandu"]["pga_475_mean_curve_g"], 1e-6),
                2,
            )
            if "frozen2014_sites_hazard" in p3
            else 0.0,
            "zone_b_min_max": [round(min(zone_bs), 4), round(max(zone_bs), 4)],
            "ktm_uhs_peak_period_s": round(float(ktm_peak_T), 2),
            "ktm_uhs_peak_475_g": round(float(ktm_peak_sa), 4),
            "etas_rel_diff_475_min_max": [round(min(etas_shifts), 4), round(max(etas_shifts), 4)],
            "sobol_summary_ranges": {
                "n_factors": len(p4["sobol_decomposition"]["factors"]),
                "n_sites": len(sob_sites),
                "h1a_sum_min_max": [round(min(h1a_vals), 4), round(max(h1a_vals), 4)],
                "geom_pga475_min_max": [round(min(geom_pga_vals), 4), round(max(geom_pga_vals), 4)],
                "geom_pga475_s1_min_max": [round(min(geom_pga_s1_vals), 4), round(max(geom_pga_s1_vals), 4)],
                "b_sa1_2475_all_min_max": [round(min(b_sa_all), 4), round(max(b_sa_all), 4)],
                "b_sa1_2475_dominant_min_max": [round(min(b_sa_dom), 4), round(max(b_sa_dom), 4)],
                "n_sites_b_dominant_sa1_2475": len(b_sa_dom),
                "mmax_pga475_max": round(max(mmax_pga_vals), 4),
                "mmax_sa1_2475_min_max": [round(min(mmax_sa_vals), 4), round(max(mmax_sa_vals), 4)],
            },
            "n_csep_mag_bins": len(cfg["csep"]["mag_bins"]) - 1,
            "etas_minus_poisson_full_logscore_nats": round(
                p5["csep_prospective_validation"]["paired_csep_comparisons"]["etas_vs_bayes_poisson_full"]["total_gain_nats"],
                2,
            ),
            "csep_crps_rel_diff_pct": round(crps_rel_pct, 2),
            "classical_tm_shift_ktm_pct": round(
                100.0
                * (
                    unified["classical"]["sites_hazard"]["Kathmandu"]["pga_475_mean_curve"]
                    - unified["classical"]["sites_hazard_uncorrected"]["Kathmandu"]["pga_475_mean_curve"]
                )
                / max(unified["classical"]["sites_hazard_uncorrected"]["Kathmandu"]["pga_475_mean_curve"], 1e-6),
                2,
            )
            if "classical" in unified and "sites_hazard_uncorrected" in unified["classical"]
            else 0.0,
            "sens_prior_mmax_max_abs_pct_ktm": round(prior_mmax_max_abs_pct, 2),
            "site_ci90_widths_475_g": {
                sn: round(
                    p4["focus_sites_hazard"][sn]["pga_475_ci90_g"][1]
                    - p4["focus_sites_hazard"][sn]["pga_475_ci90_g"][0],
                    4,
                )
                for sn in p4["focus_sites_hazard"]
            },
        }

    out_path = res_dir / "results.json"
    out_path.write_text(json.dumps(unified, indent=2), encoding="utf-8")
    return out_path
