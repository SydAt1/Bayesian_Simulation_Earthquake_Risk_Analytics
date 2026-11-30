"""Phase 5 Orchestrator: PPC, PSIS-LOO/WAIC, CSEP (N/L/S), Log-Score, CRPS, Ablations, and Sensitivity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bayesian_psha.ablations_sensitivity import (
    run_sensitivity_analyses,
    run_uncertainty_ablations,
)
from bayesian_psha.classical_psha import discretize_zones, pack_zone_grids
from bayesian_psha.occurrence_models import (
    build_occurrence_ablation_model,
    compute_pointwise_poisson_loglik_ablation,
    prepare_binned_catalog_tensors,
    sample_pymc_nutpie,
)
from bayesian_psha.validation import (
    compute_psis_loo_and_waic,
    evaluate_csep_prospective_forecasts,
    run_posterior_predictive_check,
)
from bayesian_psha.zones import load_tectonic_zones


def run_phase5(cfg: dict[str, Any], logger: Any) -> dict[str, Any]:
    """Execute Phase 5 validation, prospective CSEP tests, ablations, and sensitivity analyses."""
    root = Path(cfg["_project_root"])
    mode = cfg["mode"]
    seed = int(cfg["seed"])

    res_dir = root / "results" / mode
    interim_dir = root / "data" / "interim"
    fig_diag = root / "figures" / "diagnostics"
    res_dir.mkdir(parents=True, exist_ok=True)

    df_cat = pd.read_parquet(interim_dir / f"catalog_harmonized_{mode}.parquet")
    mw_draws = np.load(interim_dir / f"mw_mc_posteriors_{mode}.npz")["mw_draws"]
    p3 = np.load(interim_dir / f"phase3_posteriors_{mode}.npz")
    p2_summary = json.loads((res_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    classical_data = json.loads((res_dir / "classical_baseline.json").read_text(encoding="utf-8"))

    step_deg = 0.25 if mode == "prod" else 0.50
    zones = load_tectonic_zones(root / "data" / "processed" / "zones" / "himalayan_zones.geojson")
    grids = discretize_zones(zones, step_deg=step_deg)
    packed = pack_zone_grids(grids)

    zones_2014 = load_tectonic_zones(root / "data" / "processed" / "zones" / "himalayan_zones_frozen2014.geojson")
    packed_2014 = pack_zone_grids(discretize_zones(zones_2014, step_deg=step_deg))
    iml_grid = np.asarray(cfg["simulation"]["iml_grid_g"], dtype=np.float64)

    # 1. Posterior Predictive Check (PPC)
    logger.info("Running Posterior Predictive Checks (Freeman-Tukey discrepancy & FMD envelope)...")
    df_gk = df_cat[df_cat["is_mainshock_gk"]].reset_index(drop=True)
    mw_gk = mw_draws[df_cat["is_mainshock_gk"].to_numpy()]
    data_full = prepare_binned_catalog_tensors(df_gk, mw_gk, zones, max_year=2025)

    ppc_fig = fig_diag / ("posterior_predictive_check.pdf" if mode == "prod" else "posterior_predictive_check_smoke.pdf")
    ppc_res = run_posterior_predictive_check(
        data_full["counts_zem_raw"],
        p3["hier_lambda"],
        p3["hier_b"],
        p3["hier_mmax"],
        p3["hier_mu_c"],
        p3["hier_sigma_c"],
        data_full["durations_e"],
        data_full["m_centers"],
        data_full["dm"],
        data_full["mw_var_by_zone"],
        ppc_fig,
        seed=seed + 501,
    )

    # 2. PSIS-LOO-CV & WAIC Model Comparison + 5-Rung ELPD Ablation Ladder
    logger.info("Computing PSIS-LOO-CV, WAIC, and 5-rung ELPD ablation ladder...")
    loo_hier = compute_psis_loo_and_waic(p3["ll_hier"])
    loo_base = compute_psis_loo_and_waic(p3["ll_base"])
    pw_hier = loo_hier.pop("_pointwise_loo")
    pw_base = loo_base.pop("_pointwise_loo")
    diff_i = pw_hier - pw_base
    delta_elpd_loo = float(np.sum(diff_i))
    se_delta_loo = float(np.sqrt(len(diff_i) * np.var(diff_i, ddof=1)))

    chains = int(cfg["mcmc"]["chains"])
    draws_lad = 400 if mode == "smoke" else 1000
    tune_lad = 400 if mode == "smoke" else 1000
    t_acc = float(cfg["mcmc"]["target_accept"])
    ladder_specs = [
        ("0_unpooled_step_mc", "Unpooled + Step Mc (Fixed Mmax)", False, False, False, 531),
        ("a_pooled_step_mc", "(a) Pooled + Step Mc (Fixed Mmax)", True, False, False, 532),
        ("b_unpooled_smooth_mc", "(b) Unpooled + Smooth Mc (Fixed Mmax)", False, True, False, 533),
        ("c_pooled_smooth_mc", "(c) Pooled + Smooth Mc (Fixed Mmax)", True, True, False, 534),
    ]
    ladder_pw: dict[str, np.ndarray] = {}
    ladder_out: dict[str, Any] = {}
    for lkey, llabel, p_flag, s_flag, m_flag, s_off in ladder_specs:
        m_lad = build_occurrence_ablation_model(data_full, pool_zones=p_flag, smooth_mc=s_flag, random_mmax=m_flag)
        id_lad, dg_lad = sample_pymc_nutpie(
            m_lad, chains=chains, draws=draws_lad, tune=tune_lad, target_accept=t_acc, seed=seed + s_off
        )
        ll_lad = compute_pointwise_poisson_loglik_ablation(id_lad, data_full, smooth_mc=s_flag, random_mmax=m_flag)
        res_lad = compute_psis_loo_and_waic(ll_lad)
        pw_lad = res_lad.pop("_pointwise_loo")
        ladder_pw[lkey] = pw_lad
        res_lad["label"] = llabel
        res_lad["max_rhat"] = dg_lad["max_rhat"]
        res_lad["n_divergences"] = dg_lad["n_divergences"]
        ladder_out[lkey] = res_lad

    # Rung (d): Full production model (Pooled + Smooth Mc + Random Mmax)
    ladder_pw["d_full_pooled_smooth_mmax"] = pw_hier
    ladder_out["d_full_pooled_smooth_mmax"] = {
        **loo_hier,
        "label": "(d) Full Model (Pooled + Smooth Mc + Random Mmax)",
    }

    # Compute exact paired delta-ELPD +/- SE relative to rung (0) and stepwise between key components
    pw0 = ladder_pw["0_unpooled_step_mc"]
    for lkey, ldict in ladder_out.items():
        d_vs_0 = ladder_pw[lkey] - pw0
        ldict["delta_elpd_vs_0"] = round(float(np.sum(d_vs_0)), 2)
        ldict["se_delta_vs_0"] = round(float(np.sqrt(len(d_vs_0) * np.var(d_vs_0, ddof=1))), 2)

    def _pair_delta(ka: str, kb: str) -> dict[str, float]:
        dv = ladder_pw[ka] - ladder_pw[kb]
        return {
            "delta_elpd": round(float(np.sum(dv)), 2),
            "se": round(float(np.sqrt(len(dv) * np.var(dv, ddof=1))), 2),
        }

    ladder_deltas = {
        "pooling_under_step_mc_a_minus_0": _pair_delta("a_pooled_step_mc", "0_unpooled_step_mc"),
        "smooth_mc_unpooled_b_minus_0": _pair_delta("b_unpooled_smooth_mc", "0_unpooled_step_mc"),
        "smooth_mc_pooled_c_minus_a": _pair_delta("c_pooled_smooth_mc", "a_pooled_step_mc"),
        "pooling_under_smooth_mc_c_minus_b": _pair_delta("c_pooled_smooth_mc", "b_unpooled_smooth_mc"),
        "random_mmax_d_minus_c": _pair_delta("d_full_pooled_smooth_mmax", "c_pooled_smooth_mc"),
        "full_minus_unpooled_step_d_minus_0": _pair_delta("d_full_pooled_smooth_mmax", "0_unpooled_step_mc"),
    }

    loo_comparison = {
        "hierarchical_truncated_gr": loo_hier,
        "gamma_poisson_baseline": loo_base,
        "delta_elpd_loo_hier_minus_base": round(delta_elpd_loo, 2),
        "se_delta_elpd_loo": round(se_delta_loo, 2),
        "hierarchical_preferred": bool(delta_elpd_loo > 0.0),
        "elpd_ablation_ladder": ladder_out,
        "elpd_ablation_step_deltas": ladder_deltas,
    }

    # 3. Pseudo-Prospective CSEP Forecast Validation (2015-2025 Holdout, strictly frozen at 2014)
    logger.info("Running CSEP pseudo-prospective forecast validation (2015-2025 out-of-sample holdout)...")
    etas_train_dict = {
        "mu_yr": p3["etas_train_mu_yr"],
        "k0": p3["etas_train_k0"],
        "alpha": p3["etas_train_alpha"],
        "c": p3["etas_train_c"],
        "p": p3["etas_train_p"],
    }
    csep_res = evaluate_csep_prospective_forecasts(
        df_cat,
        zones_2014,
        cfg["region"]["bbox"],
        p3["train_lambda"],
        p3["train_b"],
        p3["train_mmax"],
        classical_data["weichert_train_pre2015"],
        etas_train_dict,
        packed_2014,
        cell_deg=float(cfg["csep"]["spatial_cell_deg"]),
        mag_bins=[float(m) for m in cfg["csep"]["mag_bins"]],
        test_start_year=int(cfg["catalog"]["test_start_year"]),
        test_end_year=int(cfg["catalog"]["test_end_year"]),
        n_sim=int(cfg["csep"]["n_sim_forecasts"]),
        seed=seed + 502,
    )

    # 4. Single-Source Uncertainty Ablations (unified on exact Phase 4 nominal step_deg, n_draws, and GMM seed)
    logger.info("Running single-source uncertainty ablations across all 4 focus sites...")
    step_deg = 0.25 if mode == "prod" else 0.50
    ablations_res = run_uncertainty_ablations(
        cfg["sites"],
        zones,
        iml_grid,
        p3["hier_lambda"],
        p3["hier_b"],
        p3["hier_mmax"],
        p3["hier_mu_c"],
        step_deg=step_deg,
        n_draws=250 if mode == "smoke" else 1500,
        gmm_seed=seed + 400,
        geom_seed=seed + 503,
    )

    # 5. Sensitivity Analyses (Prior, Mc method, Declustering, Mmax prior bounds)
    logger.info("Running prior, Mc, declustering, and Mmax sensitivity refits...")
    sens_res = run_sensitivity_analyses(
        df_cat,
        mw_draws,
        zones,
        packed,
        cfg["sites"],
        iml_grid,
        p2_summary,
        (p3["reas_lambda"], p3["reas_b"], p3["reas_mmax"]),
        (p3["hier_lambda"], p3["hier_b"], p3["hier_mmax"]),
        mode=mode,
        seed=seed + 504,
        gmm_seed=seed + 400,
    )

    summary = {
        "mode": mode,
        "posterior_predictive_check": ppc_res,
        "psis_loo_waic_comparison": loo_comparison,
        "csep_prospective_validation": csep_res,
        "uncertainty_ablations": ablations_res,
        "sensitivity_analyses": sens_res,
    }
    (res_dir / "phase5_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Phase 5 complete (%s): PPC p=%.3f, Delta_ELPD_LOO=%.2f +/- %.2f, CSEP IG_vs_Classical=%.4f bits/ev",
        mode,
        ppc_res["bayesian_ppc_pvalue"],
        delta_elpd_loo,
        se_delta_loo,
        csep_res["hypothesis_H2_and_clustering_forecast_check"]["ig_bayes_vs_classical_bits_per_event"],
    )
    return summary
