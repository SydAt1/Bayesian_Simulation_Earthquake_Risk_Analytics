"""Phase 3 Orchestrator: Bayesian Hierarchical & ETAS Models, Classical Baseline, Equivalence, and SBC."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import arviz as az
import numpy as np
import pandas as pd

from bayesian_psha.classical_psha import (
    discretize_zones,
    fit_weichert_classical_parameters,
    pack_zone_grids,
    run_classical_logic_tree_psha,
)
from bayesian_psha.etas_renewal import bpt_50yr_conditional_rate_multiplier, build_and_fit_etas_pymc
from bayesian_psha.gmm import default_regime_gmm_weights
from bayesian_psha.occurrence_models import (
    build_gamma_poisson_baseline_model,
    build_hierarchical_gr_model,
    compute_pointwise_poisson_loglik,
    prepare_binned_catalog_tensors,
    sample_pymc_nutpie,
)
from bayesian_psha.sbc_diagnostics import (
    run_prior_predictive_checks,
    run_sbc_calibration,
    save_mcmc_diagnostic_plots,
    verify_bayesian_classical_equivalence,
)
from bayesian_psha.zones import load_tectonic_zones


def _extract_posterior_summary(idata: Any, zone_ids: list[str]) -> dict[str, Any]:
    post = idata.posterior
    lam = post["lambda_z"].values.reshape(-1, len(zone_ids))
    b = post["b_z"].values.reshape(-1, len(zone_ids))
    mmax = post["mmax_z"].values.reshape(-1, len(zone_ids)) if "mmax_z" in post.data_vars else None

    zones_out = {}
    for i, zid in enumerate(zone_ids):
        corr_lb = float(np.corrcoef(lam[:, i], b[:, i])[0, 1])
        entry = {
            "lambda_mean": round(float(np.mean(lam[:, i])), 4),
            "lambda_sd": round(float(np.std(lam[:, i], ddof=1)), 4),
            "lambda_ci90": [round(float(np.percentile(lam[:, i], 5)), 4), round(float(np.percentile(lam[:, i], 95)), 4)],
            "b_mean": round(float(np.mean(b[:, i])), 4),
            "b_sd": round(float(np.std(b[:, i], ddof=1)), 4),
            "b_ci90": [round(float(np.percentile(b[:, i], 5)), 4), round(float(np.percentile(b[:, i], 95)), 4)],
            "corr_lambda_b": round(corr_lb, 4),
        }
        if mmax is not None:
            entry["mmax_mean"] = round(float(np.mean(mmax[:, i])), 3)
            entry["mmax_sd"] = round(float(np.std(mmax[:, i], ddof=1)), 3)
            entry["mmax_ci90"] = [round(float(np.percentile(mmax[:, i], 5)), 3), round(float(np.percentile(mmax[:, i], 95)), 3)]
        zones_out[zid] = entry

    hyper = {}
    for hk in ["mu_b", "tau_b", "mu_log_r", "tau_log_r", "sigma_c"]:
        if hk in post.data_vars:
            vals = post[hk].values.ravel()
            hyper[hk] = {
                "mean": round(float(np.mean(vals)), 4),
                "sd": round(float(np.std(vals, ddof=1)), 4),
                "ci90": [round(float(np.percentile(vals, 5)), 4), round(float(np.percentile(vals, 95)), 4)],
            }
    return {"zones": zones_out, "hyperparameters": hyper}


def run_phase3(cfg: dict[str, Any], logger: Any) -> dict[str, Any]:
    """Execute Phase 3 end-to-end."""
    root = Path(cfg["_project_root"])
    mode = cfg["mode"]
    seed = int(cfg["seed"])

    res_dir = root / "results" / mode
    interim_dir = root / "data" / "interim"
    fig_priors = root / "figures" / "priors"
    fig_diag = root / "figures" / "diagnostics"
    res_dir.mkdir(parents=True, exist_ok=True)

    df_cat = pd.read_parquet(interim_dir / f"catalog_harmonized_{mode}.parquet")
    npz_p2 = np.load(interim_dir / f"mw_mc_posteriors_{mode}.npz")
    mw_draws = npz_p2["mw_draws"]
    p2_summary = json.loads((res_dir / "phase2_summary.json").read_text(encoding="utf-8"))

    zones = load_tectonic_zones(root / "data" / "processed" / "zones" / "himalayan_zones.geojson")
    zone_grids = discretize_zones(zones, step_deg=0.25 if mode == "prod" else 0.50)
    packed_grids = pack_zone_grids(zone_grids)

    iml_grid = np.asarray(cfg["simulation"]["iml_grid_g"], dtype=np.float64)
    uhs_periods = [float(p) for p in cfg["simulation"]["uhs_periods_s"]]

    # 1. Prior Predictive Checks (docs/PRIORS.md Section 7)
    logger.info("Running quantitative Prior Predictive Checks...")
    ppc_prior = run_prior_predictive_checks(
        zones,
        packed_grids,
        cfg["sites"]["Kathmandu"],
        iml_grid,
        fig_priors,
        n_prior_draws=600 if mode == "smoke" else 2000,
        seed=seed,
    )

    # 2. Classical Cornell-McGuire Baseline (Full 1900-2025 & Pre-2015 CSEP Train Split)
    logger.info("Running classical Weichert + 108-branch Logic-Tree Cornell-McGuire PSHA...")
    df_gk = df_cat[df_cat["is_mainshock_gk"]].reset_index(drop=True)
    mw_gk = mw_draws[df_cat["is_mainshock_gk"].to_numpy()]

    weichert_full = fit_weichert_classical_parameters(df_gk, zones, p2_summary["mc_comparison_gk"], max_year=2025)
    classical_full = run_classical_logic_tree_psha(
        cfg["sites"], iml_grid, uhs_periods, zones, packed_grids, weichert_full
    )
    weichert_train = fit_weichert_classical_parameters(
        df_gk, zones, p2_summary["mc_comparison_gk"], max_year=int(cfg["catalog"]["train_end_year"])
    )

    # 3. Mandatory Point-Estimate Numerical Equivalence Check (Classical vs MC Engine)
    logger.info("Verifying numerical agreement between Bayesian MC simulator and Classical Cornell-McGuire...")
    pt_lam = np.array([p["lambda_mle"] for p in weichert_full], dtype=np.float64)
    pt_b = np.array([p["b_mle"] for p in weichert_full], dtype=np.float64)
    pt_mmax = np.array([p["mmax_mid"] for p in weichert_full], dtype=np.float64)
    pt_gw = np.vstack([default_regime_gmm_weights(z.regime) for z in zones])
    equiv_check = verify_bayesian_classical_equivalence(
        cfg["sites"]["Kathmandu"],
        iml_grid,
        packed_grids,
        pt_lam,
        pt_b,
        pt_mmax,
        pt_gw,
        n_mc_catalogs=8000 if mode == "smoke" else 35000,
        seed=seed + 7,
    )
    if not equiv_check["equivalence_passed"]:
        raise RuntimeError(f"Equivalence check failed: {equiv_check}")

    # 4. Fit PyMC Occurrence Models (Model 1: Gamma-Poisson Baseline; Model 2: Hierarchical Truncated GR)
    chains = int(cfg["mcmc"]["chains"])
    draws = int(cfg["mcmc"]["draws"])
    tune = int(cfg["mcmc"]["tune"])
    t_acc = float(cfg["mcmc"]["target_accept"])

    logger.info("Fitting PyMC Model 1 (Gamma-Poisson Baseline) & Model 2 (Hierarchical Truncated GR, Full 1900-2025)...")
    data_full = prepare_binned_catalog_tensors(df_gk, mw_gk, zones, max_year=2025)
    m_base = build_gamma_poisson_baseline_model(data_full)
    idata_base, diag_base = sample_pymc_nutpie(
        m_base, chains=chains, draws=draws, tune=tune, target_accept=t_acc, seed=seed + 10
    )

    m_hier = build_hierarchical_gr_model(data_full)
    idata_hier, diag_hier = sample_pymc_nutpie(
        m_hier, chains=chains, draws=draws, tune=tune, target_accept=t_acc, seed=seed + 20
    )
    save_mcmc_diagnostic_plots(idata_hier, fig_diag / f"mcmc_traces_ranks_{mode}.pdf", "Hierarchical GR")
    if mode == "prod":
        save_mcmc_diagnostic_plots(idata_hier, fig_diag / "mcmc_traces_ranks.pdf", "Hierarchical GR")

    # Fit Pre-2015 Training Split (strictly causal for Phase 5 CSEP prospective evaluation)
    logger.info("Fitting Pre-2015 training models (Hierarchical GR, Reasenberg sensitivity, and ETAS)...")
    data_train = prepare_binned_catalog_tensors(
        df_gk, mw_gk, zones, max_year=int(cfg["catalog"]["train_end_year"])
    )
    idata_train, diag_train = sample_pymc_nutpie(
        build_hierarchical_gr_model(data_train),
        chains=chains,
        draws=draws,
        tune=tune,
        target_accept=t_acc,
        seed=seed + 30,
    )

    # Reasenberg declustering sensitivity fit (Full catalog)
    df_reas = df_cat[df_cat["is_mainshock_reas"]].reset_index(drop=True)
    mw_reas = mw_draws[df_cat["is_mainshock_reas"].to_numpy()]
    data_reas = prepare_binned_catalog_tensors(df_reas, mw_reas, zones, max_year=2025)
    idata_reas, diag_reas = sample_pymc_nutpie(
        build_hierarchical_gr_model(data_reas),
        chains=chains,
        draws=draws,
        tune=tune,
        target_accept=t_acc,
        seed=seed + 40,
    )

    # 5. Fit Bayesian Spatiotemporal ETAS Model (Full 1994-2025 & Pre-2015 Train 1994-2014)
    logger.info("Fitting Bayesian Spatiotemporal ETAS model via PyMC + Nutpie...")
    etas_draws = max(250, draws // 2) if mode == "smoke" else 1000
    idata_etas_full, etas_summary_full = build_and_fit_etas_pymc(
        df_cat, start_year=1994, end_year=2025, m0=4.6, chains=chains, draws=etas_draws, tune=etas_draws, seed=seed + 50
    )
    idata_etas_train, etas_summary_train = build_and_fit_etas_pymc(
        df_cat,
        start_year=1994,
        end_year=int(cfg["catalog"]["train_end_year"]),
        m0=4.6,
        chains=chains,
        draws=etas_draws,
        tune=etas_draws,
        seed=seed + 60,
    )
    save_mcmc_diagnostic_plots(idata_etas_full, fig_diag / f"etas_traces_ranks_{mode}.pdf", "ETAS")
    if mode == "prod":
        save_mcmc_diagnostic_plots(idata_etas_full, fig_diag / "etas_traces_ranks.pdf", "ETAS")

    # Compute MHT BPT renewal multipliers for seismic-gap time-dependence comparison
    bpt_multipliers = {
        "MHT_W_gap_since_1505": round(bpt_50yr_conditional_rate_multiplier(520.0, 500.0, 0.45, 50.0), 4),
        "MHT_C_post_2015_partial": round(bpt_50yr_conditional_rate_multiplier(11.0, 450.0, 0.45, 50.0), 4),
        "MHT_E_since_1934": round(bpt_50yr_conditional_rate_multiplier(91.0, 500.0, 0.45, 50.0), 4),
    }

    # 6. Simulation-Based Calibration (SBC)
    n_sbc = int(cfg["mcmc"]["sbc_replications"])
    logger.info("Running Simulation-Based Calibration (SBC) across %d synthetic catalogs...", n_sbc)
    sbc_res = run_sbc_calibration(data_full, n_replications=n_sbc, fig_dir=fig_diag, logger=logger, seed=seed + 200)

    # 7. Compute pointwise log-likelihood arrays for Phase 5 PSIS-LOO-CV comparison
    ll_hier = compute_pointwise_poisson_loglik(idata_hier, data_full, is_hierarchical=True)
    ll_base = compute_pointwise_poisson_loglik(idata_base, data_full, is_hierarchical=False)

    # Save compact posterior arrays for Phase 4 (10,000-catalog MC) and Phase 5 (CSEP + LOO + Ablations)
    post_h = idata_hier.posterior
    post_b = idata_base.posterior
    post_tr = idata_train.posterior
    post_re = idata_reas.posterior
    post_et = idata_etas_full.posterior
    post_et_tr = idata_etas_train.posterior

    Z = len(zones)
    E = len(data_full["epochs"])
    np.savez_compressed(
        interim_dir / f"phase3_posteriors_{mode}.npz",
        hier_lambda=post_h["lambda_z"].values.reshape(-1, Z),
        hier_b=post_h["b_z"].values.reshape(-1, Z),
        hier_mmax=post_h["mmax_z"].values.reshape(-1, Z),
        hier_mu_c=post_h["mu_c_e"].values.reshape(-1, E),
        hier_sigma_c=post_h["sigma_c"].values.ravel(),
        base_lambda=post_b["lambda_z"].values.reshape(-1, Z),
        base_b=post_b["b_z"].values.reshape(-1, Z),
        train_lambda=post_tr["lambda_z"].values.reshape(-1, Z),
        train_b=post_tr["b_z"].values.reshape(-1, Z),
        train_mmax=post_tr["mmax_z"].values.reshape(-1, Z),
        reas_lambda=post_re["lambda_z"].values.reshape(-1, Z),
        reas_b=post_re["b_z"].values.reshape(-1, Z),
        reas_mmax=post_re["mmax_z"].values.reshape(-1, Z),
        etas_mu_yr=post_et["mu_yr"].values.ravel(),
        etas_k0=post_et["k0"].values.ravel(),
        etas_branch=post_et["branching_ratio"].values.ravel(),
        etas_alpha=post_et["alpha"].values.ravel(),
        etas_c=post_et["c_days"].values.ravel(),
        etas_p=post_et["p_omori"].values.ravel(),
        etas_d0=post_et["d0_km"].values.ravel(),
        etas_q=post_et["q_spatial"].values.ravel(),
        etas_train_mu_yr=post_et_tr["mu_yr"].values.ravel(),
        etas_train_k0=post_et_tr["k0"].values.ravel(),
        etas_train_branch=post_et_tr["branching_ratio"].values.ravel(),
        etas_train_alpha=post_et_tr["alpha"].values.ravel(),
        etas_train_c=post_et_tr["c_days"].values.ravel(),
        etas_train_p=post_et_tr["p_omori"].values.ravel(),
        ll_hier=ll_hier,
        ll_base=ll_base,
        counts_zem=data_full["counts_zem"],
    )

    (res_dir / "classical_baseline.json").write_text(
        json.dumps(
            {
                "weichert_full": weichert_full,
                "weichert_train_pre2015": weichert_train,
                "sites_hazard": classical_full,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "mode": mode,
        "prior_predictive_checks": ppc_prior,
        "equivalence_verification": equiv_check,
        "mcmc_diagnostics": {
            "gamma_poisson_baseline": diag_base,
            "hierarchical_truncated_gr": diag_hier,
            "hierarchical_pre2015_train": diag_train,
            "hierarchical_reasenberg": diag_reas,
        },
        "hierarchical_posterior_summary": _extract_posterior_summary(idata_hier, [z.zone_id for z in zones]),
        "gamma_poisson_posterior_summary": _extract_posterior_summary(idata_base, [z.zone_id for z in zones]),
        "etas_posterior_full": etas_summary_full,
        "etas_posterior_train_pre2015": etas_summary_train,
        "bpt_mht_renewal_multipliers": bpt_multipliers,
        "sbc_calibration": sbc_res,
        "classical_kathmandu_pga475_g": classical_full["Kathmandu"]["pga_475_mean_curve"],
        "classical_kathmandu_pga2475_g": classical_full["Kathmandu"]["pga_2475_mean_curve"],
    }
    (res_dir / "phase3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Phase 3 complete (%s): Hier Rhat_max=%.4f, ESS_bulk_min=%.0f, Div=%d, Equivalence diff=%.2f%%",
        mode,
        diag_hier["max_rhat"],
        diag_hier["min_ess_bulk"],
        diag_hier["n_divergences"],
        100.0 * equiv_check["rel_diff_pga475"],
    )
    return summary
