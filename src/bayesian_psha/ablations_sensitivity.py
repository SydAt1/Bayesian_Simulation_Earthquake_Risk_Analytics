"""Single-Source Uncertainty Ablations & Comprehensive Sensitivity Analyses (Phase 5)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from bayesian_psha.classical_psha import (
    compute_site_annual_exceedance_rates,
    discretize_zones,
    interpolate_return_period_iml,
    pack_zone_grids,
)
from bayesian_psha.gmm import default_regime_gmm_weights
from bayesian_psha.occurrence_models import (
    build_hierarchical_gr_model,
    prepare_binned_catalog_tensors,
    sample_pymc_nutpie,
)
from bayesian_psha.simulation import evaluate_posterior_site_curves_parallel, sample_gmm_weight_ensemble
from bayesian_psha.sobol_analysis import build_perturbed_geometry_banks
from bayesian_psha.zones import TectonicZone


def _summarize_ensemble_pga(
    site_info: dict[str, float],
    iml_grid: np.ndarray,
    ln_iml: np.ndarray,
    lam_arr: np.ndarray,
    b_arr: np.ndarray,
    mmax_arr: np.ndarray,
    gw_arr: np.ndarray,
    geom_idx: np.ndarray,
    banks: list[dict[str, np.ndarray]],
) -> dict[str, Any]:
    n_d = lam_arr.shape[0]
    rates_all = np.empty((n_d, len(iml_grid)), dtype=np.float64)

    for g_id in np.unique(geom_idx):
        mask = geom_idx == g_id
        bk = banks[int(g_id)]
        rates_all[mask] = evaluate_posterior_site_curves_parallel(
            site_info["lat"],
            site_info["lon"],
            site_info["vs30"],
            site_info["z1p0"],
            site_info["z2p5"],
            0,
            ln_iml,
            np.ascontiguousarray(lam_arr[mask]),
            np.ascontiguousarray(b_arr[mask]),
            np.ascontiguousarray(mmax_arr[mask]),
            np.ascontiguousarray(gw_arr[mask]),
            bk["lats"],
            bk["lons"],
            bk["weights"],
            bk["offsets"],
            bk["counts"],
            bk["regimes"],
            bk["rakes"],
            bk["dips"],
            bk["depths"],
        )

    rates_acc = np.mean(rates_all, axis=0)
    p475 = np.array([interpolate_return_period_iml(iml_grid, r, 475.0) for r in rates_all], dtype=np.float64)
    p2475 = np.array([interpolate_return_period_iml(iml_grid, r, 2475.0) for r in rates_all], dtype=np.float64)

    lo90_475 = round(float(np.percentile(p475, 5)), 4)
    hi90_475 = round(float(np.percentile(p475, 95)), 4)
    ci90_475 = round(hi90_475 - lo90_475, 4)
    lo90_2475 = round(float(np.percentile(p2475, 5)), 4)
    hi90_2475 = round(float(np.percentile(p2475, 95)), 4)
    ci90_2475 = round(hi90_2475 - lo90_2475, 4)
    return {
        "pga475_mean_curve_g": round(interpolate_return_period_iml(iml_grid, rates_acc, 475.0), 4),
        "pga475_sample_mean_g": round(float(np.mean(p475)), 4),
        "pga475_ci90_width_g": ci90_475,
        "pga475_ci90_g": [lo90_475, hi90_475],
        "pga2475_mean_curve_g": round(interpolate_return_period_iml(iml_grid, rates_acc, 2475.0), 4),
        "pga2475_ci90_width_g": ci90_2475,
    }


def run_uncertainty_ablations(
    sites: dict[str, dict[str, float]],
    zones: list[TectonicZone],
    iml_grid: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_mu_c: np.ndarray,
    step_deg: float = 0.25,
    n_draws: int = 1500,
    gmm_seed: int = 20261526,
    geom_seed: int = 20261629,
) -> dict[str, Any]:
    """Quantify single-source epistemic ablations on the exact nominal grid (`step_deg`, `n_draws`, `gmm_seed`).

    Anchors `Nominal_Joint_Bayesian` (`delta_phi = 0`) to match `phase4_runner.py` (Table 2 & headline)
    identically, evaluates single-parameter freezes and `All_Point_Estimates` at fixed geometry, and
    separately quantifies adding MHT boundary geometry uncertainty (`delta_phi in [-0.30, +0.30] deg`).
    """
    rng = np.random.default_rng(geom_seed)
    n_use = min(post_lam.shape[0], n_draws)
    idx = np.linspace(0, post_lam.shape[0] - 1, n_use, dtype=int)
    lam_sub = post_lam[idx]
    b_sub = post_b[idx]
    mmax_sub = post_mmax[idx]
    mc_sub = post_mu_c[idx]
    gw_sub = sample_gmm_weight_ensemble(zones, n_use, seed=gmm_seed)

    _, banks = build_perturbed_geometry_banks(zones, step_deg=step_deg)
    # Discrete Gaussian-weighted locking-line geometry draws across [-0.30, -0.15, 0.0, +0.15, +0.30] deg
    geom_draws = rng.choice(5, size=n_use, p=[0.10, 0.25, 0.30, 0.25, 0.10])
    geom_fixed = np.full(n_use, 2, dtype=np.int64)

    lam_mean = np.tile(np.mean(lam_sub, axis=0), (n_use, 1))
    b_mean = np.tile(np.mean(b_sub, axis=0), (n_use, 1))
    mmax_mean = np.tile(np.mean(mmax_sub, axis=0), (n_use, 1))
    gw_mean = np.tile(np.vstack([default_regime_gmm_weights(z.regime) for z in zones]), (n_use, 1, 1))

    # Residual conditional on fixed Mc (project out linear regression of lam_sub and b_sub onto mean(mc_sub))
    mc_scalar = np.mean(mc_sub, axis=1) - float(np.mean(mc_sub))
    mc_var = max(float(np.var(mc_scalar)), 1e-12)
    b_no_mc = b_sub - np.outer(mc_scalar, np.cov(mc_scalar, b_sub, rowvar=False)[0, 1:] / mc_var)
    lam_no_mc = lam_sub - np.outer(mc_scalar, np.cov(mc_scalar, lam_sub, rowvar=False)[0, 1:] / mc_var)
    lam_no_mc = np.maximum(lam_no_mc, 0.05)

    configs = [
        ("Nominal_Joint_Bayesian", lam_sub, b_sub, mmax_sub, gw_sub, geom_fixed),
        ("Freeze_GMM_Weights", lam_sub, b_sub, mmax_sub, gw_mean, geom_fixed),
        ("Freeze_b_Value", lam_sub, b_mean, mmax_sub, gw_sub, geom_fixed),
        ("Freeze_Activity_Rate", lam_mean, b_sub, mmax_sub, gw_sub, geom_fixed),
        ("Freeze_Mc_Coupling", lam_no_mc, b_no_mc, mmax_sub, gw_sub, geom_fixed),
        ("Freeze_Mmax", lam_sub, b_sub, mmax_mean, gw_sub, geom_fixed),
        ("All_Point_Estimates", lam_mean, b_mean, mmax_mean, gw_mean, geom_fixed),
        ("With_Zone_Geometry_Uncertainty", lam_sub, b_sub, mmax_sub, gw_sub, geom_draws),
    ]

    ln_iml = np.log(iml_grid)
    out: dict[str, Any] = {}
    for sname, sinfo in sites.items():
        site_ab: dict[str, Any] = {}
        base_res = None
        for cname, la, ba, ma, gwa, gea in configs:
            res = _summarize_ensemble_pga(sinfo, iml_grid, ln_iml, la, ba, ma, gwa, gea, banks)
            if base_res is None:
                base_res = res
                res["mean_shift_pct_475"] = 0.0
                res["ci90_width_change_pct_475"] = 0.0
            else:
                res["mean_shift_pct_475"] = round(
                    100.0 * (res["pga475_mean_curve_g"] - base_res["pga475_mean_curve_g"]) / max(base_res["pga475_mean_curve_g"], 1e-6),
                    2,
                )
                res["ci90_width_change_pct_475"] = round(
                    100.0 * (res["pga475_ci90_width_g"] - base_res["pga475_ci90_width_g"]) / max(base_res["pga475_ci90_width_g"], 1e-6),
                    2,
                )
            site_ab[cname] = res

        # Also record reverse contraction when freezing geometry from the geometry-perturbed ensemble
        wg = site_ab["With_Zone_Geometry_Uncertainty"]
        nom = site_ab["Nominal_Joint_Bayesian"]
        wg["freeze_geom_ci90_contraction_pct_475"] = round(
            100.0 * (nom["pga475_ci90_width_g"] - wg["pga475_ci90_width_g"]) / max(wg["pga475_ci90_width_g"], 1e-6),
            2,
        )
        out[sname] = site_ab
    return out


def run_sensitivity_analyses(
    df_cat: pd.DataFrame,
    mw_draws: np.ndarray,
    zones: list[TectonicZone],
    packed_grids: dict[str, np.ndarray],
    sites: dict[str, dict[str, float]],
    iml_grid: np.ndarray,
    p2_summary: dict[str, Any],
    reas_post: tuple[np.ndarray, np.ndarray, np.ndarray],
    base_post: tuple[np.ndarray, np.ndarray, np.ndarray],
    mode: str = "prod",
    seed: int = 20261126,
    gmm_seed: int | None = None,
) -> dict[str, Any]:
    """Evaluate sensitivity across (1) Priors, (2) Mc methods, (3) Declustering, and (4) Mmax bounds."""
    ln_iml = np.log(iml_grid)
    ktm = sites["Kathmandu"]
    dng = sites["Dhangadhi"]
    n_eval = 250 if mode == "smoke" else 1500
    eff_gmm_seed = (seed + 77) if gmm_seed is None else gmm_seed
    gw_eval = sample_gmm_weight_ensemble(zones, n_eval, seed=eff_gmm_seed)

    def _eval_pair(lam_p: np.ndarray, b_p: np.ndarray, mmax_p: np.ndarray) -> dict[str, Any]:
        n_use = min(lam_p.shape[0], n_eval)
        idx = np.linspace(0, lam_p.shape[0] - 1, n_use, dtype=int)
        out_p: dict[str, Any] = {}
        for sn, si in [("Kathmandu", ktm), ("Dhangadhi", dng)]:
            rates = evaluate_posterior_site_curves_parallel(
                si["lat"],
                si["lon"],
                si["vs30"],
                si["z1p0"],
                si["z2p5"],
                0,
                ln_iml,
                np.ascontiguousarray(lam_p[idx]),
                np.ascontiguousarray(b_p[idx]),
                np.ascontiguousarray(mmax_p[idx]),
                np.ascontiguousarray(gw_eval[:n_use]),
                packed_grids["lats"],
                packed_grids["lons"],
                packed_grids["weights"],
                packed_grids["offsets"],
                packed_grids["counts"],
                packed_grids["regimes"],
                packed_grids["rakes"],
                packed_grids["dips"],
                packed_grids["depths"],
            )
            d475 = np.array([interpolate_return_period_iml(iml_grid, r, 475.0) for r in rates])
            d2475 = np.array([interpolate_return_period_iml(iml_grid, r, 2475.0) for r in rates])
            out_p[sn] = {
                "pga475_mean_g": round(interpolate_return_period_iml(iml_grid, np.mean(rates, axis=0), 475.0), 4),
                "pga475_ci90_g": [round(float(np.percentile(d475, 5)), 4), round(float(np.percentile(d475, 95)), 4)],
                "pga2475_mean_g": round(interpolate_return_period_iml(iml_grid, np.mean(rates, axis=0), 2475.0), 4),
                "pga2475_ci90_g": [round(float(np.percentile(d2475, 5)), 4), round(float(np.percentile(d2475, 95)), 4)],
            }
        out_p["regional_b_mean"] = round(float(np.mean(b_p)), 4)
        out_p["regional_lambda_sum"] = round(float(np.mean(np.sum(lam_p, axis=1))), 3)
        return out_p

    df_gk = df_cat[df_cat["is_mainshock_gk"]].reset_index(drop=True)
    mw_gk = mw_draws[df_cat["is_mainshock_gk"].to_numpy()]
    data_gk = prepare_binned_catalog_tensors(df_gk, mw_gk, zones, max_year=2025)

    chains = 2 if mode == "smoke" else 4
    draws = 250 if mode == "smoke" else 600
    Z = len(zones)

    # 1. Reference Baseline vs Prior Sensitivity & Mmax Prior Bounds Sensitivity
    variants: dict[str, Any] = {
        "Reference_Hierarchical_GK": _eval_pair(*base_post),
        "Declustering_Reasenberg_1985": _eval_pair(*reas_post),
    }

    # Undeclustered Poisson fit (demonstrating naive failure to decluster without ETAS)
    data_undecl = prepare_binned_catalog_tensors(df_cat, mw_draws, zones, max_year=2025)
    id_un, _ = sample_pymc_nutpie(
        build_hierarchical_gr_model(data_undecl), chains=chains, draws=draws, tune=draws, seed=seed + 301, compute_ll=False
    )
    variants["Undeclustered_Naive_Poisson"] = _eval_pair(
        id_un.posterior["lambda_z"].values.reshape(-1, Z),
        id_un.posterior["b_z"].values.reshape(-1, Z),
        id_un.posterior["mmax_z"].values.reshape(-1, Z),
    )

    # Prior sensitivity: Diffuse b-prior (sigma=0.35) & Thrust-low b-prior (mu=0.88, sigma=0.10)
    for label, b_mu, b_sd, m_shift, s_off in [
        ("Prior_Diffuse_b_sd0p35", 1.00, 0.35, 0.0, 302),
        ("Prior_LowThrust_b_0p88", 0.88, 0.10, 0.0, 303),
        ("Mmax_Conservative_minus0p35", 1.00, 0.12, -0.35, 304),
        ("Mmax_Supercycle_plus0p35", 1.00, 0.12, +0.35, 305),
    ]:
        id_v, _ = sample_pymc_nutpie(
            build_hierarchical_gr_model(data_gk, prior_b_mean=b_mu, prior_b_sd=b_sd, mmax_shift=m_shift),
            chains=chains,
            draws=draws,
            tune=draws,
            seed=seed + s_off,
            compute_ll=False,
        )
        variants[label] = _eval_pair(
            id_v.posterior["lambda_z"].values.reshape(-1, Z),
            id_v.posterior["b_z"].values.reshape(-1, Z),
            id_v.posterior["mmax_z"].values.reshape(-1, Z),
        )

    # Mc Method Sensitivity: Fix epoch completeness centers to Stepp (1972), MAXC+0.2, and MBS
    mc_rows = p2_summary["mc_comparison_gk"]
    for mc_key, label, s_off in [
        ("mc_stepp", "Mc_Fixed_Stepp1972", 310),
        ("mc_maxc", "Mc_Fixed_MAXC", 311),
        ("mc_mbs", "Mc_Fixed_MBS", 312),
    ]:
        d_mc = dict(data_gk)
        d_mc["prior_mc_mu"] = np.array([float(r[mc_key]) - 0.20 for r in mc_rows], dtype=np.float64)
        d_mc["prior_mc_sd"] = np.full(len(mc_rows), 0.03, dtype=np.float64)
        id_mc, _ = sample_pymc_nutpie(
            build_hierarchical_gr_model(d_mc), chains=chains, draws=draws, tune=draws, seed=seed + s_off, compute_ll=False
        )
        variants[label] = _eval_pair(
            id_mc.posterior["lambda_z"].values.reshape(-1, Z),
            id_mc.posterior["b_z"].values.reshape(-1, Z),
            id_mc.posterior["mmax_z"].values.reshape(-1, Z),
        )

    ref_ktm = variants["Reference_Hierarchical_GK"]["Kathmandu"]["pga475_mean_g"]
    ref_dhg = variants["Reference_Hierarchical_GK"]["Dhangadhi"]["pga475_mean_g"]
    for v in variants.values():
        v["Kathmandu"]["mean_shift_pct_475"] = round(
            100.0 * (v["Kathmandu"]["pga475_mean_g"] - ref_ktm) / max(ref_ktm, 1e-6), 2
        )
        v["Dhangadhi"]["mean_shift_pct_475"] = round(
            100.0 * (v["Dhangadhi"]["pga475_mean_g"] - ref_dhg) / max(ref_dhg, 1e-6), 2
        )

    return variants
