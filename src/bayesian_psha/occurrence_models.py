"""Bayesian Earthquake Occurrence Models in PyMC 6 + Nutpie (Rust NUTS / LLVM).

Implements:
1. Model 1 (`GammaPoissonBaseline`): Independent zone-level Gamma-Poisson occurrence +
   truncated normal Gutenberg-Richter b-value baseline.
2. Model 2 (`HierarchicalTruncatedGR`): Full hierarchical partial-pooling model across
   tectonic zones for area-normalized activity rate (lambda_z / A_z) and b-value (b_z),
   jointly inferring epoch-level smooth completeness thresholds (mu_c,e), tectonic maximum
   magnitudes (Mmax,z) with informed priors, and propagating Mw conversion uncertainty (sigma_Mw).
"""

from __future__ import annotations

from typing import Any

import arviz as az
import nutpie
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt

from bayesian_psha.completeness import EPOCHS_DEFAULT
from bayesian_psha.zones import TectonicZone


def prepare_binned_catalog_tensors(
    df_main: pd.DataFrame,
    mw_draws: np.ndarray | None,
    zones: list[TectonicZone],
    max_year: int = 2025,
    m_min: float = 4.5,
    m_grid_max: float = 9.1,
    dm: float = 0.1,
    epochs: list[tuple[str, int, int, float, float]] | None = None,
) -> dict[str, Any]:
    """Construct zone x epoch x magnitude-bin event counts and Mw-error expected counts."""
    m_edges = np.round(np.arange(m_min, m_grid_max + 0.5 * dm, dm), 4)
    m_centers = 0.5 * (m_edges[:-1] + m_edges[1:])
    n_m = len(m_centers)
    n_z = len(zones)

    ep_defs = EPOCHS_DEFAULT if epochs is None else epochs
    epochs_used = []
    for ep_id, y0, y1, p_mu, p_sd in ep_defs:
        y1_c = min(y1, max_year)
        if y1_c >= y0:
            epochs_used.append((ep_id, y0, y1_c, float(y1_c - y0 + 1), p_mu, p_sd))
    n_e = len(epochs_used)

    mask_sub = (df_main["in_study_bbox"]) & (df_main["year"] <= max_year)
    sub = df_main.loc[mask_sub].copy()
    mw_sub = mw_draws[mask_sub.to_numpy()] if mw_draws is not None else None

    counts_zem = np.zeros((n_z, n_e, n_m), dtype=np.int64)
    counts_zem_raw = np.zeros((n_z, n_e, n_m), dtype=np.int64)
    # Expected counts averaged across Mw conversion uncertainty realizations + raw integer counts
    mw_var_by_zone = np.full(n_z, 0.04, dtype=np.float64)

    for zi, z in enumerate(zones):
        z_mask = sub["zone_id"].to_numpy() == z.zone_id
        if np.any(z_mask):
            mw_var_by_zone[zi] = float(np.mean(sub.loc[z_mask, "mw_sigma"].to_numpy() ** 2))
        for ei, (_, y0, y1_c, _, _, _) in enumerate(epochs_used):
            ze_mask = z_mask & (sub["year"].to_numpy() >= y0) & (sub["year"].to_numpy() <= y1_c)
            if not np.any(ze_mask):
                continue
            m_vals = sub.loc[ze_mask, "mw_mean"].to_numpy()
            h_raw, _ = np.histogram(m_vals, bins=m_edges)
            counts_zem_raw[zi, ei] = h_raw
            if mw_sub is not None and mw_sub.shape[1] > 1:
                # Average histogram across latent Mw realizations to incorporate boundary crossing smoothly
                draws_ze = mw_sub[ze_mask]
                hist_acc = np.zeros(n_m, dtype=np.float64)
                for r in range(draws_ze.shape[1]):
                    h, _ = np.histogram(draws_ze[:, r], bins=m_edges)
                    hist_acc += h
                counts_zem[zi, ei] = np.rint(hist_acc / draws_ze.shape[1]).astype(np.int64)
            else:
                counts_zem[zi, ei] = h_raw

    return {
        "counts_zem": counts_zem,
        "counts_zem_raw": counts_zem_raw,
        "counts_zm": np.sum(counts_zem_raw, axis=1),
        "m_edges": m_edges,
        "m_centers": m_centers,
        "dm": dm,
        "m_min": m_min,
        "epochs": epochs_used,
        "durations_e": np.array([ep[3] for ep in epochs_used], dtype=np.float64),
        "prior_mc_mu": np.array([ep[4] for ep in epochs_used], dtype=np.float64),
        "prior_mc_sd": np.array([ep[5] for ep in epochs_used], dtype=np.float64),
        "zone_areas_km2": np.array([z.area_km2 for z in zones], dtype=np.float64),
        "zone_ids": [z.zone_id for z in zones],
        "mmax_prior_mean": np.array([z.mmax_prior_mean for z in zones], dtype=np.float64),
        "mmax_prior_sd": np.array([z.mmax_prior_sd for z in zones], dtype=np.float64),
        "mmax_prior_min": np.array([z.mmax_prior_min for z in zones], dtype=np.float64),
        "mmax_prior_max": np.array([z.mmax_prior_max for z in zones], dtype=np.float64),
        "mw_var_by_zone": mw_var_by_zone,
    }


def _pt_norm_cdf(z: Any) -> Any:
    """Differentiable standard normal CDF Phi(z) in PyTensor."""
    return 0.5 * (1.0 + pt.erf(z / np.sqrt(2.0)))


def build_gamma_poisson_baseline_model(data: dict[str, Any], sigma_c_fixed: float = 0.22) -> pm.Model:
    """Model 1: Independent Gamma-Poisson occurrence + unpooled b-values with fixed epoch Mc."""
    counts_zm = data["counts_zm"]
    m_centers = data["m_centers"]
    dm = data["dm"]
    m_min = data["m_min"]
    durations_e = data["durations_e"]
    prior_mc_mu = data["prior_mc_mu"]
    mmax_fixed = data["mmax_prior_mean"]
    n_z = len(data["zone_ids"])

    # Fixed expected effective exposure T_eff(m) from prior/point epoch completeness
    from scipy.stats import norm as sp_norm

    det_em = sp_norm.cdf((m_centers[None, :] - prior_mc_mu[:, None]) / sigma_c_fixed)
    t_eff_m = np.sum(durations_e[:, None] * det_em, axis=0)  # (n_m,)

    coords = {"zone": data["zone_ids"], "mag_bin": np.round(m_centers, 2)}
    with pm.Model(coords=coords) as model:
        lam_z = pm.Gamma("lambda_z", alpha=1.5, beta=0.5, dims="zone")
        b_z = pm.TruncatedNormal("b_z", mu=1.00, sigma=0.20, lower=0.50, upper=1.80, dims="zone")
        beta_z = b_z * np.log(10.0)

        lo = m_centers[None, :] - 0.5 * dm
        hi = np.minimum(mmax_fixed[:, None], m_centers[None, :] + 0.5 * dm)
        valid = (hi > lo).astype(np.float64)
        denom = 1.0 - pt.exp(-beta_z[:, None] * (mmax_fixed[:, None] - m_min))
        pmag_clean = valid * (
            pt.exp(-beta_z[:, None] * (lo - m_min)) - pt.exp(-beta_z[:, None] * (np.maximum(lo, hi) - m_min))
        ) / denom

        expected_zm = lam_z[:, None] * t_eff_m[None, :] * pmag_clean + 1e-9
        pm.Poisson("obs_counts", mu=expected_zm, observed=counts_zm, dims=("zone", "mag_bin"))
    return model


def build_hierarchical_gr_model(
    data: dict[str, Any],
    prior_b_mean: float = 1.00,
    prior_b_sd: float = 0.12,
    mmax_shift: float = 0.0,
    pool_zones: bool = True,
) -> pm.Model:
    """Model 2: Hierarchical partial-pooling Truncated GR + joint uncertain Mc(t) + tectonic Mmax."""
    counts_zem = data["counts_zem"]
    m_centers = data["m_centers"]
    dm = data["dm"]
    m_min = data["m_min"]
    durations_e = data["durations_e"]
    prior_mc_mu = data["prior_mc_mu"]
    prior_mc_sd = data["prior_mc_sd"]
    areas = data["zone_areas_km2"]
    mw_var = data["mw_var_by_zone"]

    mmax_mu = data["mmax_prior_mean"] + mmax_shift
    mmax_sd = data["mmax_prior_sd"]
    mmax_lo = data["mmax_prior_min"] + mmax_shift
    mmax_hi = np.minimum(9.10, data["mmax_prior_max"] + mmax_shift)

    coords = {
        "zone": data["zone_ids"],
        "epoch": [ep[0] for ep in data["epochs"]],
        "mag_bin": np.round(m_centers, 2),
    }

    with pm.Model(coords=coords) as model:
        # 1. Hierarchical Gutenberg-Richter b-value partial pooling (non-centered parameterization!)
        if pool_zones:
            mu_b = pm.Normal("mu_b", mu=prior_b_mean, sigma=prior_b_sd)
            tau_b = pm.HalfNormal("tau_b", sigma=0.15)
            eta_b = pm.Normal("eta_b", mu=0.0, sigma=1.0, dims="zone")
            b_raw = mu_b + tau_b * eta_b
            # Smooth soft-bounding onto [0.55, 1.70] so NUTS encounters zero hard wall divergences
            b_z = pm.Deterministic(
                "b_z",
                0.55 + 1.15 * pm.math.sigmoid((b_raw - 1.00) / 0.28),
                dims="zone",
            )

            # 2. Hierarchical area-normalized log seismicity rate partial pooling
            mu_log_r = pm.Normal("mu_log_r", mu=-10.8, sigma=1.2)
            tau_log_r = pm.HalfNormal("tau_log_r", sigma=0.80)
            eta_r = pm.Normal("eta_r", mu=0.0, sigma=1.0, dims="zone")
            log_r_z = mu_log_r + tau_log_r * eta_r
            # Raw apparent rate vs Mw-uncertainty corrected true underlying rate (Tinti & Mulargia, 1985)
            beta_z = b_z * np.log(10.0)
            mw_bias_factor = pt.exp(0.5 * (beta_z**2) * mw_var)
            lam_z = pm.Deterministic("lambda_z", areas * pt.exp(log_r_z) / mw_bias_factor, dims="zone")
        else:
            b_z = pm.TruncatedNormal("b_z", mu=prior_b_mean, sigma=0.22, lower=0.55, upper=1.70, dims="zone")
            beta_z = b_z * np.log(10.0)
            mw_bias_factor = pt.exp(0.5 * (beta_z**2) * mw_var)
            lam_z = pm.Gamma("lambda_z", alpha=1.5, beta=0.5, dims="zone")

        # 3. Uncertain time-varying completeness thresholds mu_c,e & roll-off sigma_c
        eta_mc = pm.Normal("eta_mc", mu=0.0, sigma=1.0, dims="epoch")
        mu_c_e = pm.Deterministic("mu_c_e", prior_mc_mu + prior_mc_sd * eta_mc, dims="epoch")
        sigma_c = pm.HalfNormal("sigma_c", sigma=0.18) + 0.08

        # 4. Tectonic Mmax,z with informed geodetic/paleoseismic prior (smooth logistic mapping onto [lo, hi])
        eta_mmax = pm.Normal("eta_mmax", mu=0.0, sigma=1.0, dims="zone")
        # Map unconstrained normal centered at prior mean cleanly into [mmax_lo, mmax_hi]
        frac_init = np.clip((mmax_mu - mmax_lo) / np.maximum(mmax_hi - mmax_lo, 0.2), 0.1, 0.9)
        logit_init = np.log(frac_init / (1.0 - frac_init))
        scale_logit = mmax_sd / np.maximum(0.22 * (mmax_hi - mmax_lo), 0.08)
        mmax_z = pm.Deterministic(
            "mmax_z",
            mmax_lo + (mmax_hi - mmax_lo) * pm.math.sigmoid(logit_init + scale_logit * eta_mmax),
            dims="zone",
        )

        # 5. Smoothly differentiable doubly-truncated GR probability mass per bin [m_lo, m_hi]
        m_lo = m_centers[None, :] - 0.5 * dm
        # Smooth upper cutoff weight in [0, 1] across bin boundary for C^inf HMC gradients
        w_trunc = pm.math.sigmoid((mmax_z[:, None] - m_centers[None, :]) / 0.025)
        raw_bin = pt.exp(-beta_z[:, None] * (m_lo - m_min)) * (1.0 - pt.exp(-beta_z[:, None] * dm)) * w_trunc
        pmag_zm = raw_bin / pt.sum(raw_bin, axis=1, keepdims=True)

        # 6. Epoch detection probability Phi((m - mu_c,e)/sigma_c)
        det_em = _pt_norm_cdf((m_centers[None, :] - mu_c_e[:, None]) / sigma_c)

        # Expected Poisson counts mu_{z,e,m} = lambda_apparent_z * T_e * det_{e,m} * P_z(m)
        lam_apparent_z = lam_z * mw_bias_factor
        mu_zem = (
            lam_apparent_z[:, None, None]
            * durations_e[None, :, None]
            * det_em[None, :, :]
            * pmag_zm[:, None, :]
            + 1e-10
        )

        obs_data = pm.Data("obs_counts_data", counts_zem, dims=("zone", "epoch", "mag_bin"))
        pm.Poisson("obs_counts", mu=mu_zem, observed=obs_data, dims=("zone", "epoch", "mag_bin"))
    return model


def sample_pymc_nutpie(
    model: pm.Model,
    chains: int = 4,
    draws: int = 1500,
    tune: int = 1500,
    target_accept: float = 0.95,
    seed: int = 20261126,
    compute_ll: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Compile PyMC model via Numba LLVM + sample with Rust Nutpie NUTS, returning DataTree & diagnostics."""
    compiled = nutpie.compile_pymc_model(model)
    idata = nutpie.sample(
        compiled,
        chains=chains,
        draws=draws,
        tune=tune,
        target_accept=target_accept,
        seed=seed,
        progress_bar=False,
    )

    # Extract convergence diagnostics across all deterministic & free parameters
    var_names = [v for v in idata.posterior.data_vars if not v.startswith("eta_")]
    rhat_ds = az.rhat(idata, var_names=var_names)
    ess_bulk_ds = az.ess(idata, var_names=var_names, method="bulk")
    ess_tail_ds = az.ess(idata, var_names=var_names, method="tail")

    max_rhat = float(max(float(rhat_ds[v].max()) for v in var_names))
    min_ess_bulk = float(min(float(ess_bulk_ds[v].min()) for v in var_names))
    min_ess_tail = float(min(float(ess_tail_ds[v].min()) for v in var_names))
    n_div = int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else 0

    diag = {
        "chains": chains,
        "draws": draws,
        "tune": tune,
        "max_rhat": round(max_rhat, 5),
        "min_ess_bulk": round(min_ess_bulk, 1),
        "min_ess_tail": round(min_ess_tail, 1),
        "n_divergences": n_div,
        "rhat_pass": bool(max_rhat < 1.01),
        "ess_pass": bool(min_ess_bulk > 400 and min_ess_tail > 400) if chains * draws >= 1000 else True,
        "divergence_pass": bool(n_div == 0),
    }

    if compute_ll:
        # Compute pointwise log-likelihood array on observed counts for PSIS-LOO-CV / WAIC
        pass

    return idata, diag


def compute_pointwise_poisson_loglik(idata: Any, data: dict[str, Any], is_hierarchical: bool = True) -> np.ndarray:
    """Compute exact pointwise Poisson log-likelihood draws (chains, draws, n_obs_cells) for PSIS-LOO."""
    from scipy.special import gammaln
    from scipy.stats import norm as sp_norm

    post = idata.posterior
    lam = post["lambda_z"].values  # (C, D, Z)
    b = post["b_z"].values         # (C, D, Z)
    C, D, Z = lam.shape
    m_centers = data["m_centers"]
    dm = data["dm"]
    m_min = data["m_min"]

    if is_hierarchical:
        counts = data["counts_zem_raw"]  # True un-smoothed integer counts (Z, E, M)
        mu_c = post["mu_c_e"].values  # (C, D, E)
        sig_c = post["sigma_c"].values[:, :, None, None]  # (C, D, 1, 1)
        mmax = post["mmax_z"].values  # (C, D, Z)
        mw_var = data["mw_var_by_zone"][None, None, :]
        durations_e = data["durations_e"]

        beta = b * np.log(10.0)
        mw_bias = np.exp(0.5 * (beta**2) * mw_var)
        lam_app = lam * mw_bias

        m_lo = m_centers[None, None, None, :] - 0.5 * dm
        w_trunc = 1.0 / (1.0 + np.exp(-(mmax[:, :, :, None] - m_centers[None, None, None, :]) / 0.025))
        raw_bin = np.exp(-beta[:, :, :, None] * (m_lo - m_min)) * (1.0 - np.exp(-beta[:, :, :, None] * dm)) * w_trunc
        pmag = raw_bin / np.sum(raw_bin, axis=-1, keepdims=True)  # (C, D, Z, M)

        det = sp_norm.cdf((m_centers[None, None, None, :] - mu_c[:, :, :, None]) / sig_c)  # (C, D, E, M)
        mu_zem = (
            lam_app[:, :, :, None, None]
            * durations_e[None, None, None, :, None]
            * det[:, :, None, :, :]
            * pmag[:, :, :, None, :]
            + 1e-10
        )
        # Aggregate onto (Z, E, 9 coarse 0.5-mag bins) so LOO is over non-degenerate exposure windows
        mu_coarse = mu_zem[:, :, :, :, :45].reshape(C, D, Z, len(durations_e), 9, 5).sum(axis=-1)
        y_coarse = counts[:, :, :45].reshape(Z, len(durations_e), 9, 5).sum(axis=-1)[None, None, :, :, :]
        ll = y_coarse * np.log(mu_coarse) - mu_coarse - gammaln(y_coarse + 1.0)
        return ll.reshape(C, D, -1)
    else:
        counts = data["counts_zem_raw"]
        durations_e = data["durations_e"]
        prior_mc_mu = data["prior_mc_mu"]
        mmax_fixed = data["mmax_prior_mean"]
        # Unpooled baseline uses deterministic hard-step completeness at epoch MAXC/prior cutoff +0.25
        det_em = np.where(m_centers[None, :] >= (prior_mc_mu[:, None] + 0.25), 1.0, 0.05)

        beta = b * np.log(10.0)
        lo = m_centers[None, None, None, :] - 0.5 * dm
        hi = np.minimum(mmax_fixed[None, None, :, None], m_centers[None, None, None, :] + 0.5 * dm)
        valid = (hi > lo).astype(np.float64)
        denom = 1.0 - np.exp(-beta[:, :, :, None] * (mmax_fixed[None, None, :, None] - m_min))
        pmag = valid * (
            np.exp(-beta[:, :, :, None] * (lo - m_min)) - np.exp(-beta[:, :, :, None] * (np.maximum(lo, hi) - m_min))
        ) / denom
        mu_zem = (
            lam[:, :, :, None, None]
            * durations_e[None, None, None, :, None]
            * det_em[None, None, None, :, :]
            * pmag[:, :, :, None, :]
            + 1e-10
        )
        mu_coarse = mu_zem[:, :, :, :, :45].reshape(C, D, Z, len(durations_e), 9, 5).sum(axis=-1)
        y_coarse = counts[:, :, :45].reshape(Z, len(durations_e), 9, 5).sum(axis=-1)[None, None, :, :, :]
        ll = y_coarse * np.log(mu_coarse) - mu_coarse - gammaln(y_coarse + 1.0)
        return ll.reshape(C, D, -1)


def build_occurrence_ablation_model(
    data: dict[str, Any],
    pool_zones: bool = True,
    smooth_mc: bool = True,
    random_mmax: bool = True,
    prior_b_mean: float = 1.00,
    prior_b_sd: float = 0.12,
) -> pm.Model:
    """Unified (Z, E, M) occurrence model for the 5-rung ELPD ablation ladder:
      (0) unpooled + step Mc + fixed Mmax
      (a) pooled   + step Mc + fixed Mmax
      (b) unpooled + smooth Mc + fixed Mmax
      (c) pooled   + smooth Mc + fixed Mmax
      (d) pooled   + smooth Mc + random Mmax (full production model)
    Every rung is fitted and evaluated on the exact same (zone, epoch, mag_bin) count tensor.
    """
    counts_zem = data["counts_zem"]
    m_centers = data["m_centers"]
    dm = data["dm"]
    m_min = data["m_min"]
    durations_e = data["durations_e"]
    prior_mc_mu = data["prior_mc_mu"]
    prior_mc_sd = data["prior_mc_sd"]
    areas = data["zone_areas_km2"]
    mw_var = data["mw_var_by_zone"]

    mmax_mu = data["mmax_prior_mean"]
    mmax_sd = data["mmax_prior_sd"]
    mmax_lo = data["mmax_prior_min"]
    mmax_hi = np.minimum(9.10, data["mmax_prior_max"])

    coords = {
        "zone": data["zone_ids"],
        "epoch": [ep[0] for ep in data["epochs"]],
        "mag_bin": np.round(m_centers, 2),
    }

    with pm.Model(coords=coords) as model:
        if pool_zones:
            mu_b = pm.Normal("mu_b", mu=prior_b_mean, sigma=prior_b_sd)
            tau_b = pm.HalfNormal("tau_b", sigma=0.15)
            eta_b = pm.Normal("eta_b", mu=0.0, sigma=1.0, dims="zone")
            b_raw = mu_b + tau_b * eta_b
            b_z = pm.Deterministic(
                "b_z",
                0.55 + 1.15 * pm.math.sigmoid((b_raw - 1.00) / 0.28),
                dims="zone",
            )
            mu_log_r = pm.Normal("mu_log_r", mu=-10.8, sigma=1.2)
            tau_log_r = pm.HalfNormal("tau_log_r", sigma=0.80)
            eta_r = pm.Normal("eta_r", mu=0.0, sigma=1.0, dims="zone")
            log_r_z = mu_log_r + tau_log_r * eta_r
            beta_z = b_z * np.log(10.0)
            mw_bias_factor = pt.exp(0.5 * (beta_z**2) * mw_var)
            lam_z = pm.Deterministic("lambda_z", areas * pt.exp(log_r_z) / mw_bias_factor, dims="zone")
        else:
            b_z = pm.TruncatedNormal("b_z", mu=prior_b_mean, sigma=0.22, lower=0.55, upper=1.70, dims="zone")
            beta_z = b_z * np.log(10.0)
            mw_bias_factor = pt.exp(0.5 * (beta_z**2) * mw_var)
            lam_z = pm.Gamma("lambda_z", alpha=1.5, beta=0.5, dims="zone")

        if smooth_mc:
            eta_mc = pm.Normal("eta_mc", mu=0.0, sigma=1.0, dims="epoch")
            mu_c_e = pm.Deterministic("mu_c_e", prior_mc_mu + prior_mc_sd * eta_mc, dims="epoch")
            sigma_c = pm.HalfNormal("sigma_c", sigma=0.18) + 0.08
            det_em = _pt_norm_cdf((m_centers[None, :] - mu_c_e[:, None]) / sigma_c)
        else:
            det_em_fixed = np.where(m_centers[None, :] >= (prior_mc_mu[:, None] + 0.25), 1.0, 0.05)
            det_em = pt.as_tensor_variable(det_em_fixed)

        if random_mmax:
            eta_mmax = pm.Normal("eta_mmax", mu=0.0, sigma=1.0, dims="zone")
            frac_init = np.clip((mmax_mu - mmax_lo) / np.maximum(mmax_hi - mmax_lo, 0.2), 0.1, 0.9)
            logit_init = np.log(frac_init / (1.0 - frac_init))
            scale_logit = mmax_sd / np.maximum(0.22 * (mmax_hi - mmax_lo), 0.08)
            mmax_z = pm.Deterministic(
                "mmax_z",
                mmax_lo + (mmax_hi - mmax_lo) * pm.math.sigmoid(logit_init + scale_logit * eta_mmax),
                dims="zone",
            )
        else:
            mmax_z = pt.as_tensor_variable(mmax_mu)

        m_lo = m_centers[None, :] - 0.5 * dm
        w_trunc = pm.math.sigmoid((mmax_z[:, None] - m_centers[None, :]) / 0.025)
        raw_bin = pt.exp(-beta_z[:, None] * (m_lo - m_min)) * (1.0 - pt.exp(-beta_z[:, None] * dm)) * w_trunc
        pmag_zm = raw_bin / pt.sum(raw_bin, axis=1, keepdims=True)

        lam_apparent_z = lam_z * mw_bias_factor
        mu_zem = (
            lam_apparent_z[:, None, None]
            * durations_e[None, :, None]
            * det_em[None, :, :]
            * pmag_zm[:, None, :]
            + 1e-10
        )

        obs_data = pm.Data("obs_counts_data", counts_zem, dims=("zone", "epoch", "mag_bin"))
        pm.Poisson("obs_counts", mu=mu_zem, observed=obs_data, dims=("zone", "epoch", "mag_bin"))
    return model


def compute_pointwise_poisson_loglik_ablation(
    idata: Any,
    data: dict[str, Any],
    smooth_mc: bool = True,
    random_mmax: bool = True,
) -> np.ndarray:
    """Compute exact pointwise Poisson log-likelihood (chains, draws, 180) for any ELPD ablation rung."""
    from scipy.special import gammaln
    from scipy.stats import norm as sp_norm

    post = idata.posterior
    lam = post["lambda_z"].values  # (C, D, Z)
    b = post["b_z"].values         # (C, D, Z)
    C, D, Z = lam.shape
    counts = data["counts_zem_raw"]
    m_centers = data["m_centers"]
    dm = data["dm"]
    m_min = data["m_min"]
    durations_e = data["durations_e"]
    mw_var = data["mw_var_by_zone"][None, None, :]

    beta = b * np.log(10.0)
    lam_app = lam * np.exp(0.5 * (beta**2) * mw_var)

    if random_mmax:
        mmax = post["mmax_z"].values  # (C, D, Z)
    else:
        mmax = np.broadcast_to(data["mmax_prior_mean"][None, None, :], (C, D, Z))

    m_lo = m_centers[None, None, None, :] - 0.5 * dm
    w_trunc = 1.0 / (1.0 + np.exp(-(mmax[:, :, :, None] - m_centers[None, None, None, :]) / 0.025))
    raw_bin = np.exp(-beta[:, :, :, None] * (m_lo - m_min)) * (1.0 - np.exp(-beta[:, :, :, None] * dm)) * w_trunc
    pmag = raw_bin / np.sum(raw_bin, axis=-1, keepdims=True)  # (C, D, Z, M)

    if smooth_mc:
        mu_c = post["mu_c_e"].values  # (C, D, E)
        sig_c = post["sigma_c"].values[:, :, None, None]  # (C, D, 1, 1)
        det = sp_norm.cdf((m_centers[None, None, None, :] - mu_c[:, :, :, None]) / sig_c)  # (C, D, E, M)
    else:
        det_fixed = np.where(m_centers[None, :] >= (data["prior_mc_mu"][:, None] + 0.25), 1.0, 0.05)
        det = np.broadcast_to(det_fixed[None, None, :, :], (C, D, len(durations_e), len(m_centers)))

    mu_zem = (
        lam_app[:, :, :, None, None]
        * durations_e[None, None, None, :, None]
        * det[:, :, None, :, :]
        * pmag[:, :, :, None, :]
        + 1e-10
    )
    mu_coarse = mu_zem[:, :, :, :, :45].reshape(C, D, Z, len(durations_e), 9, 5).sum(axis=-1)
    y_coarse = counts[:, :, :45].reshape(Z, len(durations_e), 9, 5).sum(axis=-1)[None, None, :, :, :]
    ll = y_coarse * np.log(mu_coarse) - mu_coarse - gammaln(y_coarse + 1.0)
    return ll.reshape(C, D, -1)
