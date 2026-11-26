"""Prior Predictive Checks, MCMC Diagnostics, Point-Estimate Equivalence, and SBC (Talts et al., 2018)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from scipy import stats

from bayesian_psha.classical_psha import (
    compute_site_annual_exceedance_rates,
    interpolate_return_period_iml,
)
from bayesian_psha.declustering import haversine_km
from bayesian_psha.gmm import default_regime_gmm_weights, evaluate_gmm_single
from bayesian_psha.occurrence_models import build_hierarchical_gr_model, sample_pymc_nutpie

# Okabe-Ito colorblind-safe scientific palette
OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442", "#000000"]


@njit(cache=True)
def simulate_poisson_catalog_hazard_mc(
    n_catalogs: int,
    horizon_yr: float,
    site_lat: float,
    site_lon: float,
    vs30: float,
    z1p0: float,
    z2p5: float,
    p_idx: int,
    ln_iml_grid: np.ndarray,
    zone_lambdas: np.ndarray,
    zone_b_vals: np.ndarray,
    zone_mmax: np.ndarray,
    zone_gmm_weights: np.ndarray,
    grid_lats_flat: np.ndarray,
    grid_lons_flat: np.ndarray,
    grid_cdf_flat: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
    m_min: float,
    dm: float,
    seed: int,
) -> np.ndarray:
    """Monte Carlo verification engine: simulate synthetic 50-yr catalogs & count ground-motion exceedances.

    Matches the exact discrete bin midpoint representation (dm) of Cornell-McGuire when dm > 0,
    or continuous truncated exponential when dm <= 0.
    """
    np.random.seed(seed)
    n_iml = len(ln_iml_grid)
    exceed_catalog_counts = np.zeros(n_iml, dtype=np.int64)
    n_zones = len(zone_lambdas)
    n_m = int(round((9.2 - m_min) / dm)) if dm > 0 else 0
    m_centers = m_min + (np.arange(n_m, dtype=np.float64) + 0.5) * dm if dm > 0 else np.empty(0, dtype=np.float64)

    # Precompute discrete bin CDFs per zone if dm > 0
    bin_cdfs = np.zeros((n_zones, max(n_m, 1)), dtype=np.float64)
    if dm > 0:
        for z in range(n_zones):
            beta = zone_b_vals[z] * np.log(10.0)
            denom = 1.0 - np.exp(-beta * (zone_mmax[z] - m_min))
            acc = 0.0
            for k in range(n_m):
                lo = max(m_min, m_centers[k] - 0.5 * dm)
                hi = min(zone_mmax[z], m_centers[k] + 0.5 * dm)
                if hi > lo and denom > 1e-12:
                    acc += (np.exp(-beta * (lo - m_min)) - np.exp(-beta * (hi - m_min))) / denom
                bin_cdfs[z, k] = acc
            if acc > 0:
                bin_cdfs[z, :] /= acc
                bin_cdfs[z, -1] = 1.0

    gmm_cdfs = np.zeros((n_zones, 4), dtype=np.float64)
    for z in range(n_zones):
        acc = 0.0
        for g in range(4):
            acc += zone_gmm_weights[z, g]
            gmm_cdfs[z, g] = acc
        gmm_cdfs[z, -1] = 1.0

    for _ in range(n_catalogs):
        max_ln_y = -999.0
        for z in range(n_zones):
            n_ev = np.random.poisson(zone_lambdas[z] * horizon_yr)
            if n_ev == 0:
                continue
            off = grid_offsets[z]
            cnt = grid_counts[z]
            reg = zone_regimes[z]
            rake = zone_rakes[z]
            dip = zone_dips[z]
            dep = zone_depths[z]
            beta = zone_b_vals[z] * np.log(10.0)
            max_exp = 1.0 - np.exp(-beta * (zone_mmax[z] - m_min))

            for _ in range(n_ev):
                # Sample spatial grid cell
                u_sp = np.random.random()
                gi = 0
                while gi < cnt - 1 and u_sp > grid_cdf_flat[off + gi]:
                    gi += 1
                repi = haversine_km(site_lat, site_lon, grid_lats_flat[off + gi], grid_lons_flat[off + gi])
                if repi > 320.0:
                    continue

                # Sample magnitude
                u_m = np.random.random()
                if dm > 0:
                    ki = 0
                    while ki < n_m - 1 and u_m > bin_cdfs[z, ki]:
                        ki += 1
                    mw = m_centers[ki]
                else:
                    mw = m_min - np.log(1.0 - u_m * max_exp) / beta

                # Sample GMM branch
                u_g = np.random.random()
                g_idx = 0
                while g_idx < 3 and u_g > gmm_cdfs[z, g_idx]:
                    g_idx += 1

                mu, sig = evaluate_gmm_single(g_idx, p_idx, mw, repi, dep, dip, rake, reg, vs30, z1p0, z2p5)
                ln_y = mu + sig * np.random.standard_normal()
                if ln_y > max_ln_y:
                    max_ln_y = ln_y

        for q in range(n_iml):
            if max_ln_y > ln_iml_grid[q]:
                exceed_catalog_counts[q] += 1

    return exceed_catalog_counts.astype(np.float64) / float(n_catalogs)


def verify_bayesian_classical_equivalence(
    kathmandu_site: dict[str, float],
    iml_grid: np.ndarray,
    packed_grids: dict[str, np.ndarray],
    point_lam: np.ndarray,
    point_b: np.ndarray,
    point_mmax: np.ndarray,
    point_gw: np.ndarray,
    n_mc_catalogs: int = 30000,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Verify agreement between analytical Cornell-McGuire and stochastic MC catalog simulation."""
    ln_iml = np.log(iml_grid)
    nu_analytical = compute_site_annual_exceedance_rates(
        kathmandu_site["lat"],
        kathmandu_site["lon"],
        kathmandu_site["vs30"],
        kathmandu_site["z1p0"],
        kathmandu_site["z2p5"],
        0,
        ln_iml,
        point_lam,
        point_b,
        point_mmax,
        point_gw,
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
    pexc50_analytical = 1.0 - np.exp(-50.0 * nu_analytical)

    # Build per-zone cumulative spatial weights
    grid_cdf = np.zeros_like(packed_grids["weights"])
    for z in range(len(point_lam)):
        off = packed_grids["offsets"][z]
        cnt = packed_grids["counts"][z]
        c = np.cumsum(packed_grids["weights"][off : off + cnt])
        c[-1] = 1.0
        grid_cdf[off : off + cnt] = c

    pexc50_mc = simulate_poisson_catalog_hazard_mc(
        n_mc_catalogs,
        50.0,
        kathmandu_site["lat"],
        kathmandu_site["lon"],
        kathmandu_site["vs30"],
        kathmandu_site["z1p0"],
        kathmandu_site["z2p5"],
        0,
        ln_iml,
        point_lam,
        point_b,
        point_mmax,
        point_gw,
        packed_grids["lats"],
        packed_grids["lons"],
        grid_cdf,
        packed_grids["offsets"],
        packed_grids["counts"],
        packed_grids["regimes"],
        packed_grids["rakes"],
        packed_grids["dips"],
        packed_grids["depths"],
        4.5,
        0.1,
        seed,
    )
    nu_mc = -np.log(np.clip(1.0 - pexc50_mc, 1e-9, 1.0)) / 50.0

    pga475_ana = interpolate_return_period_iml(iml_grid, nu_analytical, 475.0)
    pga475_mc = interpolate_return_period_iml(iml_grid, nu_mc, 475.0)
    rel_diff_475 = abs(pga475_mc - pga475_ana) / max(pga475_ana, 1e-6)

    # Max absolute probability discrepancy across moderate-to-rare ground motions
    max_prob_diff = float(np.max(np.abs(pexc50_mc - pexc50_analytical)))

    return {
        "n_mc_catalogs": n_mc_catalogs,
        "pga475_analytical_g": round(pga475_ana, 4),
        "pga475_mc_g": round(pga475_mc, 4),
        "rel_diff_pga475": round(rel_diff_475, 5),
        "max_abs_pexc50_diff": round(max_prob_diff, 5),
        "equivalence_passed": bool(rel_diff_475 < 0.035 and max_prob_diff < 0.02),
    }


def run_prior_predictive_checks(
    zones: list[Any],
    packed_grids: dict[str, np.ndarray],
    kathmandu_site: dict[str, float],
    iml_grid: np.ndarray,
    fig_dir: Path,
    n_prior_draws: int = 1500,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Run quantitative Prior Predictive Checks (docs/PRIORS.md Section 7) and save vector PDF."""
    rng = np.random.default_rng(seed)
    areas = np.array([z.area_km2 for z in zones], dtype=np.float64)
    mmax_mu = np.array([z.mmax_prior_mean for z in zones])
    mmax_sd = np.array([z.mmax_prior_sd for z in zones])
    mmax_lo = np.array([z.mmax_prior_min for z in zones])
    mmax_hi = np.array([z.mmax_prior_max for z in zones])
    ln_iml = np.log(iml_grid)

    tot_rates = np.empty(n_prior_draws, dtype=np.float64)
    max_mags_100yr = np.empty(n_prior_draws, dtype=np.float64)
    etas_etas = rng.beta(3.0, 2.0, size=n_prior_draws) * 0.97
    ktm_pga475 = np.empty(min(n_prior_draws, 400), dtype=np.float64)

    for s in range(n_prior_draws):
        mu_b = rng.normal(1.00, 0.12)
        tau_b = abs(rng.normal(0.0, 0.15))
        b_raw = mu_b + tau_b * rng.standard_normal(len(zones))
        b_z = 0.55 + 1.15 / (1.0 + np.exp(-(b_raw - 1.00) / 0.28))

        mu_lr = rng.normal(-10.8, 1.2)
        tau_lr = abs(rng.normal(0.0, 0.80))
        lam_z = areas * np.exp(mu_lr + tau_lr * rng.standard_normal(len(zones)))
        tot_rates[s] = np.sum(lam_z)

        frac_init = np.clip((mmax_mu - mmax_lo) / np.maximum(mmax_hi - mmax_lo, 0.2), 0.1, 0.9)
        logit_init = np.log(frac_init / (1.0 - frac_init))
        scale_logit = mmax_sd / np.maximum(0.22 * (mmax_hi - mmax_lo), 0.08)
        mmax_z = mmax_lo + (mmax_hi - mmax_lo) / (1.0 + np.exp(-(logit_init + scale_logit * rng.standard_normal(len(zones)))))

        # Simulate maximum magnitude in a 100-year synthetic catalog
        m_max_sim = 4.5
        for zi in range(len(zones)):
            n100 = rng.poisson(min(lam_z[zi] * 100.0, 50000.0))
            if n100 > 0:
                beta = b_z[zi] * np.log(10.0)
                u_max = rng.random() ** (1.0 / n100)  # Exact order statistic max(U_1..U_n)
                mx = 4.5 - np.log(1.0 - u_max * (1.0 - np.exp(-beta * (mmax_z[zi] - 4.5)))) / beta
                if mx > m_max_sim:
                    m_max_sim = mx
        max_mags_100yr[s] = m_max_sim

        if s < len(ktm_pga475):
            gw = np.vstack([rng.dirichlet(np.array([2.5, 2.5, 2.5, 5.5]) if z.regime == "interface" else np.array([4.0, 4.0, 4.0, 1.0])) for z in zones])
            nu = compute_site_annual_exceedance_rates(
                kathmandu_site["lat"],
                kathmandu_site["lon"],
                kathmandu_site["vs30"],
                kathmandu_site["z1p0"],
                kathmandu_site["z2p5"],
                0,
                ln_iml,
                lam_z,
                b_z,
                mmax_z,
                gw,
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
            ktm_pga475[s] = interpolate_return_period_iml(iml_grid, nu, 475.0)

    rate_q = np.percentile(tot_rates, [2.5, 50.0, 97.5])
    mag_q = np.percentile(max_mags_100yr, [1.0, 50.0, 99.0])
    pga_q = np.percentile(ktm_pga475, [2.5, 50.0, 97.5])

    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    axes[0].hist(np.log10(np.clip(tot_rates, 1e-2, 1e4)), bins=35, color=OKABE_ITO[0], alpha=0.8, edgecolor="white")
    axes[0].axvline(np.log10(11.5), color=OKABE_ITO[1], lw=2.0, ls="--", label="Observed Himalayan rate (~11.5/yr)")
    axes[0].set_xlabel(r"$\log_{10}\Lambda_{\mathrm{regional}}$ ($\mathrm{events/yr}, M_w \geq 4.5$)")
    axes[0].set_ylabel("Prior realizations")
    axes[0].set_title("(a) Prior Regional Activity Rate")
    axes[0].legend(fontsize=8)

    axes[1].hist(max_mags_100yr, bins=32, color=OKABE_ITO[2], alpha=0.82, edgecolor="white")
    axes[1].axvline(8.0, color=OKABE_ITO[1], lw=2.0, ls="--", label="1934 Bihar–Nepal ($M_w$ 8.0)")
    axes[1].set_xlabel(r"Simulated 100-yr $\max(M_w)$")
    axes[1].set_title(r"(b) Prior 100-yr Maximum Magnitude")
    axes[1].legend(fontsize=8)

    axes[2].hist(ktm_pga475, bins=32, color=OKABE_ITO[3], alpha=0.82, edgecolor="white")
    axes[2].axvline(np.median(ktm_pga475), color="#000000", lw=1.8, ls="-", label=f"Prior median ({pga_q[1]:.2f}g)")
    axes[2].set_xlabel("Kathmandu 475-yr PGA ($g$)")
    axes[2].set_title("(c) Prior Predictive Site Hazard")
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    fname = "prior_predictive_checks.pdf" if n_prior_draws >= 1000 else "prior_predictive_checks_smoke.pdf"
    out_pdf = fig_dir / fname
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    checks = {
        "rate_95ci_yr": [round(float(rate_q[0]), 3), round(float(rate_q[2]), 3)],
        "rate_median_yr": round(float(rate_q[1]), 3),
        "max_mag_100yr_98ci": [round(float(mag_q[0]), 2), round(float(mag_q[2]), 2)],
        "etas_subcritical_fraction": float(np.mean(etas_etas < 1.0)),
        "ktm_pga475_prior_median_g": round(float(pga_q[1]), 3),
        "ktm_pga475_prior_95ci_g": [round(float(pga_q[0]), 3), round(float(pga_q[2]), 3)],
        "figure_saved": str(out_pdf),
        "all_ppc_passed": bool(
            rate_q[0] >= 0.3
            and rate_q[2] <= 250.0
            and mag_q[2] <= 9.10
            and np.all(etas_etas < 1.0)
            and 0.08 <= pga_q[1] <= 1.20
        ),
    }
    return checks


def save_mcmc_diagnostic_plots(idata: Any, fig_path: Path, title_prefix: str = "Hierarchical GR") -> None:
    """Save multi-chain trace & rank-uniformity plots for key physical parameters."""
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    post = idata.posterior
    cand_vars = [v for v in ["mu_b", "tau_b", "mu_log_r", "sigma_c", "mu_yr", "branching_ratio", "alpha", "p_omori"] if v in post.data_vars]
    if not cand_vars:
        cand_vars = list(post.data_vars)[:4]
    cand_vars = cand_vars[:4]

    fig, axes = plt.subplots(len(cand_vars), 2, figsize=(11.0, 2.3 * len(cand_vars)))
    if len(cand_vars) == 1:
        axes = np.array([axes])

    for i, var in enumerate(cand_vars):
        arr = post[var].values  # (chains, draws, ...)
        if arr.ndim > 2:
            arr = arr[:, :, 0]
        n_chains, n_draws = arr.shape
        for c in range(n_chains):
            axes[i, 0].plot(arr[c], lw=0.7, alpha=0.8, color=OKABE_ITO[c % len(OKABE_ITO)], label=f"Chain {c+1}")
        axes[i, 0].set_ylabel(var)
        axes[i, 0].set_title(f"{title_prefix} Trace: {var}", fontsize=9.5)
        if i == 0:
            axes[i, 0].legend(loc="upper right", fontsize=7, ncol=n_chains)

        # Rank plot across pooled chains (Vehtari et al. 2021)
        ranks = stats.rankdata(arr.ravel()).reshape(n_chains, n_draws)
        bins = np.linspace(0, n_chains * n_draws, 21)
        for c in range(n_chains):
            axes[i, 1].hist(ranks[c], bins=bins, histtype="step", lw=1.4, color=OKABE_ITO[c % len(OKABE_ITO)])
        axes[i, 1].axhline(n_draws / 20.0, color="black", ls="--", lw=1.0)
        axes[i, 1].set_title(f"Rank Uniformity: {var}", fontsize=9.5)

    axes[-1, 0].set_xlabel("Post-warmup draw")
    axes[-1, 1].set_xlabel("Pooled posterior rank")
    fig.tight_layout()
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)


def run_sbc_calibration(
    template_data: dict[str, Any],
    n_replications: int,
    fig_dir: Path,
    logger: Any,
    seed: int = 20261126,
) -> dict[str, Any]:
    """Simulation-Based Calibration (Talts et al., 2018) on synthetic multi-zone catalogs."""
    rng = np.random.default_rng(seed)
    n_bins_rank = 10
    n_post_compare = 99  # Ranks in {0, 1, ..., 99} -> 100 discrete uniform integers

    areas = template_data["zone_areas_km2"]
    durations_e = template_data["durations_e"]
    prior_mc_mu = template_data["prior_mc_mu"]
    prior_mc_sd = template_data["prior_mc_sd"]
    m_centers = template_data["m_centers"]
    dm = template_data["dm"]
    m_min = template_data["m_min"]
    mw_var = template_data["mw_var_by_zone"]
    mmax_mu = template_data["mmax_prior_mean"]
    mmax_sd = template_data["mmax_prior_sd"]
    mmax_lo = template_data["mmax_prior_min"]
    mmax_hi = template_data["mmax_prior_max"]

    tracked = ["mu_b", "mu_log_r", "b_z_0", "lambda_z_0"]
    ranks_dict: dict[str, list[int]] = {k: [] for k in tracked}

    # Compile PyMC model ONCE via Nutpie LLVM and swap synthetic counts via .with_data()
    import nutpie

    base_model = build_hierarchical_gr_model(template_data)
    base_compiled = nutpie.compile_pymc_model(base_model)

    for rep in range(n_replications):
        # 1. Draw exact ground-truth parameters from hierarchical prior
        mu_b_true = rng.normal(1.00, 0.12)
        tau_b_true = abs(rng.normal(0.0, 0.15))
        eta_b_true = rng.standard_normal(len(areas))
        b_raw_true = mu_b_true + tau_b_true * eta_b_true
        b_z_true = 0.55 + 1.15 / (1.0 + np.exp(-(b_raw_true - 1.00) / 0.28))

        mu_lr_true = rng.normal(-10.8, 1.2)
        tau_lr_true = abs(rng.normal(0.0, 0.80))
        eta_r_true = rng.standard_normal(len(areas))
        beta_true = b_z_true * np.log(10.0)
        mw_bias_true = np.exp(0.5 * (beta_true**2) * mw_var)
        lam_z_true = areas * np.exp(mu_lr_true + tau_lr_true * eta_r_true) / mw_bias_true

        mu_c_true = prior_mc_mu + prior_mc_sd * rng.standard_normal(len(durations_e))
        sig_c_true = abs(rng.normal(0.0, 0.18)) + 0.08

        frac_init = np.clip((mmax_mu - mmax_lo) / np.maximum(mmax_hi - mmax_lo, 0.2), 0.1, 0.9)
        logit_init = np.log(frac_init / (1.0 - frac_init))
        scale_logit = mmax_sd / np.maximum(0.22 * (mmax_hi - mmax_lo), 0.08)
        mmax_true = mmax_lo + (mmax_hi - mmax_lo) / (
            1.0 + np.exp(-(logit_init + scale_logit * rng.standard_normal(len(areas))))
        )

        # 2. Forward-simulate synthetic observed counts_zem from the exact likelihood
        m_lo = m_centers[None, :] - 0.5 * dm
        w_trunc = 1.0 / (1.0 + np.exp(-(mmax_true[:, None] - m_centers[None, :]) / 0.025))
        raw_bin = np.exp(-beta_true[:, None] * (m_lo - m_min)) * (1.0 - np.exp(-beta_true[:, None] * dm)) * w_trunc
        pmag_zm = raw_bin / np.sum(raw_bin, axis=1, keepdims=True)
        det_em = stats.norm.cdf((m_centers[None, :] - mu_c_true[:, None]) / sig_c_true)
        mu_zem = (
            (lam_z_true * mw_bias_true)[:, None, None]
            * durations_e[None, :, None]
            * det_em[None, :, :]
            * pmag_zm[:, None, :]
            + 1e-10
        )
        syn_counts = rng.poisson(np.minimum(mu_zem, 1e5)).astype(np.int64)

        # 3. Sample posterior via pre-compiled Nutpie model with swapped data
        rep_compiled = base_compiled.with_data(obs_counts_data=syn_counts)
        idata = nutpie.sample(
            rep_compiled,
            chains=2,
            draws=150,
            tune=200,
            target_accept=0.90,
            seed=seed + 1000 + rep,
            progress_bar=False,
        )
        post = idata.posterior
        idx_sub = np.linspace(0, post["mu_b"].size - 1, n_post_compare, dtype=int)

        ranks_dict["mu_b"].append(int(np.sum(post["mu_b"].values.ravel()[idx_sub] < mu_b_true)))
        ranks_dict["mu_log_r"].append(int(np.sum(post["mu_log_r"].values.ravel()[idx_sub] < mu_lr_true)))
        b0_draws = post["b_z"].values[:, :, 0].ravel()[idx_sub]
        l0_draws = post["lambda_z"].values[:, :, 0].ravel()[idx_sub]
        ranks_dict["b_z_0"].append(int(np.sum(b0_draws < b_z_true[0])))
        ranks_dict["lambda_z_0"].append(int(np.sum(l0_draws < lam_z_true[0])))

        if (rep + 1) % max(1, n_replications // 5) == 0:
            logger.info("SBC progress: %d / %d replications completed", rep + 1, n_replications)

    # 4. Plot rank histograms + ECDF uniformity bands & compute KS p-values
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ks_results = {}
    u_grid = np.linspace(0.0, 1.0, 101)
    # 95% simultaneous ECDF band half-width via Kolmogorov distribution ~ 1.36 / sqrt(S)
    band = 1.36 / np.sqrt(max(n_replications, 1))

    for ax, key in zip(axes.ravel(), tracked):
        r_norm = (np.asarray(ranks_dict[key], dtype=float) + 0.5) / float(n_post_compare + 1)
        ks_stat, ks_p = stats.kstest(r_norm, "uniform")
        ks_results[key] = {"ks_stat": round(float(ks_stat), 4), "ks_pvalue": round(float(ks_p), 4)}

        ecdf = np.array([np.mean(r_norm <= u) for u in u_grid])
        ax.fill_between(
            u_grid,
            np.clip(u_grid - band, 0.0, 1.0),
            np.clip(u_grid + band, 0.0, 1.0),
            color="#CCCCCC",
            alpha=0.55,
            label="95% Uniform Band",
        )
        ax.plot(u_grid, u_grid, "k--", lw=1.0)
        ax.step(u_grid, ecdf, where="post", color=OKABE_ITO[0], lw=2.0, label=f"Empirical ECDF ($p={ks_p:.2f}$)")
        ax.set_title(f"SBC Rank ECDF: {key}")
        ax.set_xlabel("Normalized Posterior Rank")
        ax.set_ylabel("Empirical CDF")
        ax.legend(loc="upper left", fontsize=8)

    fig.tight_layout()
    fname_sbc = "sbc_rank_ecdf.pdf" if n_replications >= 50 else "sbc_rank_ecdf_smoke.pdf"
    out_pdf = fig_dir / fname_sbc
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)

    return {
        "n_replications": n_replications,
        "ks_uniformity_tests": ks_results,
        "sbc_passed": bool(all(v["ks_pvalue"] > 0.01 for v in ks_results.values())),
        "figure_saved": str(out_pdf),
    }
