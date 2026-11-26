"""Phase 3 unit tests: GMM physics, Classical-to-MC equivalence, synthetic MCMC recovery, and BPT renewal."""

from __future__ import annotations

import numpy as np
import pytest

from bayesian_psha.classical_psha import discretize_zones, pack_zone_grids
from bayesian_psha.config import PROJECT_ROOT, load_config
from bayesian_psha.etas_renewal import bpt_50yr_conditional_rate_multiplier, simulate_etas_catalog_single
from bayesian_psha.gmm import default_regime_gmm_weights, evaluate_gmm_single
from bayesian_psha.occurrence_models import build_gamma_poisson_baseline_model, sample_pymc_nutpie
from bayesian_psha.sbc_diagnostics import verify_bayesian_classical_equivalence
from bayesian_psha.zones import load_tectonic_zones


def test_gmm_scaling_distance_magnitude_and_site():
    # Distance decay check across all 4 GMMs at Mw 7.5, PGA (p_idx=0)
    for g in range(4):
        mu_near, sig_near = evaluate_gmm_single(g, 0, 7.5, 15.0, 15.0, 10.0, 90.0, 0, 300.0, 0.45, 2.2)
        mu_far, sig_far = evaluate_gmm_single(g, 0, 7.5, 150.0, 15.0, 10.0, 90.0, 0, 300.0, 0.45, 2.2)
        assert mu_near > mu_far + 0.8
        assert 0.50 < sig_near < 0.90
        assert np.isfinite(mu_far) and np.isfinite(sig_far)

    # Magnitude scaling check: Mw 7.8 > Mw 5.5
    mu_m55, _ = evaluate_gmm_single(0, 8, 5.5, 40.0, 15.0, 10.0, 90.0, 0, 300.0, 0.45, 2.2)
    mu_m78, _ = evaluate_gmm_single(0, 8, 7.8, 40.0, 15.0, 10.0, 90.0, 0, 300.0, 0.45, 2.2)
    assert mu_m78 > mu_m55 + 1.0

    # Soft-soil & deep-basin amplification at T=1.0s (p_idx=8): Vs30=250 > Vs30=760 rock
    mu_soil, _ = evaluate_gmm_single(2, 8, 7.2, 50.0, 15.0, 10.0, 90.0, 0, 250.0, 0.65, 3.5)
    mu_rock, _ = evaluate_gmm_single(2, 8, 7.2, 50.0, 15.0, 10.0, 90.0, 0, 760.0, 0.05, 0.5)
    assert mu_soil > mu_rock + 0.5


def test_classical_and_monte_carlo_psha_numerical_equivalence():
    cfg = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    zones = load_tectonic_zones(PROJECT_ROOT / "data" / "processed" / "zones" / "himalayan_zones.geojson")
    grids = discretize_zones(zones, step_deg=0.75)
    packed = pack_zone_grids(grids)

    lam = np.array([1.2, 1.5, 1.0, 2.0, 0.8], dtype=np.float64)
    b = np.array([0.95, 0.95, 0.98, 1.05, 1.00], dtype=np.float64)
    mmax = np.array([8.6, 8.6, 8.6, 7.3, 7.2], dtype=np.float64)
    gw = np.vstack([default_regime_gmm_weights(z.regime) for z in zones])
    iml = np.asarray(cfg["simulation"]["iml_grid_g"], dtype=np.float64)

    res = verify_bayesian_classical_equivalence(
        cfg["sites"]["Kathmandu"], iml, packed, lam, b, mmax, gw, n_mc_catalogs=15000, seed=101
    )
    assert res["equivalence_passed"]
    assert res["rel_diff_pga475"] < 0.035


def test_synthetic_parameter_recovery_pymc_nutpie():
    rng = np.random.default_rng(2026)
    m_centers = np.arange(4.55, 8.55, 0.1)
    dm = 0.1
    lam_true = np.array([2.5, 4.0])
    b_true = np.array([0.90, 1.15])
    mmax_fixed = np.array([8.5, 7.5])
    durations_e = np.array([64.0, 30.0, 16.0, 16.0])
    prior_mc_mu = np.array([5.7, 4.85, 4.45, 4.25])

    from scipy.stats import norm as sp_norm

    det_em = sp_norm.cdf((m_centers[None, :] - prior_mc_mu[:, None]) / 0.22)
    t_eff_m = np.sum(durations_e[:, None] * det_em, axis=0)

    counts_zm = np.zeros((2, len(m_centers)), dtype=np.int64)
    for z in range(2):
        beta = b_true[z] * np.log(10.0)
        lo = m_centers - 0.5 * dm
        hi = np.minimum(mmax_fixed[z], m_centers + 0.5 * dm)
        valid = hi > lo
        denom = 1.0 - np.exp(-beta * (mmax_fixed[z] - 4.5))
        pmag = np.where(valid, (np.exp(-beta * (lo - 4.5)) - np.exp(-beta * (np.maximum(lo, hi) - 4.5))) / denom, 0.0)
        counts_zm[z] = rng.poisson(lam_true[z] * t_eff_m * pmag)

    syn_data = {
        "counts_zm": counts_zm,
        "m_centers": m_centers,
        "dm": dm,
        "m_min": 4.5,
        "durations_e": durations_e,
        "prior_mc_mu": prior_mc_mu,
        "mmax_prior_mean": mmax_fixed,
        "zone_ids": ["Z1", "Z2"],
    }
    model = build_gamma_poisson_baseline_model(syn_data)
    idata, diag = sample_pymc_nutpie(model, chains=2, draws=300, tune=300, seed=55, compute_ll=False)
    assert diag["n_divergences"] == 0

    lam_post = idata.posterior["lambda_z"].values.reshape(-1, 2)
    b_post = idata.posterior["b_z"].values.reshape(-1, 2)
    for z in range(2):
        assert np.percentile(lam_post[:, z], 2.5) <= lam_true[z] <= np.percentile(lam_post[:, z], 97.5)
        assert np.percentile(b_post[:, z], 2.5) <= b_true[z] <= np.percentile(b_post[:, z], 97.5)


def test_etas_simulator_and_bpt_renewal_physics():
    # Early post-earthquake MHT segment has lower 50-yr conditional hazard than overdue seismic gap
    mult_early = bpt_50yr_conditional_rate_multiplier(10.0, 500.0, aperiodicity=0.45, horizon_yr=50.0)
    mult_overdue = bpt_50yr_conditional_rate_multiplier(520.0, 500.0, aperiodicity=0.45, horizon_yr=50.0)
    assert mult_early < 0.25
    assert mult_overdue > 1.30

    # Subcritical ETAS forward simulator produces finite event cascade
    lats, lons, mags, zs, cnt = simulate_etas_catalog_single(
        horizon_yr=50.0,
        mu_yr=4.0,
        k0=0.25,
        alpha=1.1,
        c_days=0.05,
        p_omori=1.15,
        d0_km=4.0,
        q_spatial=1.7,
        zone_probs=np.array([0.5, 0.5]),
        zone_b=np.array([1.0, 1.0]),
        zone_mmax=np.array([8.5, 7.5]),
        grid_lats_flat=np.array([27.8, 28.5]),
        grid_lons_flat=np.array([85.2, 84.0]),
        grid_cdf_flat=np.array([1.0, 1.0]),
        grid_offsets=np.array([0, 1], dtype=np.int64),
        grid_counts=np.array([1, 1], dtype=np.int64),
        m0=4.5,
        rng_seed=999,
    )
    assert cnt > 50 and cnt < 4000
    assert np.all(mags >= 4.5)
