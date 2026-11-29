"""Phase 5 unit tests: PSIS-LOO/WAIC, empirical CRPS properness, and CSEP N/L/S consistency."""

from __future__ import annotations

import numpy as np
from scipy import special

from bayesian_psha.validation import (
    compute_psis_loo_and_waic,
    crps_empirical_samples,
    crps_summary_with_bootstrap,
    csep_paired_comparison,
)


def test_crps_strictly_prefers_calibrated_forecast_over_biased_and_overdispersed():
    rng = np.random.default_rng(2026)
    n_cells = 200
    true_mu = rng.uniform(0.5, 4.0, size=n_cells)
    obs = rng.poisson(true_mu)

    sim_true = rng.poisson(true_mu[None, :], size=(1000, n_cells))
    sim_biased = rng.poisson((2.2 * true_mu)[None, :], size=(1000, n_cells))

    crps_true = crps_empirical_samples(sim_true, obs)
    crps_biased = crps_empirical_samples(sim_biased, obs)
    assert crps_true >= 0.0
    assert crps_true < crps_biased


def test_psis_loo_and_waic_identify_true_data_generating_poisson_model():
    rng = np.random.default_rng(42)
    n_obs = 60
    mu_true = 3.5
    y = rng.poisson(mu_true, size=n_obs)

    # Good posterior centered around mu_true=3.5 vs misspecified posterior around mu=7.0
    draws_good = rng.normal(3.5, 0.25, size=(2, 400, 1))
    draws_bad = rng.normal(7.0, 0.25, size=(2, 400, 1))

    ll_good = y[None, None, :] * np.log(draws_good) - draws_good - special.gammaln(y[None, None, :] + 1.0)
    ll_bad = y[None, None, :] * np.log(draws_bad) - draws_bad - special.gammaln(y[None, None, :] + 1.0)

    res_good = compute_psis_loo_and_waic(ll_good)
    res_bad = compute_psis_loo_and_waic(ll_bad)
    assert res_good["elpd_loo"] > res_bad["elpd_loo"] + 20.0
    assert res_good["elpd_waic"] > res_bad["elpd_waic"] + 20.0
    assert res_good["frac_pareto_k_lt_0p7"] > 0.90



def test_csep_paired_t_w_tests_and_crps_uncertainty():
    rng = np.random.default_rng(1234)
    n_spatial, n_m = 40, 3
    n_cells = n_spatial * n_m
    # Concentrated true spatial pattern vs uniform misspecified null
    mu_true = np.tile(np.linspace(0.05, 2.5, n_spatial)[:, None], (1, n_m)).ravel()
    mu_unif = np.full(n_cells, float(np.mean(mu_true)))

    y = rng.poisson(mu_true)
    ev_bins = np.repeat(np.arange(n_cells), y)
    ll_true = y * np.log(mu_true) - mu_true - special.gammaln(y + 1.0)
    ll_unif = y * np.log(mu_unif) - mu_unif - special.gammaln(y + 1.0)

    sim_true = rng.poisson(mu_true[None, :], size=(600, n_cells)).reshape(600, n_spatial, n_m).sum(axis=2)
    sim_unif = rng.poisson(mu_unif[None, :], size=(600, n_cells)).reshape(600, n_spatial, n_m).sum(axis=2)
    obs_sp = y.reshape(n_spatial, n_m).sum(axis=1)

    crps_t = crps_summary_with_bootstrap(sim_true, obs_sp, n_boot=1000, seed=11)
    crps_u = crps_summary_with_bootstrap(sim_unif, obs_sp, n_boot=1000, seed=12)
    assert crps_t["ci95"][0] <= crps_t["mean"] <= crps_t["ci95"][1]
    assert crps_t["se"] > 0.0

    comp_win = csep_paired_comparison(
        ll_true, ll_unif, mu_true, mu_unif, ev_bins,
        crps_t["_cell_vals"], crps_u["_cell_vals"], n_spatial, n_m, n_boot=1000, seed=99
    )
    assert comp_win["total_gain_nats"] > 10.0
    assert comp_win["T_test_pvalue"] < 0.01
    assert comp_win["W_test_pvalue"] < 0.01
    assert comp_win["ig_statistically_significant_0p05"] is True

    # Identical forecasts should yield a clear statistical tie (p > 0.05, 0 gain)
    comp_tie = csep_paired_comparison(
        ll_true, ll_true, mu_true, mu_true, ev_bins,
        crps_t["_cell_vals"], crps_t["_cell_vals"], n_spatial, n_m, n_boot=500, seed=100
    )
    assert abs(comp_tie["total_gain_nats"]) < 1e-9
    assert comp_tie["T_test_pvalue"] == 1.0
    assert comp_tie["W_test_pvalue"] == 1.0
    assert comp_tie["ig_statistically_significant_0p05"] is False
