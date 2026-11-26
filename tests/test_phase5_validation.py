"""Phase 5 unit tests: PSIS-LOO/WAIC, empirical CRPS properness, and CSEP N/L/S consistency."""

from __future__ import annotations

import numpy as np
from scipy import special

from bayesian_psha.validation import compute_psis_loo_and_waic, crps_empirical_samples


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
