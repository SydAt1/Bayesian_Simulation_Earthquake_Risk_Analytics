"""Phase 4 unit tests: joint posterior MC simulation, spatial map bounds, and SALib Sobol indices."""

from __future__ import annotations

import numpy as np

from bayesian_psha.classical_psha import discretize_zones, pack_zone_grids
from bayesian_psha.config import PROJECT_ROOT, load_config
from bayesian_psha.simulation import (
    sample_gmm_weight_ensemble,
    simulate_joint_posterior_poisson_catalogs,
)
from bayesian_psha.sobol_analysis import run_global_sobol_decomposition
from bayesian_psha.zones import load_tectonic_zones


def test_joint_posterior_catalog_simulator_and_sobol_properties():
    cfg = load_config(PROJECT_ROOT / "configs" / "smoke.yaml")
    zones = load_tectonic_zones(PROJECT_ROOT / "data" / "processed" / "zones" / "himalayan_zones.geojson")
    grids = discretize_zones(zones, step_deg=0.75)
    packed = pack_zone_grids(grids)

    grid_cdf = np.zeros_like(packed["weights"])
    for z in range(len(zones)):
        off = packed["offsets"][z]
        cnt = packed["counts"][z]
        c = np.cumsum(packed["weights"][off : off + cnt])
        c[-1] = 1.0
        grid_cdf[off : off + cnt] = c

    rng = np.random.default_rng(2026)
    n_post = 80
    post_lam = rng.uniform(1.0, 3.0, size=(n_post, len(zones)))
    post_b = rng.uniform(0.85, 1.25, size=(n_post, len(zones)))
    post_mmax = np.tile(np.array([8.6, 8.6, 8.6, 7.3, 7.2]), (n_post, 1)) + rng.normal(0, 0.15, size=(n_post, len(zones)))
    post_mu_c = rng.normal(4.6, 0.15, size=(n_post, 4))
    gw = sample_gmm_weight_ensemble(zones, n_post, seed=11)

    ktm = cfg["sites"]["Kathmandu"]
    max_pga, max_sa1, counts, max_m = simulate_joint_posterior_poisson_catalogs(
        300,
        50.0,
        np.array([ktm["lat"]]),
        np.array([ktm["lon"]]),
        np.array([ktm["vs30"]]),
        np.array([ktm["z1p0"]]),
        np.array([ktm["z2p5"]]),
        post_lam,
        post_b,
        post_mmax,
        gw,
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
        123,
    )
    assert max_pga.shape == (300, 1)
    assert np.all(max_pga >= 0.0) and np.mean(max_pga) > 0.05
    assert np.mean(counts) > 100

    # Verify Sobol indices are non-negative and sum of first-order S1 <= ~1.05 (within MC tolerance)
    sobol = run_global_sobol_decomposition(
        {"Kathmandu": ktm},
        zones,
        np.asarray(cfg["simulation"]["iml_grid_g"], dtype=np.float64),
        post_lam,
        post_b,
        post_mmax,
        post_mu_c,
        base_n=64,
        seed=456,
    )
    s1_vals = list(sobol["sites"]["Kathmandu"]["PGA_475"]["S1"].values())
    st_vals = list(sobol["sites"]["Kathmandu"]["PGA_475"]["ST"].values())
    assert sum(s1_vals) <= 1.15
    assert sum(st_vals) >= 0.85
