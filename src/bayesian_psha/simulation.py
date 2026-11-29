"""Joint Posterior 10,000-Catalog Monte Carlo Simulation, Hazard Curves, UHS, and Spatial Maps."""

from __future__ import annotations

from typing import Any

import numpy as np
from numba import njit, prange

from bayesian_psha.classical_psha import (
    compute_site_annual_exceedance_rates,
    interpolate_return_period_iml,
)
from bayesian_psha.declustering import haversine_km
from bayesian_psha.etas_renewal import simulate_etas_catalog_single
from bayesian_psha.gmm import (
    dirichlet_alpha_for_regime,
    dirichlet_alpha_for_regime_frozen2014,
    evaluate_gmm_single,
    period_index,
)
from bayesian_psha.zones import TectonicZone


def sample_gmm_weight_ensemble(
    zones: list[TectonicZone],
    n_draws: int,
    seed: int = 20261126,
) -> np.ndarray:
    """Sample regime-consistent Dirichlet GMM weights of shape (n_draws, n_zones, 4)."""
    rng = np.random.default_rng(seed)
    out = np.empty((n_draws, len(zones), 4), dtype=np.float64)
    # Draw regime-level weights so MHT segments share coherent interface GMM epistemic draw
    regimes = ["interface", "crustal", "deep_slab"]
    reg_draws = {r: rng.dirichlet(dirichlet_alpha_for_regime(r), size=n_draws) for r in regimes}
    for zi, z in enumerate(zones):
        out[:, zi, :] = reg_draws[z.regime]
    return out


def sample_gmm_weight_ensemble_frozen2014(
    zones: list[TectonicZone],
    n_draws: int,
    seed: int = 20261126,
) -> np.ndarray:
    """Sample strictly pre-2015 GMM weights of shape (n_draws, n_zones, 5) with AGA16 (col 3) = 0 and Z06 (col 4)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((n_draws, len(zones), 5), dtype=np.float64)
    regimes = ["interface", "crustal", "deep_slab"]
    reg_draws = {r: rng.dirichlet(dirichlet_alpha_for_regime_frozen2014(r), size=n_draws) for r in regimes}
    for zi, z in enumerate(zones):
        d4 = reg_draws[z.regime]
        out[:, zi, 0:3] = d4[:, 0:3]
        out[:, zi, 4] = d4[:, 3]
    return out


@njit(parallel=True, cache=True)
def evaluate_posterior_site_curves_parallel(
    site_lat: float,
    site_lon: float,
    vs30: float,
    z1p0: float,
    z2p5: float,
    p_idx: int,
    ln_iml_grid: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_gw: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    grid_w: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
) -> np.ndarray:
    """Parallel Numba evaluation of exact hazard curves across S joint posterior draws."""
    n_s = post_lam.shape[0]
    n_iml = len(ln_iml_grid)
    rates_out = np.empty((n_s, n_iml), dtype=np.float64)
    for s in prange(n_s):
        rates_out[s] = compute_site_annual_exceedance_rates(
            site_lat,
            site_lon,
            vs30,
            z1p0,
            z2p5,
            p_idx,
            ln_iml_grid,
            post_lam[s],
            post_b[s],
            post_mmax[s],
            post_gw[s],
            grid_lats,
            grid_lons,
            grid_w,
            grid_offsets,
            grid_counts,
            zone_regimes,
            zone_rakes,
            zone_dips,
            zone_depths,
        )
    return rates_out


@njit(cache=True)
def simulate_joint_posterior_poisson_catalogs(
    n_catalogs: int,
    horizon_yr: float,
    sites_lat: np.ndarray,
    sites_lon: np.ndarray,
    sites_vs30: np.ndarray,
    sites_z1: np.ndarray,
    sites_z25: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_gw: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    grid_cdf: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
    m_min: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Simulate `n_catalogs` (>=10,000) 50-year synthetic catalogs from the full joint posterior.

    Propagates joint parameter uncertainty (lambda, b, Mmax, GMM weights) + Poisson event-count
    stochasticity + spatial rupture location + continuous GR magnitudes + full between/within-event
    aleatory ground-motion variability (sigma_GMM) across all focus sites simultaneously for PGA & Sa(1.0s).
    """
    np.random.seed(seed)
    n_sites = len(sites_lat)
    n_post = post_lam.shape[0]
    n_zones = post_lam.shape[1]

    max_pga = np.zeros((n_catalogs, n_sites), dtype=np.float64)
    max_sa1 = np.zeros((n_catalogs, n_sites), dtype=np.float64)
    cat_counts = np.zeros(n_catalogs, dtype=np.int64)
    cat_max_mag = np.full(n_catalogs, m_min, dtype=np.float64)

    for c in range(n_catalogs):
        s_idx = c % n_post
        lam_vec = post_lam[s_idx]
        b_vec = post_b[s_idx]
        mmax_vec = post_mmax[s_idx]
        gw_mat = post_gw[s_idx]

        best_ln_pga = np.full(n_sites, -999.0, dtype=np.float64)
        best_ln_sa1 = np.full(n_sites, -999.0, dtype=np.float64)
        ev_total = 0

        for z in range(n_zones):
            n_ev = np.random.poisson(lam_vec[z] * horizon_yr)
            if n_ev == 0:
                continue
            ev_total += n_ev
            off = grid_offsets[z]
            cnt = grid_counts[z]
            reg = zone_regimes[z]
            rake = zone_rakes[z]
            dip = zone_dips[z]
            dep = zone_depths[z]
            beta = b_vec[z] * np.log(10.0)
            max_exp = 1.0 - np.exp(-beta * (mmax_vec[z] - m_min))

            # Cumulative GMM branch weights
            g0 = gw_mat[z, 0]
            g1 = g0 + gw_mat[z, 1]
            g2 = g1 + gw_mat[z, 2]

            for _ in range(n_ev):
                u_sp = np.random.random()
                gi = 0
                while gi < cnt - 1 and u_sp > grid_cdf[off + gi]:
                    gi += 1
                elat = grid_lats[off + gi] + (np.random.random() - 0.5) * 0.22
                elon = grid_lons[off + gi] + (np.random.random() - 0.5) * 0.22

                u_m = np.random.random()
                mw = m_min - np.log(1.0 - u_m * max_exp) / beta
                if mw > cat_max_mag[c]:
                    cat_max_mag[c] = mw

                u_g = np.random.random()
                if u_g <= g0:
                    g_idx = 0
                elif u_g <= g1:
                    g_idx = 1
                elif u_g <= g2:
                    g_idx = 2
                else:
                    g_idx = 3

                # Shared between-event residual + independent within-event residual approximated via correlated draw
                eps_between = np.random.standard_normal()
                for st in range(n_sites):
                    repi = haversine_km(sites_lat[st], sites_lon[st], elat, elon)
                    if repi > 320.0:
                        continue
                    eps_within_0 = np.random.standard_normal()
                    eps_within_1 = 0.65 * eps_within_0 + np.sqrt(1.0 - 0.65**2) * np.random.standard_normal()

                    mu0, sig0 = evaluate_gmm_single(
                        g_idx, 0, mw, repi, dep, dip, rake, reg, sites_vs30[st], sites_z1[st], sites_z25[st]
                    )
                    # Decompose total sigma into ~0.50 between-event weight + ~0.866 within-event weight
                    ln_pga = mu0 + sig0 * (0.50 * eps_between + np.sqrt(0.75) * eps_within_0)
                    if ln_pga > best_ln_pga[st]:
                        best_ln_pga[st] = ln_pga

                    mu8, sig8 = evaluate_gmm_single(
                        g_idx, 8, mw, repi, dep, dip, rake, reg, sites_vs30[st], sites_z1[st], sites_z25[st]
                    )
                    ln_sa1 = mu8 + sig8 * (0.50 * eps_between + np.sqrt(0.75) * eps_within_1)
                    if ln_sa1 > best_ln_sa1[st]:
                        best_ln_sa1[st] = ln_sa1

        cat_counts[c] = ev_total
        for st in range(n_sites):
            max_pga[c, st] = np.exp(best_ln_pga[st]) if best_ln_pga[st] > -900.0 else 0.0
            max_sa1[c, st] = np.exp(best_ln_sa1[st]) if best_ln_sa1[st] > -900.0 else 0.0

    return max_pga, max_sa1, cat_counts, cat_max_mag


@njit(cache=True)
def simulate_etas_posterior_catalogs_hazard(
    n_catalogs: int,
    horizon_yr: float,
    sites_lat: np.ndarray,
    sites_lon: np.ndarray,
    sites_vs30: np.ndarray,
    sites_z1: np.ndarray,
    sites_z25: np.ndarray,
    etas_mu: np.ndarray,
    etas_k0: np.ndarray,
    etas_alpha: np.ndarray,
    etas_c: np.ndarray,
    etas_p: np.ndarray,
    etas_d0: np.ndarray,
    etas_q: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_gw: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    grid_cdf: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
    m0: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate `n_catalogs` 50-year spatiotemporal ETAS catalogs & compute site ground-motion maxima."""
    n_sites = len(sites_lat)
    n_et = len(etas_mu)
    n_post = post_lam.shape[0]

    max_pga = np.zeros((n_catalogs, n_sites), dtype=np.float64)
    max_sa1 = np.zeros((n_catalogs, n_sites), dtype=np.float64)
    cat_counts = np.zeros(n_catalogs, dtype=np.int64)

    for c in range(n_catalogs):
        ei = c % n_et
        pi = c % n_post
        z_probs = post_lam[pi] / np.sum(post_lam[pi])
        # Scale background rate from m0=4.6 fit to m_min=4.5 using regional posterior b
        b_mean = np.mean(post_b[pi])
        mu_m45 = etas_mu[ei] * (10.0 ** (b_mean * (4.6 - m0)))

        elats, elons, emags, ezs, cnt = simulate_etas_catalog_single(
            horizon_yr,
            mu_m45,
            etas_k0[ei],
            etas_alpha[ei],
            etas_c[ei],
            etas_p[ei],
            etas_d0[ei],
            etas_q[ei],
            z_probs,
            post_b[pi],
            post_mmax[pi],
            grid_lats,
            grid_lons,
            grid_cdf,
            grid_offsets,
            grid_counts,
            m0,
            seed + c,
            3500,
        )
        cat_counts[c] = cnt
        best_ln_pga = np.full(n_sites, -999.0, dtype=np.float64)
        best_ln_sa1 = np.full(n_sites, -999.0, dtype=np.float64)
        gw_mat = post_gw[pi]

        np.random.seed(seed + 500000 + c)
        for k in range(cnt):
            z = ezs[k]
            mw = emags[k]
            elat = elats[k]
            elon = elons[k]
            reg = zone_regimes[z]
            rake = zone_rakes[z]
            dip = zone_dips[z]
            dep = zone_depths[z]

            u_g = np.random.random()
            g0 = gw_mat[z, 0]
            g1 = g0 + gw_mat[z, 1]
            g2 = g1 + gw_mat[z, 2]
            g_idx = 0 if u_g <= g0 else (1 if u_g <= g1 else (2 if u_g <= g2 else 3))

            eps_b = np.random.standard_normal()
            for st in range(n_sites):
                repi = haversine_km(sites_lat[st], sites_lon[st], elat, elon)
                if repi > 320.0:
                    continue
                eps_w0 = np.random.standard_normal()
                eps_w1 = 0.65 * eps_w0 + np.sqrt(1.0 - 0.65**2) * np.random.standard_normal()
                mu0, sig0 = evaluate_gmm_single(
                    g_idx, 0, mw, repi, dep, dip, rake, reg, sites_vs30[st], sites_z1[st], sites_z25[st]
                )
                lp = mu0 + sig0 * (0.50 * eps_b + np.sqrt(0.75) * eps_w0)
                if lp > best_ln_pga[st]:
                    best_ln_pga[st] = lp

                mu8, sig8 = evaluate_gmm_single(
                    g_idx, 8, mw, repi, dep, dip, rake, reg, sites_vs30[st], sites_z1[st], sites_z25[st]
                )
                ls = mu8 + sig8 * (0.50 * eps_b + np.sqrt(0.75) * eps_w1)
                if ls > best_ln_sa1[st]:
                    best_ln_sa1[st] = ls

        for st in range(n_sites):
            max_pga[c, st] = np.exp(best_ln_pga[st]) if best_ln_pga[st] > -900.0 else 0.0
            max_sa1[c, st] = np.exp(best_ln_sa1[st]) if best_ln_sa1[st] > -900.0 else 0.0

    return max_pga, max_sa1, cat_counts


@njit(parallel=True, cache=True)
def compute_spatial_hazard_map_parallel(
    map_lats: np.ndarray,
    map_lons: np.ndarray,
    map_vs30: np.ndarray,
    map_z1: np.ndarray,
    map_z25: np.ndarray,
    iml_grid: np.ndarray,
    ln_iml_grid: np.ndarray,
    post_lam: np.ndarray,
    post_b: np.ndarray,
    post_mmax: np.ndarray,
    post_gw: np.ndarray,
    grid_lats: np.ndarray,
    grid_lons: np.ndarray,
    grid_w: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel spatial map evaluator returning (mean, median, ci90_width, cov) for 475-yr & 2475-yr PGA."""
    n_pts = len(map_lats)
    n_draws = post_lam.shape[0]
    n_iml = len(ln_iml_grid)

    pga475_mean = np.empty(n_pts, dtype=np.float64)
    pga475_med = np.empty(n_pts, dtype=np.float64)
    pga475_ci90w = np.empty(n_pts, dtype=np.float64)
    pga475_cov = np.empty(n_pts, dtype=np.float64)
    pga2475_mean = np.empty(n_pts, dtype=np.float64)
    pga2475_ci90w = np.empty(n_pts, dtype=np.float64)

    target_475 = np.log(1.0 / 475.0)
    target_2475 = np.log(1.0 / 2475.0)

    for idx in prange(n_pts):
        lat = map_lats[idx]
        lon = map_lons[idx]
        vs = map_vs30[idx]
        z1 = map_z1[idx]
        z25 = map_z25[idx]

        vals_475 = np.empty(n_draws, dtype=np.float64)
        vals_2475 = np.empty(n_draws, dtype=np.float64)

        for s in range(n_draws):
            nu = compute_site_annual_exceedance_rates(
                lat,
                lon,
                vs,
                z1,
                z25,
                0,
                ln_iml_grid,
                post_lam[s],
                post_b[s],
                post_mmax[s],
                post_gw[s],
                grid_lats,
                grid_lons,
                grid_w,
                grid_offsets,
                grid_counts,
                zone_regimes,
                zone_rakes,
                zone_dips,
                zone_depths,
            )
            # Fast inline log-log interpolation for 475 and 2475 yr
            v475 = iml_grid[0]
            v2475 = iml_grid[0]
            for q in range(n_iml - 1):
                r0 = max(nu[q], 1e-15)
                r1 = max(nu[q + 1], 1e-15)
                lr0 = np.log(r0)
                lr1 = np.log(r1)
                if lr0 >= target_475 >= lr1 and lr0 != lr1:
                    frac = (target_475 - lr0) / (lr1 - lr0)
                    v475 = np.exp(ln_iml_grid[q] + frac * (ln_iml_grid[q + 1] - ln_iml_grid[q]))
                if lr0 >= target_2475 >= lr1 and lr0 != lr1:
                    frac = (target_2475 - lr0) / (lr1 - lr0)
                    v2475 = np.exp(ln_iml_grid[q] + frac * (ln_iml_grid[q + 1] - ln_iml_grid[q]))
            if nu[n_iml - 1] > (1.0 / 2475.0):
                v2475 = iml_grid[n_iml - 1]
            vals_475[s] = v475
            vals_2475[s] = v2475

        vals_475_sorted = np.sort(vals_475)
        vals_2475_sorted = np.sort(vals_2475)
        i05 = int(0.05 * (n_draws - 1))
        i50 = int(0.50 * (n_draws - 1))
        i95 = int(0.95 * (n_draws - 1))

        m475 = np.mean(vals_475)
        sd475 = np.std(vals_475)
        pga475_mean[idx] = m475
        pga475_med[idx] = vals_475_sorted[i50]
        pga475_ci90w[idx] = vals_475_sorted[i95] - vals_475_sorted[i05]
        pga475_cov[idx] = sd475 / max(m475, 1e-6)

        pga2475_mean[idx] = np.mean(vals_2475)
        pga2475_ci90w[idx] = vals_2475_sorted[i95] - vals_2475_sorted[i05]

    return pga475_mean, pga475_med, pga475_ci90w, pga475_cov, pga2475_mean, pga2475_ci90w
