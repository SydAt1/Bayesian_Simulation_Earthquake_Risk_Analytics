"""Bayesian Spatiotemporal ETAS & MHT Brownian Passage Time (BPT) Renewal Models.

Implements:
1. Spatiotemporal Epidemic-Type Aftershock Sequence (ETAS; Ogata, 1988, 1998) inferred
   in PyMC 6 + Nutpie with explicit subcritical branching ratio parameterization eta in (0, 0.99).
2. Vectorized Numba ETAS forward catalog simulator (Ogata thinning / branching cascade) for
   comparing clustering hazard directly against declustered stationary Poisson hazard.
3. Brownian Passage Time (BPT; Matthews et al., 2002) characteristic MHT megathrust renewal
   rate multiplier for time-dependent Himalayan seismic gap comparison.
"""

from __future__ import annotations

from typing import Any

import nutpie
import numpy as np
import pandas as pd
import pymc as pm
import pytensor.tensor as pt
from numba import njit
from scipy import stats

from bayesian_psha.declustering import haversine_km


def build_and_fit_etas_pymc(
    df_undeclustered: pd.DataFrame,
    start_year: int = 1994,
    end_year: int = 2025,
    m0: float = 4.6,
    chains: int = 4,
    draws: int = 1000,
    tune: int = 1000,
    seed: int = 20261126,
) -> tuple[Any, dict[str, Any]]:
    """Fit Bayesian temporal-spatial ETAS model on complete undeclustered catalog (Mw >= m0)."""
    sub = df_undeclustered[
        (df_undeclustered["in_study_bbox"])
        & (df_undeclustered["year"] >= start_year)
        & (df_undeclustered["year"] <= end_year)
        & (df_undeclustered["mw_mean"] >= m0)
    ].sort_values("time").reset_index(drop=True)

    t0_ts = pd.Timestamp(f"{start_year}-01-01T00:00:00Z")
    t1_ts = pd.Timestamp(f"{end_year}-12-31T23:59:59Z")
    total_days = float((t1_ts - t0_ts) / pd.Timedelta(days=1))
    total_years = total_days / 365.2425

    ts_ev = pd.to_datetime(sub["time"], utc=True)
    t_days = ((ts_ev - t0_ts) / pd.Timedelta(days=1)).to_numpy(dtype=np.float64)
    # Enforce strictly increasing event times (add tiny jitter <= 1s for simultaneous listings)
    for i in range(1, len(t_days)):
        if t_days[i] <= t_days[i - 1]:
            t_days[i] = t_days[i - 1] + 1e-5

    mags = sub["mw_mean"].to_numpy(dtype=np.float64)
    lats = sub["lat"].to_numpy(dtype=np.float64)
    lons = sub["lon"].to_numpy(dtype=np.float64)
    n_ev = len(t_days)

    # Empirical mean GR beta above m0 for branching-ratio normalization
    mean_dm = max(float(np.mean(mags - m0)), 0.30)
    beta_emp = 1.0 / mean_dm

    # Estimate inhomogeneous background spatial density u_bg(x_i) [km^-2] via 35-km Gaussian KDE
    # on GK-declustered mainshocks (Zhuang et al., 2002) so background & triggering intensities
    # share exact physical units [events / day / km^2] without uniform-area bias.
    bg_mask = sub["is_mainshock_gk"].to_numpy(dtype=bool) if "is_mainshock_gk" in sub.columns else np.ones(n_ev, dtype=bool)
    bg_lats = lats[bg_mask]
    bg_lons = lons[bg_mask]
    bw_km = 35.0
    u_bg_i = np.empty(n_ev, dtype=np.float64)
    for i in range(n_ev):
        acc = 0.0
        for j in range(len(bg_lats)):
            dkm = haversine_km(lats[i], lons[i], bg_lats[j], bg_lons[j])
            acc += np.exp(-0.5 * (dkm / bw_km) ** 2)
        # 2D Gaussian normalizing constant 2 * pi * bw_km^2
        u_bg_i[i] = max(acc / (len(bg_lats) * 2.0 * np.pi * (bw_km**2)), 1.0 / 568790.0)

    # Precompute sparse causal triggering pairs (j < i, dist <= 160 km, dt <= 1825 days)
    src_list = []
    dst_list = []
    dt_list = []
    dr2_list = []
    for i in range(1, n_ev):
        ti = t_days[i]
        lati = lats[i]
        loni = lons[i]
        for j in range(i - 1, -1, -1):
            dt_ij = ti - t_days[j]
            if dt_ij > 1825.0:
                break
            d_km = haversine_km(lati, loni, lats[j], lons[j])
            if d_km <= 160.0:
                src_list.append(j)
                dst_list.append(i)
                dt_list.append(dt_ij)
                dr2_list.append(d_km * d_km)

    edge_src = np.asarray(src_list, dtype=np.int64)
    edge_dst = np.asarray(dst_list, dtype=np.int64)
    dt_edge = np.asarray(dt_list, dtype=np.float64)
    dr2_edge = np.asarray(dr2_list, dtype=np.float64)

    dm_vec = mags - m0
    dm_edge = dm_vec[edge_src]
    exp08_dm_edge = np.exp(0.8 * dm_edge)
    rem_days = np.maximum(total_days - t_days, 1e-4)
    m_span = 8.5 - m0

    with pm.Model() as model:
        # Priors matching docs/PRIORS.md Section 5
        mu_yr = pm.LogNormal("mu_yr", mu=np.log(8.0), sigma=0.55)
        mu_day = mu_yr / 365.2425

        eta_raw = pm.Beta("branching_ratio_raw", alpha=3.0, beta=2.0)
        eta = pm.Deterministic("branching_ratio", eta_raw * 0.95)
        alpha_frac = pm.Beta("alpha_frac", alpha=3.5, beta=2.5)
        alpha = pm.Deterministic("alpha", 0.50 + alpha_frac * min(1.85, 0.85 * beta_emp - 0.50))

        c_days = pm.LogNormal("c_days", mu=np.log(0.05), sigma=0.60)
        p_excess = pm.LogNormal("p_excess", mu=np.log(0.14), sigma=0.40)
        p_omori = pm.Deterministic("p_omori", 1.02 + pt.clip(p_excess, 0.01, 0.60))

        # Exact truncated-GR productivity normalization: E[exp(alpha*(M-m0))] on [m0, 8.5]
        mean_exp_alpha = (beta_emp / (beta_emp - alpha)) * (
            (1.0 - pt.exp(-(beta_emp - alpha) * m_span)) / (1.0 - np.exp(-beta_emp * m_span))
        )
        k0 = pm.Deterministic("k0", eta / mean_exp_alpha)

        # Isotropic spatial kernel normalization parameter d0_km [km]
        d0_km = pm.LogNormal("d0_km", mu=np.log(4.5), sigma=0.45)
        q_s = pm.TruncatedNormal("q_spatial", mu=1.70, sigma=0.18, lower=1.25, upper=2.40)

        # 1D sparse edge triggering contributions [events / day / km^2]
        prod_vec = k0 * pt.exp(alpha * dm_vec)
        prod_edge = prod_vec[edge_src]
        omori_edge = ((p_omori - 1.0) * (c_days ** (p_omori - 1.0))) / ((dt_edge + c_days) ** p_omori)
        d2_edge = (d0_km**2) * exp08_dm_edge
        spat_edge = ((q_s - 1.0) / (np.pi * d2_edge)) * ((1.0 + dr2_edge / (d2_edge + 1e-6)) ** (-q_s))
        edge_contrib = prod_edge * omori_edge * spat_edge

        lam_base = u_bg_i * mu_day
        lam_i = pt.inc_subtensor(lam_base[edge_dst], edge_contrib)

        integral_tot = mu_day * total_days + pt.sum(
            prod_vec * (1.0 - (c_days / (rem_days + c_days)) ** (p_omori - 1.0))
        )

        pm.Potential("etas_loglik", pt.sum(pt.log(lam_i + 1e-20)) - integral_tot)

    compiled = nutpie.compile_pymc_model(model)
    idata = nutpie.sample(
        compiled,
        chains=chains,
        draws=draws,
        tune=tune,
        target_accept=0.93,
        seed=seed,
        progress_bar=False,
    )

    post = idata.posterior
    summary = {
        "n_events_fitted": int(n_ev),
        "window_years": f"{start_year}-{end_year}",
        "m0": m0,
        "mu_yr_mean": round(float(post["mu_yr"].mean()), 3),
        "mu_yr_sd": round(float(post["mu_yr"].std()), 3),
        "branching_ratio_mean": round(float(post["branching_ratio"].mean()), 3),
        "branching_ratio_sd": round(float(post["branching_ratio"].std()), 3),
        "alpha_mean": round(float(post["alpha"].mean()), 3),
        "p_omori_mean": round(float(post["p_omori"].mean()), 3),
        "c_days_mean": round(float(post["c_days"].mean()), 4),
        "d0_km_mean": round(float(post["d0_km"].mean()), 2),
        "q_spatial_mean": round(float(post["q_spatial"].mean()), 3),
        "effective_total_rate_yr_mean": round(
            float((post["mu_yr"] / (1.0 - post["branching_ratio"])).mean()), 3
        ),
        "n_divergences": int(idata.sample_stats["diverging"].sum()) if "diverging" in idata.sample_stats else 0,
    }
    return idata, summary


@njit(cache=True)
def simulate_etas_catalog_single(
    horizon_yr: float,
    mu_yr: float,
    k0: float,
    alpha: float,
    c_days: float,
    p_omori: float,
    d0_km: float,
    q_spatial: float,
    zone_probs: np.ndarray,
    zone_b: np.ndarray,
    zone_mmax: np.ndarray,
    grid_lats_flat: np.ndarray,
    grid_lons_flat: np.ndarray,
    grid_cdf_flat: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    m0: float,
    rng_seed: int,
    max_events: int = 4000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Fast Numba branching-process spatiotemporal ETAS catalog generator over `horizon_yr`."""
    np.random.seed(rng_seed)
    horizon_days = horizon_yr * 365.2425

    out_t = np.empty(max_events, dtype=np.float64)
    out_lat = np.empty(max_events, dtype=np.float64)
    out_lon = np.empty(max_events, dtype=np.float64)
    out_mag = np.empty(max_events, dtype=np.float64)
    out_z = np.empty(max_events, dtype=np.int64)

    # 1. Immigrant background events ~ Poisson(mu_yr * horizon_yr)
    n_bg = np.random.poisson(mu_yr * horizon_yr)
    if n_bg > max_events:
        n_bg = max_events

    z_cdf = np.cumsum(zone_probs)
    z_cdf[-1] = 1.0

    count = 0
    for _ in range(n_bg):
        t = np.random.random() * horizon_days
        u_z = np.random.random()
        zi = 0
        while zi < len(z_cdf) - 1 and u_z > z_cdf[zi]:
            zi += 1

        # Spatial cell sample inside zone zi
        off = grid_offsets[zi]
        cnt = grid_counts[zi]
        u_sp = np.random.random()
        gi = 0
        while gi < cnt - 1 and u_sp > grid_cdf_flat[off + gi]:
            gi += 1
        lat = grid_lats_flat[off + gi] + (np.random.random() - 0.5) * 0.20
        lon = grid_lons_flat[off + gi] + (np.random.random() - 0.5) * 0.20

        # Truncated GR magnitude draw
        beta = zone_b[zi] * np.log(10.0)
        u_m = np.random.random()
        max_exp = 1.0 - np.exp(-beta * (zone_mmax[zi] - m0))
        mag = m0 - np.log(1.0 - u_m * max_exp) / beta

        out_t[count] = t
        out_lat[count] = lat
        out_lon[count] = lon
        out_mag[count] = mag
        out_z[count] = zi
        count += 1

    # 2. Branching cascade of triggered offspring generations
    head = 0
    while head < count and count < max_events:
        t_p = out_t[head]
        lat_p = out_lat[head]
        lon_p = out_lon[head]
        m_p = out_mag[head]
        z_p = out_z[head]
        head += 1

        lam_child = k0 * np.exp(alpha * (m_p - m0))
        n_ch = np.random.poisson(lam_child)
        if n_ch == 0:
            continue

        beta = zone_b[z_p] * np.log(10.0)
        max_exp = 1.0 - np.exp(-beta * (zone_mmax[z_p] - m0))
        d_scale = d0_km * np.exp(0.4 * (m_p - m0))

        for _ in range(n_ch):
            if count >= max_events:
                break
            # Inverse-CDF Omori time draw: dt = c * ((1 - u)^{-1/(p-1)} - 1)
            u_t = min(max(np.random.random(), 1e-12), 1.0 - 1e-12)
            dt = c_days * ((1.0 - u_t) ** (-1.0 / (p_omori - 1.0)) - 1.0)
            t_c = t_p + dt
            if t_c > horizon_days:
                continue

            # Inverse-CDF isotropic power-law spatial jump
            u_r = min(max(np.random.random(), 1e-12), 1.0 - 1e-9)
            r_km = d_scale * np.sqrt((1.0 - u_r) ** (-1.0 / (q_spatial - 1.0)) - 1.0)
            r_km = min(r_km, 180.0)
            theta = 2.0 * np.pi * np.random.random()
            dlat = (r_km * np.cos(theta)) / 111.195
            dlon = (r_km * np.sin(theta)) / (111.195 * max(0.2, np.cos(np.deg2rad(lat_p))))
            lat_c = min(max(lat_p + dlat, 25.5), 31.0)
            lon_c = min(max(lon_p + dlon, 79.5), 89.0)

            u_m = np.random.random()
            mag_c = m0 - np.log(1.0 - u_m * max_exp) / beta

            out_t[count] = t_c
            out_lat[count] = lat_c
            out_lon[count] = lon_c
            out_mag[count] = mag_c
            out_z[count] = z_p
            count += 1

    return out_lat[:count], out_lon[:count], out_mag[:count], out_z[:count], count


def bpt_50yr_conditional_rate_multiplier(
    elapsed_yr: float,
    mean_recurrence_yr: float,
    aperiodicity: float = 0.45,
    horizon_yr: float = 50.0,
) -> float:
    """Compute equivalent 50-year rate multiplier under Brownian Passage Time (BPT) renewal.

    Returns lambda_eq / (1 / mean_recurrence_yr), comparing time-dependent MHT strain accumulation
    against memoryless Poisson recurrence (Matthews et al., 2002, BSSA).
    """
    # Inverse Gaussian distribution with mean = mu, shape = mu / alpha^2
    # In scipy.stats.invgauss(mu_ig, scale=lam_ig): mean = mu_ig * scale, var = mu_ig^3 * scale^2
    # Matching mean = T_mean, CoV = alpha => mu_ig = alpha^2, scale = T_mean / alpha^2
    mu_ig = aperiodicity**2
    scale_ig = mean_recurrence_yr / (aperiodicity**2)
    s_t0 = float(stats.invgauss.sf(elapsed_yr, mu=mu_ig, scale=scale_ig))
    s_t1 = float(stats.invgauss.sf(elapsed_yr + horizon_yr, mu=mu_ig, scale=scale_ig))
    if s_t0 <= 1e-12:
        return 2.5
    p_cond = max(0.0, min(1.0 - 1e-9, (s_t0 - s_t1) / s_t0))
    lam_eq = -np.log(1.0 - p_cond) / horizon_yr
    lam_poisson = 1.0 / mean_recurrence_yr
    return float(lam_eq / lam_poisson)
