"""Earthquake catalog declustering: Gardner-Knopoff (1974) and Reasenberg (1985).

References
----------
- Gardner, J. K., & Knopoff, L. (1974). Bull. Seismol. Soc. Am., 64(5), 1363-1367.
- Reasenberg, P. (1985). J. Geophys. Res., 90(B7), 5479-5495.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numba import njit

EARTH_RADIUS_KM = 6371.0088


@njit(cache=True)
def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Fast spherical great-circle epicentral distance in kilometers."""
    dlat = np.deg2rad(lat2 - lat1)
    dlon = np.deg2rad(lon2 - lon1)
    r1 = np.deg2rad(lat1)
    r2 = np.deg2rad(lat2)
    a = np.sin(0.5 * dlat) ** 2 + np.cos(r1) * np.cos(r2) * np.sin(0.5 * dlon) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(min(1.0, np.sqrt(a)))


@njit(cache=True)
def _gardner_knopoff_core(
    times_days: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    mags: np.ndarray,
    window_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Identify dependent events (foreshocks + aftershocks) via Gardner & Knopoff (1974).

    Events are processed in descending magnitude order so larger mainshocks claim
    surrounding dependent events in both forward (aftershock) and backward (foreshock) windows.
    """
    n = len(mags)
    order = np.argsort(-mags)  # Descending magnitude
    cluster_id = np.arange(n, dtype=np.int64)
    is_dependent = np.zeros(n, dtype=np.bool_)

    for idx_pos in range(n):
        i = order[idx_pos]
        if is_dependent[i]:
            continue
        m = mags[i]
        # Gardner & Knopoff (1974) standard polynomial approximation (Uhrhammer / van Stiphout)
        dist_win_km = window_scale * (10.0 ** (0.1238 * m + 0.983))
        if m >= 6.5:
            time_win_days = window_scale * (10.0 ** (0.032 * m + 2.7389))
        else:
            time_win_days = window_scale * (10.0 ** (0.5409 * m - 0.547))
        # Foreshock window (shorter precursory window: 0.5 * T(M), capped at 30 days for M<6.5)
        fore_win_days = min(0.5 * time_win_days, 60.0)

        ti = times_days[i]
        for j in range(n):
            if i == j:
                continue
            dt = times_days[j] - ti
            if dt < -fore_win_days or dt > time_win_days:
                continue
            if mags[j] > m:
                continue
            if mags[j] == m and j < i:
                continue
            dkm = haversine_km(lats[i], lons[i], lats[j], lons[j])
            if dkm <= dist_win_km:
                is_dependent[j] = True
                cluster_id[j] = cluster_id[i]

    is_mainshock = ~is_dependent
    return is_mainshock, cluster_id


@njit(cache=True)
def _reasenberg_core(
    times_days: np.ndarray,
    lats: np.ndarray,
    lons: np.ndarray,
    mags: np.ndarray,
    rfact: float = 10.0,
    xmeff: float = 4.0,
    xk: float = 0.5,
    p_conf: float = 0.95,
    tau_min_days: float = 1.0,
    tau_max_days: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Reasenberg (1985) physical interaction-zone declustering with Union-Find transitive linking."""
    n = len(mags)
    parent = np.arange(n, dtype=np.int64)
    cluster_max_mag = mags.copy()
    cluster_max_time = times_days.copy()

    # Source radius r0(M) = 0.011 * 10^(0.4 * M) km (Kanamori & Anderson circular crack scaling)
    r0 = 0.011 * (10.0 ** (0.4 * mags))
    c_factor = -np.log(1.0 - p_conf)

    for j in range(1, n):
        tj = times_days[j]
        # Scan backward within maximum possible look-ahead window
        for i in range(j - 1, -1, -1):
            dt_anchor = tj - times_days[i]
            if dt_anchor > tau_max_days * 4.0:
                # Quick skip only if also beyond cluster max look-ahead
                pass
            if dt_anchor > 365.0:
                break

            # Find root of i
            ri = i
            while parent[ri] != ri:
                ri = parent[ri]

            m_cmax = cluster_max_mag[ri]
            t_cmax = cluster_max_time[ri]

            # Reasenberg (1985) Eq. 3 look-ahead time tau
            dm = max(0.0, m_cmax - xmeff - xk * m_cmax if xk > 0 else m_cmax - xmeff)
            # Standard Reasenberg delta_M = (1 - xk)*M_max - M_min_eff
            delta_m = (1.0 - xk) * m_cmax - xmeff
            dt_since_max = max(0.01, tj - t_cmax)
            tau = c_factor * dt_since_max * (10.0 ** (-2.0 * delta_m / 3.0))
            if tau < tau_min_days:
                tau = tau_min_days
            elif tau > tau_max_days:
                tau = tau_max_days

            if (tj - times_days[i]) > tau:
                continue

            # Spatial interaction distance: rfact * r0(M_i) + r0(M_cmax)
            r_int = max(5.0, rfact * r0[i] + r0[j])
            dkm = haversine_km(lats[i], lons[i], lats[j], lons[j])
            if dkm <= r_int:
                # Union clusters of i and j
                rj = j
                while parent[rj] != rj:
                    rj = parent[rj]
                if ri != rj:
                    if ri < rj:
                        parent[rj] = ri
                        if cluster_max_mag[rj] > cluster_max_mag[ri]:
                            cluster_max_mag[ri] = cluster_max_mag[rj]
                            cluster_max_time[ri] = cluster_max_time[rj]
                    else:
                        parent[ri] = rj
                        if cluster_max_mag[ri] > cluster_max_mag[rj]:
                            cluster_max_mag[rj] = cluster_max_mag[ri]
                            cluster_max_time[rj] = cluster_max_time[ri]

    # Path compression and mainshock selection (largest magnitude in each cluster)
    roots = np.empty(n, dtype=np.int64)
    for k in range(n):
        r = k
        while parent[r] != r:
            r = parent[r]
        roots[k] = r

    is_mainshock = np.zeros(n, dtype=np.bool_)
    # Identify single mainshock per root (highest mag; earliest tie-breaker)
    best_idx = np.full(n, -1, dtype=np.int64)
    best_mag = np.full(n, -999.0, dtype=np.float64)
    for k in range(n):
        r = roots[k]
        if mags[k] > best_mag[r]:
            best_mag[r] = mags[k]
            best_idx[r] = k

    for k in range(n):
        if best_idx[k] >= 0:
            is_mainshock[best_idx[k]] = True

    return is_mainshock, roots


def decluster_catalog(
    df: pd.DataFrame,
    mag_col: str = "mw_mean",
    gk_window_scale: float = 1.0,
) -> pd.DataFrame:
    """Sort catalog chronologically and apply both Gardner-Knopoff (1974) and Reasenberg (1985)."""
    out = df.sort_values("time").reset_index(drop=True).copy()
    ts_utc = pd.to_datetime(out["time"], utc=True)
    t_sec = ((ts_utc - ts_utc.iloc[0]) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)
    times_days = t_sec / 86400.0
    lats = out["lat"].to_numpy(dtype=np.float64)
    lons = out["lon"].to_numpy(dtype=np.float64)
    mags = out[mag_col].to_numpy(dtype=np.float64)

    gk_main, gk_cid = _gardner_knopoff_core(times_days, lats, lons, mags, gk_window_scale)
    reas_main, reas_cid = _reasenberg_core(times_days, lats, lons, mags)

    out["is_mainshock_gk"] = gk_main
    out["cluster_id_gk"] = gk_cid
    out["is_mainshock_reas"] = reas_main
    out["cluster_id_reas"] = reas_cid
    return out
