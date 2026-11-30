"""Classical Cornell-McGuire (1968/1976) PSHA Engine & Discrete Logic-Tree Baseline.

Provides:
1. Exact numerical area-source Cornell-McGuire integration over spatial zone sub-grids,
   doubly truncated Gutenberg-Richter magnitude bins, and lognormal GMM exceedance tails.
2. Standard 3-point discrete logic-tree epistemic propagation (27 source branches x 4 GMMs).
3. Direct point-estimate comparator for verifying exact numerical agreement with the
   Bayesian Monte Carlo engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numba import njit, prange
from shapely.geometry import Point

from bayesian_psha.declustering import haversine_km
from bayesian_psha.gmm import (
    GMM_NAMES,
    default_regime_gmm_weights,
    default_regime_gmm_weights_frozen2014,
    evaluate_gmm_single,
    period_index,
    regime_to_code,
)
from bayesian_psha.zones import TectonicZone


@dataclass
class DiscretizedZoneGrid:
    zone_id: str
    regime_code: int
    rake_deg: float
    dip_deg: float
    default_depth_km: float
    lats: np.ndarray
    lons: np.ndarray
    weights: np.ndarray


def discretize_zones(zones: list[TectonicZone], step_deg: float = 0.25) -> list[DiscretizedZoneGrid]:
    """Discretize each tectonic polygon onto an equal-area weighted spatial source grid."""
    grids: list[DiscretizedZoneGrid] = []
    for z in zones:
        minx, miny, maxx, maxy = z.polygon.bounds
        xs = np.arange(minx + 0.5 * step_deg, maxx, step_deg)
        ys = np.arange(miny + 0.5 * step_deg, maxy, step_deg)
        pts_lat = []
        pts_lon = []
        pts_w = []
        for lat in ys:
            for lon in xs:
                if z.polygon.covers(Point(float(lon), float(lat))):
                    pts_lat.append(float(lat))
                    pts_lon.append(float(lon))
                    pts_w.append(float(np.cos(np.deg2rad(lat))))
        if not pts_lat:
            c = z.polygon.centroid
            pts_lat = [float(c.y)]
            pts_lon = [float(c.x)]
            pts_w = [1.0]
        w_arr = np.asarray(pts_w, dtype=np.float64)
        w_arr /= np.sum(w_arr)
        grids.append(
            DiscretizedZoneGrid(
                zone_id=z.zone_id,
                regime_code=regime_to_code(z.regime),
                rake_deg=z.rake_deg,
                dip_deg=z.dip_deg,
                default_depth_km=z.default_depth_km,
                lats=np.asarray(pts_lat, dtype=np.float64),
                lons=np.asarray(pts_lon, dtype=np.float64),
                weights=w_arr,
            )
        )
    return grids


@njit(cache=True)
def _norm_sf(z: float) -> float:
    """Standard normal survival function 1 - Phi(z) via Abramowitz & Stegun erfc approximation."""
    # Exact to < 1.5e-7 across all z
    x = abs(z) / np.sqrt(2.0)
    t = 1.0 / (1.0 + 0.3275911 * x)
    poly = t * (
        0.254829592
        + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429)))
    )
    erfc_x = poly * np.exp(-(x * x))
    return 0.5 * erfc_x if z >= 0.0 else 1.0 - 0.5 * erfc_x


@njit(cache=True)
def truncated_gr_bin_probs(
    m_centers: np.ndarray,
    dm: float,
    m_min: float,
    m_max: float,
    b_val: float,
) -> np.ndarray:
    """Exact doubly truncated Gutenberg-Richter probability mass across magnitude bins."""
    n_m = len(m_centers)
    probs = np.zeros(n_m, dtype=np.float64)
    if m_max <= m_min + 1e-6:
        return probs
    beta = b_val * np.log(10.0)
    denom = 1.0 - np.exp(-beta * (m_max - m_min))
    if denom <= 1e-12:
        return probs

    for k in range(n_m):
        lo = max(m_min, m_centers[k] - 0.5 * dm)
        hi = min(m_max, m_centers[k] + 0.5 * dm)
        if hi > lo:
            probs[k] = (np.exp(-beta * (lo - m_min)) - np.exp(-beta * (hi - m_min))) / denom
    s = np.sum(probs)
    if s > 0.0:
        probs /= s
    return probs


@njit(cache=True)
def compute_site_annual_exceedance_rates(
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
    grid_w_flat: np.ndarray,
    grid_offsets: np.ndarray,
    grid_counts: np.ndarray,
    zone_regimes: np.ndarray,
    zone_rakes: np.ndarray,
    zone_dips: np.ndarray,
    zone_depths: np.ndarray,
    m_min: float = 4.5,
    dm: float = 0.1,
) -> np.ndarray:
    """Exact Cornell-McGuire annual rate of exceedance nu(y) for a single parameter vector."""
    n_iml = len(ln_iml_grid)
    nu = np.zeros(n_iml, dtype=np.float64)
    n_zones = len(zone_lambdas)
    n_m = int(round((9.2 - m_min) / dm))
    m_centers = m_min + (np.arange(n_m, dtype=np.float64) + 0.5) * dm

    for z in range(n_zones):
        lam_z = zone_lambdas[z]
        if lam_z <= 1e-12:
            continue
        pmag = truncated_gr_bin_probs(m_centers, dm, m_min, zone_mmax[z], zone_b_vals[z])
        start = grid_offsets[z]
        cnt = grid_counts[z]
        reg = zone_regimes[z]
        rake = zone_rakes[z]
        dip = zone_dips[z]
        dep = zone_depths[z]

        for j in range(cnt):
            idx = start + j
            repi = haversine_km(site_lat, site_lon, grid_lats_flat[idx], grid_lons_flat[idx])
            if repi > 320.0:
                continue
            w_spatial = grid_w_flat[idx]
            for k in range(n_m):
                pk = pmag[k]
                if pk <= 1e-12:
                    continue
                rate_ijk = lam_z * w_spatial * pk
                mw = m_centers[k]
                n_gmms = zone_gmm_weights.shape[1]
                for g in range(n_gmms):
                    wg = zone_gmm_weights[z, g]
                    if wg <= 1e-9:
                        continue
                    mu, sig = evaluate_gmm_single(
                        g, p_idx, mw, repi, dep, dip, rake, reg, vs30, z1p0, z2p5
                    )
                    inv_sig = 1.0 / sig
                    w_tot = rate_ijk * wg
                    for q in range(n_iml):
                        z_std = (ln_iml_grid[q] - mu) * inv_sig
                        if z_std < 5.5:
                            nu[q] += w_tot * _norm_sf(z_std)
    return nu


def pack_zone_grids(grids: list[DiscretizedZoneGrid]) -> dict[str, np.ndarray]:
    """Pack ragged zone spatial grids into contiguous NumPy arrays for Numba acceleration."""
    offsets = np.zeros(len(grids), dtype=np.int64)
    counts = np.zeros(len(grids), dtype=np.int64)
    cur = 0
    for i, g in enumerate(grids):
        offsets[i] = cur
        counts[i] = len(g.lats)
        cur += len(g.lats)
    return {
        "lats": np.concatenate([g.lats for g in grids]),
        "lons": np.concatenate([g.lons for g in grids]),
        "weights": np.concatenate([g.weights for g in grids]),
        "offsets": offsets,
        "counts": counts,
        "regimes": np.array([g.regime_code for g in grids], dtype=np.int64),
        "rakes": np.array([g.rake_deg for g in grids], dtype=np.float64),
        "dips": np.array([g.dip_deg for g in grids], dtype=np.float64),
        "depths": np.array([g.default_depth_km for g in grids], dtype=np.float64),
    }


def interpolate_return_period_iml(iml_grid: np.ndarray, annual_rates: np.ndarray, return_period_yr: float) -> float:
    """Log-log interpolation of ground-motion level corresponding to target annual exceedance rate 1/T_R."""
    target_rate = 1.0 / float(return_period_yr)
    valid = annual_rates > 1e-12
    if not np.any(valid):
        return 0.0
    x_ln_iml = np.log(iml_grid[valid])
    y_ln_rate = np.log(annual_rates[valid])
    # annual_rates is monotonically decreasing with iml_grid -> reverse for np.interp
    ln_y_rev = y_ln_rate[::-1]
    ln_x_rev = x_ln_iml[::-1]
    ln_target = np.log(target_rate)
    if ln_target <= ln_y_rev[0]:
        # Extrapolate upper tail linearly in log-log space
        if len(ln_y_rev) >= 2 and ln_y_rev[1] != ln_y_rev[0]:
            slope = (ln_x_rev[0] - ln_x_rev[1]) / (ln_y_rev[0] - ln_y_rev[1])
            return float(np.exp(ln_x_rev[0] + slope * (ln_target - ln_y_rev[0])))
        return float(np.exp(ln_x_rev[0]))
    if ln_target >= ln_y_rev[-1]:
        return float(np.exp(ln_x_rev[-1]))
    return float(np.exp(np.interp(ln_target, ln_y_rev, ln_x_rev)))


def fit_weichert_classical_parameters(
    df_main: pd.DataFrame,
    zones: list[TectonicZone],
    epoch_mc_table: list[dict[str, Any]],
    max_year: int = 2025,
    m_min: float = 4.5,
    dm: float = 0.1,
    apply_tinti_mulargia: bool = True,
) -> list[dict[str, float]]:
    """Weichert (1980) uneven-completeness maximum-likelihood estimator per tectonic zone.

    When `apply_tinti_mulargia=True` (default), applies the Tinti & Mulargia (1985, BSSA 75:1681-1697)
    Gaussian magnitude-uncertainty rate-inflation correction:
        lambda_true = lambda_apparent * exp(-0.5 * beta^2 * mean(sigma_Mw^2)),
    where beta = b * ln(10).
    """
    m_bins = np.arange(m_min, 9.0, dm)
    m_centers = m_bins + 0.5 * dm
    # Effective complete exposure time Teff(m) across historical/instrumental epochs
    t_eff = np.zeros(len(m_centers), dtype=np.float64)
    for ep in epoch_mc_table:
        y0 = int(ep["start_year"])
        y1 = min(int(ep["end_year"]), max_year)
        if y1 < y0:
            continue
        dur = float(y1 - y0 + 1)
        mc_ep = float(ep["mc_maxc"])
        t_eff += np.where(m_centers >= mc_ep - 0.05, dur, 0.0)
    t_eff = np.maximum(t_eff, 10.0)

    # Regional fallback b-value across all zones
    all_sub = df_main[(df_main["year"] <= max_year) & (df_main["mw_mean"] >= 4.8)]["mw_mean"].to_numpy()
    b_reg = float(np.log10(np.e) / max(np.mean(all_sub) - 4.75, 0.25)) if len(all_sub) >= 15 else 1.00
    b_reg = float(np.clip(b_reg, 0.75, 1.35))

    out_params = []
    for z in zones:
        sub = df_main[(df_main["zone_id"] == z.zone_id) & (df_main["year"] <= max_year)]
        # Count events only in (epoch, mag) cells that are complete under MAXC
        counts = np.zeros(len(m_centers), dtype=np.float64)
        for ep in epoch_mc_table:
            y0 = int(ep["start_year"])
            y1 = min(int(ep["end_year"]), max_year)
            if y1 < y0:
                continue
            mc_ep = float(ep["mc_maxc"])
            ep_mags = sub[(sub["year"] >= y0) & (sub["year"] <= y1) & (sub["mw_mean"] >= max(m_min, mc_ep - 0.05))]["mw_mean"].to_numpy()
            if len(ep_mags) > 0:
                c_ep, _ = np.histogram(ep_mags, bins=np.append(m_bins, m_bins[-1] + dm))
                counts += c_ep

        n_tot = float(np.sum(counts))
        mmax_mid = z.mmax_prior_mean
        if n_tot < 8:
            b_hat = b_reg
            b_sd = 0.16
        else:
            # Solve Weichert (1980) 1D score equation for beta = b * ln(10) on [0.55, 1.65]
            b_grid = np.linspace(0.55, 1.65, 221)
            best_ll = -1e18
            b_hat = b_reg
            valid_k = m_centers <= mmax_mid
            c_v = counts[valid_k]
            m_v = m_centers[valid_k]
            t_v = t_eff[valid_k]
            for bg in b_grid:
                beta = bg * np.log(10.0)
                w = t_v * np.exp(-beta * (m_v - m_min))
                w_sum = np.sum(w)
                if w_sum <= 0:
                    continue
                ll = np.sum(c_v * np.log(w / w_sum + 1e-30))
                if ll > best_ll:
                    best_ll = ll
                    b_hat = float(bg)
            b_sd = float(np.clip(b_hat / np.sqrt(max(n_tot, 4.0)), 0.06, 0.22))

        # Weichert MLE rate lambda_z above m_min (apparent rate before magnitude-error correction)
        beta_hat = b_hat * np.log(10.0)
        valid_k = m_centers <= mmax_mid
        pmag = truncated_gr_bin_probs(m_centers, dm, m_min, mmax_mid, b_hat)
        eff_denom = float(np.sum(t_eff[valid_k] * pmag[valid_k]))
        lam_hat_raw = max(n_tot, 0.5) / max(eff_denom, 1.0)
        lam_sd_raw = lam_hat_raw / np.sqrt(max(n_tot, 1.0))

        # Tinti & Mulargia (1985) Gaussian magnitude-uncertainty rate correction:
        # lambda_apparent = lambda_true * exp(+0.5 * beta^2 * sigma_Mw^2)
        sub_m = sub[sub["mw_mean"] >= m_min]
        if "mw_sigma" in sub_m.columns and len(sub_m) > 0:
            mw_var_z = float(np.mean(sub_m["mw_sigma"].to_numpy(dtype=np.float64) ** 2))
        else:
            mw_var_z = 0.04
        tm_factor = float(np.exp(0.5 * (beta_hat**2) * mw_var_z))
        if apply_tinti_mulargia:
            lam_hat = lam_hat_raw / tm_factor
            lam_sd = lam_sd_raw / tm_factor
        else:
            lam_hat = lam_hat_raw
            lam_sd = lam_sd_raw

        out_params.append(
            {
                "zone_id": z.zone_id,
                "n_complete_events": n_tot,
                "lambda_mle": float(lam_hat),
                "lambda_sd": float(lam_sd),
                "lambda_mle_uncorrected": float(lam_hat_raw),
                "lambda_sd_uncorrected": float(lam_sd_raw),
                "mw_var": float(mw_var_z),
                "tinti_mulargia_factor": float(tm_factor),
                "tinti_mulargia_applied": bool(apply_tinti_mulargia),
                "b_mle": float(b_hat),
                "b_sd": float(b_sd),
                "mmax_low": float(max(z.mmax_prior_min, z.mmax_prior_mean - 0.30)),
                "mmax_mid": float(z.mmax_prior_mean),
                "mmax_high": float(min(z.mmax_prior_max, z.mmax_prior_mean + 0.30)),
            }
        )
    return out_params


def run_classical_logic_tree_psha(
    sites: dict[str, dict[str, float]],
    iml_grid: np.ndarray,
    uhs_periods: list[float],
    zones: list[TectonicZone],
    packed_grids: dict[str, np.ndarray],
    weichert_params: list[dict[str, float]],
    frozen_2014: bool = False,
) -> dict[str, Any]:
    """Evaluate classical 108-branch discrete logic tree (27 source parameter branches x 4 GMMs)."""
    ln_iml = np.log(iml_grid)
    n_z = len(zones)
    active_gmms = (0, 1, 2, 4) if frozen_2014 else (0, 1, 2, 3)
    n_cols = 5 if frozen_2014 else 4

    # Construct 3x3x3 = 27 correlated/discrete logic-tree branches (b: [0.2,0.6,0.2], lam: [0.2,0.6,0.2], Mmax: [0.2,0.5,0.3])
    b_mults = [(-1.28, 0.20), (0.0, 0.60), (1.28, 0.20)]
    l_mults = [(-1.28, 0.20), (0.0, 0.60), (1.28, 0.20)]
    m_keys = [("mmax_low", 0.20), ("mmax_mid", 0.50), ("mmax_high", 0.30)]

    branches = []
    for db, wb in b_mults:
        for dl, wl in l_mults:
            for mk, wm in m_keys:
                for g_idx in active_gmms:
                    g_weights = np.zeros((n_z, n_cols), dtype=np.float64)
                    w_g_avg = 0.0
                    for zi, z in enumerate(zones):
                        rw = (
                            default_regime_gmm_weights_frozen2014(z.regime)
                            if frozen_2014
                            else default_regime_gmm_weights(z.regime)
                        )
                        g_weights[zi, g_idx] = 1.0
                        w_g_avg += rw[g_idx] / n_z
                    lam_vec = np.array(
                        [max(0.02, p["lambda_mle"] + dl * p["lambda_sd"]) for p in weichert_params],
                        dtype=np.float64,
                    )
                    b_vec = np.array(
                        [np.clip(p["b_mle"] + db * p["b_sd"], 0.55, 1.65) for p in weichert_params],
                        dtype=np.float64,
                    )
                    mmax_vec = np.array([p[mk] for p in weichert_params], dtype=np.float64)
                    branches.append((wb * wl * wm * w_g_avg, lam_vec, b_vec, mmax_vec, g_weights))

    total_w = sum(b[0] for b in branches)
    branches = [(b[0] / total_w, b[1], b[2], b[3], b[4]) for b in branches]

    results: dict[str, Any] = {}
    for sname, sinfo in sites.items():
        pga_branch_rates = np.zeros((len(branches), len(iml_grid)), dtype=np.float64)
        b_weights = np.array([b[0] for b in branches], dtype=np.float64)
        for bi, (bw, lv, bv, mv, gw) in enumerate(branches):
            pga_branch_rates[bi] = compute_site_annual_exceedance_rates(
                sinfo["lat"],
                sinfo["lon"],
                sinfo["vs30"],
                sinfo["z1p0"],
                sinfo["z2p5"],
                0,
                ln_iml,
                lv,
                bv,
                mv,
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
        mean_rate = np.sum(b_weights[:, None] * pga_branch_rates, axis=0)
        pga475_branches = np.array([interpolate_return_period_iml(iml_grid, r, 475.0) for r in pga_branch_rates])
        pga2475_branches = np.array([interpolate_return_period_iml(iml_grid, r, 2475.0) for r in pga_branch_rates])

        # Weighted quantiles helper
        def _wq(vals: np.ndarray, w: np.ndarray, q: float) -> float:
            idx = np.argsort(vals)
            cw = np.cumsum(w[idx])
            return float(np.interp(q, cw, vals[idx]))

        # Point-mean classical curve (central parameter branch + regime-weighted GMM mean)
        mean_lam = np.array([p["lambda_mle"] for p in weichert_params], dtype=np.float64)
        mean_b = np.array([p["b_mle"] for p in weichert_params], dtype=np.float64)
        mean_mmax = np.array([p["mmax_mid"] for p in weichert_params], dtype=np.float64)
        mean_gw = np.vstack(
            [
                default_regime_gmm_weights_frozen2014(z.regime)
                if frozen_2014
                else default_regime_gmm_weights(z.regime)
                for z in zones
            ]
        )
        point_mean_rate = compute_site_annual_exceedance_rates(
            sinfo["lat"],
            sinfo["lon"],
            sinfo["vs30"],
            sinfo["z1p0"],
            sinfo["z2p5"],
            0,
            ln_iml,
            mean_lam,
            mean_b,
            mean_mmax,
            mean_gw,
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

        uhs_475 = []
        uhs_2475 = []
        for per in uhs_periods:
            pi = period_index(per)
            # Weighted average across logic tree branches at period pi
            per_rate = np.zeros(len(iml_grid), dtype=np.float64)
            for bw, lv, bv, mv, gw in branches:
                per_rate += bw * compute_site_annual_exceedance_rates(
                    sinfo["lat"],
                    sinfo["lon"],
                    sinfo["vs30"],
                    sinfo["z1p0"],
                    sinfo["z2p5"],
                    pi,
                    ln_iml,
                    lv,
                    bv,
                    mv,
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
            uhs_475.append(round(interpolate_return_period_iml(iml_grid, per_rate, 475.0), 4))
            uhs_2475.append(round(interpolate_return_period_iml(iml_grid, per_rate, 2475.0), 4))

        results[sname] = {
            "iml_grid_g": [float(x) for x in iml_grid],
            "mean_annual_rate": [float(x) for x in mean_rate],
            "mean_pexc_50yr": [float(1.0 - np.exp(-50.0 * x)) for x in mean_rate],
            "pga_475_mean_curve": round(interpolate_return_period_iml(iml_grid, mean_rate, 475.0), 4),
            "pga_2475_mean_curve": round(interpolate_return_period_iml(iml_grid, mean_rate, 2475.0), 4),
            "pga_475_point_mean": round(interpolate_return_period_iml(iml_grid, point_mean_rate, 475.0), 4),
            "pga_2475_point_mean": round(interpolate_return_period_iml(iml_grid, point_mean_rate, 2475.0), 4),
            "pga_475_ci90": [round(_wq(pga475_branches, b_weights, 0.05), 4), round(_wq(pga475_branches, b_weights, 0.95), 4)],
            "pga_2475_ci90": [round(_wq(pga2475_branches, b_weights, 0.05), 4), round(_wq(pga2475_branches, b_weights, 0.95), 4)],
            "uhs_periods_s": [float(p) for p in uhs_periods],
            "uhs_475_g": uhs_475,
            "uhs_2475_g": uhs_2475,
            "point_estimate_params": {
                "lambda": [float(x) for x in mean_lam],
                "b": [float(x) for x in mean_b],
                "mmax": [float(x) for x in mean_mmax],
            },
        }
    return results
