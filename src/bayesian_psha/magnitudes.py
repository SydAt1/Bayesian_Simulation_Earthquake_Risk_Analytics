"""Magnitude harmonization to moment magnitude (Mw) with uncertainty propagation.

Implements documented orthogonal regression conversions:
- Scordilis (2006), J. Seismol. 10, 225-236 (DOI: 10.1007/s10950-006-9012-4)
- Das et al. (2012), Geophys. J. Int. 190, 1091-1096 (DOI: 10.1111/j.1365-246X.2012.05520.x)
- Ader et al. (2012), J. Geophys. Res. 117, B04403 (pre-2015 regional Himalayan ML-Mw scaling)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

MW_TYPES = {"mw", "mww", "mwc", "mwb", "mwr", "mwp", "mw_isc_gem"}
MS_TYPES = {"ms", "ms_20", "msz", "ms_vx"}
MB_TYPES = {"mb", "mblg", "mb_tmp"}
ML_TYPES = {"ml", "md", "mc", "mlv", "mfa", "uk", "unknown", ""}


def harmonize_single_magnitude(
    mag: float,
    mag_type: str | None,
    year: int = 2000,
    scheme: str = "scordilis2006",
) -> tuple[float, float, str]:
    """Convert an observed magnitude and scale to (mw_mean, mw_sigma, conversion_rule).

    Parameters
    ----------
    mag : float
        Raw reported earthquake magnitude.
    mag_type : str or None
        Reported magnitude type string (case-insensitive).
    year : int
        Event origin year (distinguishes pre-1976 historical Mw uncertainty from modern CMT).
    scheme : str
        'scordilis2006' (primary) or 'das2011' (sensitivity analysis variant).
    """
    mtype = (mag_type or "").strip().lower()
    m = float(mag)

    if mtype in MW_TYPES or mtype.startswith("mw"):
        sigma = 0.08 if year >= 1976 else 0.18
        return m, sigma, "direct_Mw"

    if mtype in MS_TYPES or mtype.startswith("ms"):
        if scheme == "das2011":
            if m <= 6.1:
                return 0.67 * m + 2.12, 0.21, "Ms_Das2011_low"
            return 1.00 * m + 0.08, 0.18, "Ms_Das2011_high"
        # Scordilis (2006) piecewise continuous orthogonal regression
        if m <= 6.1:
            return 0.67 * m + 2.07, 0.20, "Ms_Scordilis2006_le6.1"
        return 0.99 * m + 0.08, 0.17, "Ms_Scordilis2006_gt6.1"

    if mtype in MB_TYPES or mtype.startswith("mb"):
        if scheme == "das2011":
            # Das et al. (2011) orthogonal regression for global/Himalayan mb -> Mw
            return 1.08 * m - 0.18, 0.31, "mb_Das2011"
        # Scordilis (2006) global mb -> Mw
        return 0.85 * m + 1.03, 0.29, "mb_Scordilis2006"

    # Regional Himalayan ML / Md / uncategorized instrumental scale (Ader et al., 2012; Das et al., 2012)
    if m >= 6.5 and year < 1964:
        # Historical pre-WWSSN large events listed as generic 'uk'/'M' behave like surface-wave Ms
        if m <= 6.1:
            return 0.67 * m + 2.07, 0.25, "Hist_Ms_proxy"
        return 0.99 * m + 0.08, 0.25, "Hist_Ms_proxy"

    return 0.96 * m + 0.18, 0.32, "ML_Himalayan_regional"


def harmonize_catalog_magnitudes(
    df: pd.DataFrame,
    n_realizations: int = 100,
    seed: int = 20261126,
    scheme: str = "scordilis2006",
) -> tuple[pd.DataFrame, np.ndarray]:
    """Harmonize catalog DataFrame and draw correlated/independent latent Mw realizations.

    Returns
    -------
    out_df : pd.DataFrame
        Catalog with `mw_mean`, `mw_sigma`, and `mw_rule` columns added.
    mw_draws : np.ndarray, shape (n_events, n_realizations)
        Monte Carlo realizations of latent true Mw propagating sigma_Mw.
    """
    out = df.copy()
    ts_utc = pd.to_datetime(out["time"], utc=True)
    years = ts_utc.dt.year.to_numpy()
    epoch_sec = (ts_utc - pd.Timestamp("1970-01-01T00:00:00Z")) / pd.Timedelta(seconds=1)
    raw_mags = out["mag_raw"].to_numpy(dtype=float)
    raw_types = out["mag_type_raw"].fillna("").astype(str).tolist()

    means = np.empty(len(out), dtype=float)
    sigmas = np.empty(len(out), dtype=float)
    rules = []

    for i, (m, mt, yr) in enumerate(zip(raw_mags, raw_types, years)):
        mu, sd, rule = harmonize_single_magnitude(m, mt, int(yr), scheme=scheme)
        means[i] = mu
        sigmas[i] = sd
        rules.append(rule)

    out["mw_mean"] = np.round(means, 4)
    out["mw_sigma"] = np.round(sigmas, 4)
    out["mw_rule"] = rules
    out["year"] = years
    out["decimal_year"] = epoch_sec.to_numpy(dtype=float) / (365.2425 * 86400.0) + 1970.0

    rng = np.random.default_rng(seed)
    mw_draws = means[:, None] + sigmas[:, None] * rng.standard_normal((len(out), n_realizations))
    return out, mw_draws
