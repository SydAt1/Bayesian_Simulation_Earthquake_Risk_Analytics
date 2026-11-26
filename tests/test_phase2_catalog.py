"""Phase 2 unit tests: Mw harmonization, Mc estimators, declustering, and deduplication."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from bayesian_psha.completeness import (
    aki_utsu_b_value,
    estimate_mc_maxc,
    estimate_mc_mbs,
    estimate_stepp_completeness,
    fit_bayesian_mc_ogata_katsura,
)
from bayesian_psha.data_fetch import merge_and_deduplicate_catalogs
from bayesian_psha.declustering import decluster_catalog
from bayesian_psha.magnitudes import harmonize_catalog_magnitudes, harmonize_single_magnitude


def test_magnitude_harmonization_relations_and_uncertainty():
    # Direct modern Mw
    mw, sd, rule = harmonize_single_magnitude(7.8, "mww", year=2015)
    assert mw == pytest.approx(7.8)
    assert sd == pytest.approx(0.08)
    assert rule == "direct_Mw"

    # Pre-1976 historical Mw has wider sigma
    mw_h, sd_h, _ = harmonize_single_magnitude(8.2, "mw", year=1934)
    assert mw_h == pytest.approx(8.2)
    assert sd_h == pytest.approx(0.18)

    # Scordilis (2006) Ms bilinear check around 6.1
    mw_low, sd_low, _ = harmonize_single_magnitude(6.1, "Ms", year=1980)
    mw_high, sd_high, _ = harmonize_single_magnitude(6.2, "Ms", year=1980)
    assert mw_low == pytest.approx(0.67 * 6.1 + 2.07, abs=1e-4)
    assert mw_high == pytest.approx(0.99 * 6.2 + 0.08, abs=1e-4)
    assert abs(mw_high - mw_low) < 0.10
    assert sd_low == pytest.approx(0.20)
    assert sd_high == pytest.approx(0.17)

    # Scordilis (2006) mb conversion
    mw_mb, sd_mb, _ = harmonize_single_magnitude(5.0, "mb", year=1995)
    assert mw_mb == pytest.approx(0.85 * 5.0 + 1.03, abs=1e-4)
    assert sd_mb == pytest.approx(0.29)

    # Catalog realization propagation
    df = pd.DataFrame(
        {
            "time": ["2015-04-25T06:11:25Z", "1999-03-28T19:05:11Z"],
            "mag_raw": [7.8, 5.2],
            "mag_type_raw": ["mww", "mb"],
        }
    )
    out, draws = harmonize_catalog_magnitudes(df, n_realizations=2000, seed=42)
    assert draws.shape == (2, 2000)
    assert np.std(draws[0], ddof=1) == pytest.approx(0.08, abs=0.01)
    assert np.std(draws[1], ddof=1) == pytest.approx(0.29, abs=0.02)
    # Regression check for pandas 3.x microsecond datetime resolution
    assert out.iloc[0]["decimal_year"] == pytest.approx(2015.313, abs=0.01)
    assert out.iloc[1]["decimal_year"] == pytest.approx(1999.238, abs=0.01)


def test_mc_estimators_recover_synthetic_incomplete_catalog():
    rng = np.random.default_rng(12345)
    b_true = 1.0
    beta_true = b_true * np.log(10.0)
    mu_c_true = 4.60
    sigma_c_true = 0.18

    # Generate complete GR above 3.6 and thin via Ogata-Katsura detection curve
    raw_m = 3.6 + rng.exponential(scale=1.0 / beta_true, size=12000)
    det_prob = stats.norm.cdf((raw_m - mu_c_true) / sigma_c_true)
    observed_m = raw_m[rng.random(len(raw_m)) < det_prob]
    assert len(observed_m) > 800

    maxc = estimate_mc_maxc(observed_m, seed=1)
    mbs = estimate_mc_mbs(observed_m, seed=2)
    bayes = fit_bayesian_mc_ogata_katsura(
        observed_m, prior_mu_mean=4.5, prior_mu_sd=0.35, n_draws=600, seed=3
    )

    # True 90% completeness is 4.60 + 1.282*0.18 = 4.83
    assert abs(bayes["mu_c_mean"] - mu_c_true) < 0.15
    assert abs(bayes["b_mean"] - b_true) < 0.12
    assert 4.55 <= maxc["mc"] <= 5.15
    assert 4.50 <= mbs["mc"] <= 5.25

    # Check Aki-Utsu b-value above complete cutoff 5.1
    b_hat, b_err = aki_utsu_b_value(observed_m, mc=5.1)
    assert abs(b_hat - b_true) < 2.5 * b_err


def test_stepp_completeness_detects_incompleteness_horizon():
    rng = np.random.default_rng(99)
    # Complete since 1995 for M in [4.5, 5.0) at rate 6/yr, missing before 1995
    years_recent = rng.integers(1996, 2026, size=180)
    mags_recent = rng.uniform(4.55, 4.95, size=180)
    # Complete since 1900 for M in [6.0, 7.0)
    years_large = rng.integers(1900, 2026, size=60)
    mags_large = rng.uniform(6.05, 6.85, size=60)

    years = np.concatenate([years_recent, years_large])
    mags = np.concatenate([mags_recent, mags_large])
    stepp = estimate_stepp_completeness(years, mags, end_year=2025)

    row_small = stepp[stepp["mag_min"] == 4.5].iloc[0]
    row_large = stepp[stepp["mag_min"] == 6.0].iloc[0]
    assert 20 <= row_small["complete_duration_yr"] <= 40
    assert row_large["complete_duration_yr"] >= 100


def test_gardner_knopoff_and_reasenberg_declustering():
    # 5 well-separated background mainshocks + 25 tightly clustered aftershocks after event #2 (Mw 7.5)
    base_times = pd.to_datetime(
        [
            "2010-01-10T00:00:00Z",
            "2012-06-15T00:00:00Z",
            "2015-04-25T06:11:25Z",  # Mainshock Mw 7.5
            "2018-09-01T00:00:00Z",
            "2021-11-20T00:00:00Z",
        ],
        utc=True,
    )
    bg_df = pd.DataFrame(
        {
            "time": base_times,
            "lat": [29.5, 27.1, 28.15, 29.8, 26.8],
            "lon": [81.0, 87.5, 84.70, 80.5, 88.2],
            "mw_mean": [5.2, 5.4, 7.5, 5.1, 5.3],
        }
    )

    rng = np.random.default_rng(777)
    # Generate 25 aftershocks within 0.05 to 5.0 days and within ~15 km of (28.15, 84.70)
    dt_days = np.cumsum(rng.uniform(0.02, 0.20, size=25))
    as_times = pd.Timestamp("2015-04-25T06:11:25Z") + pd.to_timedelta(dt_days, unit="D")
    as_df = pd.DataFrame(
        {
            "time": as_times,
            "lat": 28.15 + rng.normal(0.0, 0.06, size=25),
            "lon": 84.70 + rng.normal(0.0, 0.06, size=25),
            "mw_mean": rng.uniform(4.2, 5.8, size=25),
        }
    )

    cat = pd.concat([bg_df, as_df], ignore_index=True)
    out = decluster_catalog(cat, mag_col="mw_mean")

    # Both GK and Reasenberg must keep the 5 independent mainshocks and remove the 25 synthetic aftershocks
    assert int(out["is_mainshock_gk"].sum()) == 5
    assert int(out["is_mainshock_reas"].sum()) == 5


def test_cross_catalog_deduplication_prefers_authoritative_mw():
    df_usgs = pd.DataFrame(
        {
            "source_catalog": ["USGS-ComCat"],
            "event_id": ["us1"],
            "time": pd.to_datetime(["1988-08-20T23:09:09Z"], utc=True),
            "lat": [26.75],
            "lon": [86.62],
            "depth_km": [57.0],
            "mag_raw": [6.6],
            "mag_type_raw": ["mb"],
            "mag_source": ["usgs"],
            "place": ["Nepal-India border"],
        }
    )
    df_isc = pd.DataFrame(
        {
            "source_catalog": ["ISC-GEM"],
            "event_id": ["isc_1"],
            "time": pd.to_datetime(["1988-08-20T23:09:11Z"], utc=True),
            "lat": [26.76],
            "lon": [86.61],
            "depth_km": [57.0],
            "mag_raw": [6.9],
            "mag_type_raw": ["Mw"],
            "mag_source": ["ISC-GEM"],
            "place": ["Nepal"],
        }
    )
    dedup, stats = merge_and_deduplicate_catalogs(df_usgs, df_isc)
    assert len(dedup) == 1
    assert stats["n_duplicates_removed"] == 1
    assert dedup.iloc[0]["source_catalog"] == "ISC-GEM"
    assert dedup.iloc[0]["mag_raw"] == pytest.approx(6.9)
