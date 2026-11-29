"""Command-line phase runner orchestrating Phases 2 through 6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bayesian_psha.completeness import EPOCHS_FROZEN_2014, compare_mc_across_epochs
from bayesian_psha.config import load_config, seed_everything, setup_logger
from bayesian_psha.data_fetch import acquire_harmonize_catalog
from bayesian_psha.declustering import decluster_catalog
from bayesian_psha.magnitudes import harmonize_catalog_magnitudes
from bayesian_psha.zones import assign_events_to_zones, load_tectonic_zones


def _compute_zone_counts(df_study_sub: pd.DataFrame, zones_list: list[Any]) -> dict[str, Any]:
    return {
        z.zone_id: {
            "area_km2": round(z.area_km2, 1),
            "n_all": int((df_study_sub["zone_id"] == z.zone_id).sum()),
            "n_gk_main": int(((df_study_sub["zone_id"] == z.zone_id) & df_study_sub["is_mainshock_gk"]).sum()),
            "n_reas_main": int(((df_study_sub["zone_id"] == z.zone_id) & df_study_sub["is_mainshock_reas"]).sum()),
            "n_mw_ge_4p5_gk": int(
                ((df_study_sub["zone_id"] == z.zone_id) & df_study_sub["is_mainshock_gk"] & (df_study_sub["mw_mean"] >= 4.5)).sum()
            ),
            "max_mw_obs": round(
                float(df_study_sub.loc[df_study_sub["zone_id"] == z.zone_id, "mw_mean"].max())
                if (df_study_sub["zone_id"] == z.zone_id).any()
                else 0.0,
                2,
            ),
        }
        for z in zones_list
    }


def run_phase2(cfg: dict[str, Any], logger: Any) -> dict[str, Any]:
    """Phase 2: Catalog acquisition, Mw harmonization, Mc comparison, declustering, zone assignment."""
    root = Path(cfg["_project_root"])
    mode = cfg["mode"]
    seed = int(cfg["seed"])
    seed_everything(seed)

    res_dir = root / "results" / mode
    interim_dir = root / "data" / "interim"
    res_dir.mkdir(parents=True, exist_ok=True)
    interim_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch & deduplicate catalogs
    fetched = acquire_harmonize_catalog(cfg, logger)
    df_raw = fetched["catalog"]

    # 2. Harmonize magnitudes to Mw on full (non-frozen 1900-2025) catalog
    n_mw_real = int(cfg["catalog"]["mw_realizations"])
    df_harm, mw_draws = harmonize_catalog_magnitudes(df_raw, n_realizations=n_mw_real, seed=seed)
    _, _ = harmonize_catalog_magnitudes(df_raw, n_realizations=10, seed=seed + 1, scheme="das2011")

    # 3. Assign non-frozen tectonic zones & decluster full 1900-2025 catalog
    zones_path = root / "data" / "processed" / "zones" / "himalayan_zones.geojson"
    zones = load_tectonic_zones(zones_path)
    df_zoned = assign_events_to_zones(df_harm, zones, cfg["region"]["bbox"])
    df_decl = decluster_catalog(df_zoned, mag_col="mw_mean")

    sort_idx = df_zoned.sort_values("time").index.to_numpy()
    mw_draws_sorted = mw_draws[sort_idx]

    df_study = df_decl[df_decl["in_study_bbox"]].reset_index(drop=True)
    n_mc_draws = 400 if mode == "smoke" else 1500
    mc_table_full, mc_post_full, stepp_df = compare_mc_across_epochs(
        df_study, mag_col="mw_mean", n_draws=n_mc_draws, seed=seed
    )
    mc_table_gk, _, _ = compare_mc_across_epochs(
        df_study[df_study["is_mainshock_gk"]].reset_index(drop=True),
        mag_col="mw_mean",
        n_draws=n_mc_draws,
        seed=seed + 50,
    )

    # 4. STRICTLY FROZEN 2014 PIPELINE (zero post-2014 leakage in Mw draws, zones, declustering, or Mc(t))
    train_end_yr = int(cfg["catalog"]["train_end_year"])
    freeze_cutoff = pd.Timestamp(f"{train_end_yr}-12-31T23:59:59Z")
    ts_raw = pd.to_datetime(df_raw["time"], utc=True)
    df_raw_2014 = df_raw.loc[ts_raw <= freeze_cutoff].reset_index(drop=True)

    df_harm_2014, mw_draws_2014 = harmonize_catalog_magnitudes(df_raw_2014, n_realizations=n_mw_real, seed=seed + 14)
    zones_2014_path = root / "data" / "processed" / "zones" / "himalayan_zones_frozen2014.geojson"
    zones_2014 = load_tectonic_zones(zones_2014_path)
    df_zoned_2014 = assign_events_to_zones(df_harm_2014, zones_2014, cfg["region"]["bbox"])
    df_decl_2014 = decluster_catalog(df_zoned_2014, mag_col="mw_mean")
    sort_idx_2014 = df_zoned_2014.sort_values("time").index.to_numpy()
    mw_draws_2014_sorted = mw_draws_2014[sort_idx_2014]

    df_study_2014 = df_decl_2014[df_decl_2014["in_study_bbox"]].reset_index(drop=True)
    mc_table_full_2014, _, _ = compare_mc_across_epochs(
        df_study_2014, mag_col="mw_mean", epochs=EPOCHS_FROZEN_2014, n_draws=n_mc_draws, seed=seed + 114
    )
    mc_table_gk_2014, _, _ = compare_mc_across_epochs(
        df_study_2014[df_study_2014["is_mainshock_gk"]].reset_index(drop=True),
        mag_col="mw_mean",
        epochs=EPOCHS_FROZEN_2014,
        n_draws=n_mc_draws,
        seed=seed + 164,
    )

    # Save processed interim artifacts (both full 1900-2025 and strictly frozen 1900-2014)
    cat_parquet = interim_dir / f"catalog_harmonized_{mode}.parquet"
    df_decl.to_parquet(cat_parquet, index=False)
    df_decl_2014.to_parquet(interim_dir / f"catalog_frozen2014_{mode}.parquet", index=False)

    np.savez_compressed(
        interim_dir / f"mw_mc_posteriors_{mode}.npz",
        mw_draws=mw_draws_sorted,
        mw_draws_frozen2014=mw_draws_2014_sorted,
        **{f"{ep}_mc90": post["mc90_draws"] for ep, post in mc_post_full.items()},
        **{f"{ep}_mc95": post["mc95_draws"] for ep, post in mc_post_full.items()},
        **{f"{ep}_mu_c": post["mu_c_draws"] for ep, post in mc_post_full.items()},
        **{f"{ep}_sigma_c": post["sigma_c_draws"] for ep, post in mc_post_full.items()},
    )
    mc_table_full.to_csv(res_dir / "mc_comparison_full.csv", index=False)
    mc_table_gk.to_csv(res_dir / "mc_comparison_gk.csv", index=False)
    mc_table_gk_2014.to_csv(res_dir / "mc_comparison_gk_frozen2014.csv", index=False)
    stepp_df.to_json(res_dir / "stepp_completeness.json", orient="records", indent=2)

    largest = (
        df_study.sort_values("mw_mean", ascending=False)[
            ["time", "lat", "lon", "depth_km", "mag_raw", "mag_type_raw", "mw_mean", "mw_sigma", "zone_id", "source_catalog"]
        ]
        .head(10)
        .copy()
    )
    largest["time"] = largest["time"].astype(str)

    zone_counts = _compute_zone_counts(df_study, zones)
    zone_counts_2014 = _compute_zone_counts(df_study_2014, zones_2014)

    frozen_2014_summary = {
        "freeze_cutoff_utc": f"{train_end_yr}-12-31T23:59:59Z",
        "n_total_with_buffer": int(len(df_decl_2014)),
        "n_study_bbox": int(len(df_study_2014)),
        "n_mainshocks_gardner_knopoff": int(df_study_2014["is_mainshock_gk"].sum()),
        "n_mainshocks_reasenberg": int(df_study_2014["is_mainshock_reas"].sum()),
        "fraction_removed_gk": round(1.0 - float(df_study_2014["is_mainshock_gk"].mean()), 4),
        "fraction_removed_reas": round(1.0 - float(df_study_2014["is_mainshock_reas"].mean()), 4),
        "mc_comparison_full": mc_table_full_2014.to_dict(orient="records"),
        "mc_comparison_gk": mc_table_gk_2014.to_dict(orient="records"),
        "zone_statistics": zone_counts_2014,
    }

    summary = {
        "mode": mode,
        "n_total_with_buffer": int(len(df_decl)),
        "n_study_bbox": int(len(df_study)),
        "n_mainshocks_gardner_knopoff": int(df_study["is_mainshock_gk"].sum()),
        "n_mainshocks_reasenberg": int(df_study["is_mainshock_reas"].sum()),
        "fraction_removed_gk": round(1.0 - float(df_study["is_mainshock_gk"].mean()), 4),
        "fraction_removed_reas": round(1.0 - float(df_study["is_mainshock_reas"].mean()), 4),
        "train_events_pre2015_study": int(len(df_study_2014)),
        "test_events_2015_2025_study": int(
            ((df_study["year"] >= cfg["catalog"]["test_start_year"]) & (df_study["year"] <= cfg["catalog"]["test_end_year"])).sum()
        ),
        "mc_comparison_full": mc_table_full.to_dict(orient="records"),
        "mc_comparison_gk": mc_table_gk.to_dict(orient="records"),
        "zone_statistics": zone_counts,
        "frozen_2014": frozen_2014_summary,
        "top10_largest_events": largest.to_dict(orient="records"),
    }
    out_json = res_dir / "phase2_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info(
        "Phase 2 complete (%s): %d study events (%d GK mainshocks, %d Reasenberg mainshocks)",
        mode,
        len(df_study),
        summary["n_mainshocks_gardner_knopoff"],
        summary["n_mainshocks_reasenberg"],
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Bayesian Himalayan PSHA Reproducible Pipeline")
    parser.add_argument("--phase", type=str, required=True, help="Phase number (2,3,4,5,6, or all)")
    parser.add_argument("--config", type=str, default="configs/prod.yaml", help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    root = Path(cfg["_project_root"])
    logger = setup_logger(f"bes.{cfg['mode']}", root / "logs" / f"pipeline_{cfg['mode']}.log")

    phases = ["2", "3", "4", "5", "6"] if args.phase == "all" else [args.phase]
    for ph in phases:
        if ph == "2":
            run_phase2(cfg, logger)
        elif ph == "3":
            from bayesian_psha.phase3_runner import run_phase3

            run_phase3(cfg, logger)
        elif ph == "4":
            from bayesian_psha.phase4_runner import run_phase4

            run_phase4(cfg, logger)
        elif ph == "5":
            from bayesian_psha.phase5_runner import run_phase5

            run_phase5(cfg, logger)
        elif ph == "6":
            from bayesian_psha.phase6_runner import run_phase6

            run_phase6(cfg, logger)
        else:
            raise ValueError(f"Unknown phase: {ph}")


if __name__ == "__main__":
    main()
