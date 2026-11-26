"""Command-line phase runner orchestrating Phases 2 through 6."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from bayesian_psha.completeness import compare_mc_across_epochs
from bayesian_psha.config import load_config, seed_everything, setup_logger
from bayesian_psha.data_fetch import acquire_harmonize_catalog
from bayesian_psha.declustering import decluster_catalog
from bayesian_psha.magnitudes import harmonize_catalog_magnitudes
from bayesian_psha.zones import assign_events_to_zones, load_tectonic_zones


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

    # 2. Harmonize magnitudes to Mw with conversion uncertainty realizations
    n_mw_real = int(cfg["catalog"]["mw_realizations"])
    df_harm, mw_draws = harmonize_catalog_magnitudes(df_raw, n_realizations=n_mw_real, seed=seed)
    _, _ = harmonize_catalog_magnitudes(df_raw, n_realizations=10, seed=seed + 1, scheme="das2011")

    # 3. Assign tectonic zones
    zones_path = root / "data" / "processed" / "zones" / "himalayan_zones.geojson"
    zones = load_tectonic_zones(zones_path)
    df_zoned = assign_events_to_zones(df_harm, zones, cfg["region"]["bbox"])

    # 4. Decluster using Gardner-Knopoff (1974) and Reasenberg (1985)
    df_decl = decluster_catalog(df_zoned, mag_col="mw_mean")

    # Align mw_draws to chronological sort order of df_decl
    sort_idx = df_zoned.sort_values("time").index.to_numpy()
    mw_draws_sorted = mw_draws[sort_idx]

    # 5. Compare time-varying Mc methods on study-region catalog (and GK-declustered sensitivity)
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

    # Save processed interim artifacts
    cat_parquet = interim_dir / f"catalog_harmonized_{mode}.parquet"
    df_decl.to_parquet(cat_parquet, index=False)
    np.savez_compressed(
        interim_dir / f"mw_mc_posteriors_{mode}.npz",
        mw_draws=mw_draws_sorted,
        **{f"{ep}_mc90": post["mc90_draws"] for ep, post in mc_post_full.items()},
        **{f"{ep}_mc95": post["mc95_draws"] for ep, post in mc_post_full.items()},
        **{f"{ep}_mu_c": post["mu_c_draws"] for ep, post in mc_post_full.items()},
        **{f"{ep}_sigma_c": post["sigma_c_draws"] for ep, post in mc_post_full.items()},
    )
    mc_table_full.to_csv(res_dir / "mc_comparison_full.csv", index=False)
    mc_table_gk.to_csv(res_dir / "mc_comparison_gk.csv", index=False)
    stepp_df.to_json(res_dir / "stepp_completeness.json", orient="records", indent=2)

    # Notable historical/modern benchmark earthquakes check
    largest = (
        df_study.sort_values("mw_mean", ascending=False)[
            ["time", "lat", "lon", "depth_km", "mag_raw", "mag_type_raw", "mw_mean", "mw_sigma", "zone_id", "source_catalog"]
        ]
        .head(10)
        .copy()
    )
    largest["time"] = largest["time"].astype(str)

    zone_counts = {
        z.zone_id: {
            "area_km2": round(z.area_km2, 1),
            "n_all": int((df_study["zone_id"] == z.zone_id).sum()),
            "n_gk_main": int(((df_study["zone_id"] == z.zone_id) & df_study["is_mainshock_gk"]).sum()),
            "n_reas_main": int(((df_study["zone_id"] == z.zone_id) & df_study["is_mainshock_reas"]).sum()),
            "n_mw_ge_4p5_gk": int(
                ((df_study["zone_id"] == z.zone_id) & df_study["is_mainshock_gk"] & (df_study["mw_mean"] >= 4.5)).sum()
            ),
            "max_mw_obs": round(
                float(df_study.loc[df_study["zone_id"] == z.zone_id, "mw_mean"].max())
                if (df_study["zone_id"] == z.zone_id).any()
                else 0.0,
                2,
            ),
        }
        for z in zones
    }

    summary = {
        "mode": mode,
        "n_total_with_buffer": int(len(df_decl)),
        "n_study_bbox": int(len(df_study)),
        "n_mainshocks_gardner_knopoff": int(df_study["is_mainshock_gk"].sum()),
        "n_mainshocks_reasenberg": int(df_study["is_mainshock_reas"].sum()),
        "fraction_removed_gk": round(1.0 - float(df_study["is_mainshock_gk"].mean()), 4),
        "fraction_removed_reas": round(1.0 - float(df_study["is_mainshock_reas"].mean()), 4),
        "train_events_pre2015_study": int((df_study["year"] <= cfg["catalog"]["train_end_year"]).sum()),
        "test_events_2015_2025_study": int(
            ((df_study["year"] >= cfg["catalog"]["test_start_year"]) & (df_study["year"] <= cfg["catalog"]["test_end_year"])).sum()
        ),
        "mc_comparison_full": mc_table_full.to_dict(orient="records"),
        "mc_comparison_gk": mc_table_gk.to_dict(orient="records"),
        "zone_statistics": zone_counts,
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
