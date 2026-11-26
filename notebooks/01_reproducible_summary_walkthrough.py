"""Reproducible Exploratory & Summary Analysis Script (Companion to Notebooks)."""

from __future__ import annotations

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def summarize_results(mode: str = "prod") -> None:
    res_dir = PROJECT_ROOT / "results" / mode
    p2 = json.loads((res_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    p3 = json.loads((res_dir / "phase3_summary.json").read_text(encoding="utf-8"))
    p4 = json.loads((res_dir / "phase4_summary.json").read_text(encoding="utf-8"))
    p5 = json.loads((res_dir / "phase5_summary.json").read_text(encoding="utf-8"))

    print(f"=== Reproducible Audit Summary ({mode.upper()}) ===")
    print(f"Study Events: {p2['n_study_bbox']} | GK Mainshocks: {p2['n_mainshocks_gardner_knopoff']} | Reasenberg: {p2['n_mainshocks_reasenberg']}")
    print(f"MCMC Max R-hat: {p3['mcmc_diagnostics']['hierarchical_truncated_gr']['max_rhat']} | Divergences: {p3['mcmc_diagnostics']['hierarchical_truncated_gr']['n_divergences']}")
    print(f"Kathmandu 475-yr PGA: {p4['focus_sites_hazard']['Kathmandu']['pga_475_mean_curve_g']}g (90% CI {p4['focus_sites_hazard']['Kathmandu']['pga_475_ci90_g']})")
    print(f"PSIS-LOO Delta ELPD: {p5['psis_loo_waic_comparison']['delta_elpd_loo_hier_minus_base']} +/- {p5['psis_loo_waic_comparison']['se_delta_elpd_loo']}")


if __name__ == "__main__":
    summarize_results("prod")
