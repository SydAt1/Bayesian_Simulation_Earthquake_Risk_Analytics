"""Phase 6 end-to-end tests: figures, programmatic LaTeX tables/macros, DOI audit, and PDF build."""

from __future__ import annotations

import json

from bayesian_psha.audit_numbers import audit_manuscript
from bayesian_psha.config import PROJECT_ROOT


def test_phase6_outputs_and_traceability():
    metrics_tex = PROJECT_ROOT / "paper" / "metrics.tex"
    main_tex = PROJECT_ROOT / "paper" / "main.tex"
    main_pdf = PROJECT_ROOT / "paper" / "main.pdf"
    results_json = PROJECT_ROOT / "results" / "prod" / "results.json"
    citations_md = PROJECT_ROOT / "docs" / "CITATIONS_TO_VERIFY.md"

    assert results_json.exists() and results_json.stat().st_size > 5_000
    assert metrics_tex.exists() and metrics_tex.stat().st_size > 400
    assert "\\newcommand{\\KtmPGAFourSevenFive}" in metrics_tex.read_text(encoding="utf-8")

    for tname in [
        "table1_mc_zones.tex",
        "table_freeze_protocol.tex",
        "table2_site_hazard.tex",
        "table3_sobol_indices.tex",
        "table4_csep_loo_validation.tex",
        "table5_ablations_sensitivity.tex",
    ]:
        tp = PROJECT_ROOT / "paper" / "tables" / tname
        assert tp.exists() and tp.stat().st_size > 300

    for idx in range(1, 9):
        matches = list((PROJECT_ROOT / "figures" / "results").glob(f"fig{idx}_*.pdf"))
        assert len(matches) == 1 and matches[0].stat().st_size > 2000

    assert citations_md.exists() and citations_md.stat().st_size > 300
    assert main_pdf.exists() and main_pdf.stat().st_size > 50_000

    # Phase 0 strict consistency & zero-hardcoded-number invariants
    res = json.loads(results_json.read_text(encoding="utf-8"))
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        t2_pga = res["phase4"]["focus_sites_hazard"][sname]["pga_475_mean_curve_g"]
        t2_w90 = round(
            res["phase4"]["focus_sites_hazard"][sname]["pga_475_ci90_g"][1]
            - res["phase4"]["focus_sites_hazard"][sname]["pga_475_ci90_g"][0],
            4,
        )
        t5_nom = res["phase5"]["uncertainty_ablations"][sname]["Nominal_Joint_Bayesian"]
        assert abs(t2_pga - t5_nom["pga475_mean_curve_g"]) < 1e-9
        assert abs(t2_w90 - t5_nom["pga475_ci90_width_g"]) < 1e-9

    audit_rep = audit_manuscript(
        results_json,
        main_tex,
        metrics_tex,
        PROJECT_ROOT / "paper" / "tables",
        strict_no_hardcoded_results=True,
    )
    assert len(audit_rep["unmatched_macros"]) == 0
    assert len(audit_rep["unmatched_table_numbers"]) == 0
    assert audit_rep["n_literal_numbers_in_main_tex"] == 0
    assert len(audit_rep["em_dash_lines_in_main_tex"]) == 0
    assert len(audit_rep["unprefixed_prospective_lines"]) == 0
    assert res["phase2"]["frozen_2014"]["mc_comparison_gk"][-1]["end_year"] == 2014
