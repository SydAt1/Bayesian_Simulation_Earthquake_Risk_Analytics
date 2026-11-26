"""Phase 6 end-to-end tests: figures, programmatic LaTeX tables/macros, DOI audit, and PDF build."""

from __future__ import annotations

from bayesian_psha.config import PROJECT_ROOT


def test_phase6_outputs_and_traceability():
    metrics_tex = PROJECT_ROOT / "paper" / "metrics.tex"
    main_pdf = PROJECT_ROOT / "paper" / "main.pdf"
    citations_md = PROJECT_ROOT / "docs" / "CITATIONS_TO_VERIFY.md"

    assert metrics_tex.exists() and metrics_tex.stat().st_size > 400
    assert "\\newcommand{\\KtmPGAFourSevenFive}" in metrics_tex.read_text(encoding="utf-8")

    for tname in [
        "table1_mc_zones.tex",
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
