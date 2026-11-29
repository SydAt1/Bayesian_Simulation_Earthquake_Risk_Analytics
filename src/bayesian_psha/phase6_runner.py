"""Phase 6 Orchestrator: Unified results.json, Figures, Tables/Macros, DOI Audit, and PDF Compilation."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

from bayesian_psha.figures_tables import (
    generate_all_publication_figures,
    generate_latex_tables_and_macros,
)
from bayesian_psha.results_bundle import build_unified_results_json
from bayesian_psha.verify_citations import verify_bibtex_dois


def compile_manuscript_pdf(root: Path, logger: Any) -> dict[str, Any]:
    """Compile paper/main.tex -> paper/main.pdf via Tectonic or latexmk/pdflatex."""
    paper_dir = root / "paper"
    main_tex = paper_dir / "main.tex"
    out_pdf = paper_dir / "main.pdf"

    tectonic_venv = root / ".venv" / "Scripts" / "tectonic.exe"
    tectonic_sys = shutil.which("tectonic")
    latexmk_sys = shutil.which("latexmk")
    pdflatex_sys = shutil.which("pdflatex")

    if tectonic_venv.exists():
        cmd = [str(tectonic_venv), "-X", "compile", str(main_tex)]
        compiler = "tectonic (.venv)"
    elif tectonic_sys:
        cmd = [tectonic_sys, "-X", "compile", str(main_tex)]
        compiler = "tectonic (system)"
    elif latexmk_sys:
        cmd = [latexmk_sys, "-pdf", "-interaction=nonstopmode", "main.tex"]
        compiler = "latexmk"
    elif pdflatex_sys:
        cmd = [pdflatex_sys, "-interaction=nonstopmode", "main.tex"]
        compiler = "pdflatex"
    else:
        raise RuntimeError("No LaTeX compiler (tectonic/latexmk/pdflatex) found!")

    logger.info("Compiling %s using %s...", main_tex, compiler)
    proc = subprocess.run(
        cmd,
        cwd=str(paper_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not out_pdf.exists():
        logger.error("LaTeX compilation failed:\nSTDOUT:\n%s\nSTDERR:\n%s", proc.stdout[-2500:], proc.stderr[-2500:])
        raise RuntimeError(f"LaTeX compilation failed with return code {proc.returncode}")

    pdf_bytes = out_pdf.stat().st_size
    logger.info("Compiled paper/main.pdf cleanly (%d bytes)", pdf_bytes)
    return {
        "compiler": compiler,
        "return_code": int(proc.returncode),
        "pdf_path": str(out_pdf),
        "pdf_size_bytes": int(pdf_bytes),
    }


def run_phase6(cfg: dict[str, Any], logger: Any) -> dict[str, Any]:
    """Execute Phase 6 end-to-end."""
    root = Path(cfg["_project_root"])
    mode = cfg["mode"]

    target_mode = "prod" if (root / "results" / "prod" / "phase5_summary.json").exists() else mode
    res_dir = root / "results" / target_mode

    # 1. Build unified canonical results.json before rendering figures/tables/macros
    logger.info("Assembling unified results/%s/results.json...", target_mode)
    results_json_path = build_unified_results_json(root, cfg, mode=target_mode)
    res_all = json.loads(results_json_path.read_text(encoding="utf-8"))
    p2, p3, p4, p5 = res_all["phase2"], res_all["phase3"], res_all["phase4"], res_all["phase5"]

    # 2. Verify BibTeX citations & DOIs against live doi.org Handle API
    bib_path = root / "paper" / "references.bib"
    audit_md = root / "docs" / "CITATIONS_TO_VERIFY.md"
    if mode == "prod" or not audit_md.exists() or audit_md.stat().st_size < 500:
        logger.info("Auditing BibTeX DOIs via live doi.org Handle API...")
        doi_audit = verify_bibtex_dois(bib_path, audit_md)
    else:
        doi_audit = {"note": "Using cached citation verification in smoke mode"}

    # 3. Generate all 8 vector publication figures (PDF + SVG) from results.json
    logger.info("Generating 8 publication vector figures (PDF + SVG)...")
    figs = generate_all_publication_figures(root, cfg, p2, p3, p4, p5, mode=target_mode)

    # 4. Generate programmatic LaTeX tables & metrics.tex macros strictly from results.json
    logger.info("Generating paper/metrics.tex and paper/tables/*.tex from %s...", results_json_path)
    generate_latex_tables_and_macros(root, results_path=results_json_path)

    # 5. Compile paper/main.tex -> paper/main.pdf
    pdf_info = compile_manuscript_pdf(root, logger)

    summary = {
        "mode": mode,
        "metrics_source_mode": target_mode,
        "results_json": str(results_json_path),
        "doi_verification": doi_audit,
        "figures_generated": figs,
        "pdf_compilation": pdf_info,
    }
    (root / "results" / mode / "phase6_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    # Refresh results.json so phase6 compilation metadata is also embedded
    build_unified_results_json(root, cfg, mode=target_mode)
    return summary
