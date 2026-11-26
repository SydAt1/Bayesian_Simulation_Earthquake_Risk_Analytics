# Phase Execution Gates, Decisions, Diagnostics, and Risk Register

This living engineering and scientific audit log records the gate verification status, architectural decisions, MCMC/numerical diagnostics, root-cause fixes, and open risks at the completion of each autonomous phase.

---

## Phase 1: Repository Scaffolding, Environment, Pre-Registration & Priors
- **Status:** PASSED (Gate Verified)
- **Target Repository:** `https://github.com/SydAt1/Bayesian_Simulation_Earthquake_Risk_Analytics` (`main` branch)
- **Diagnostics & Gate Checks:**
  - Dedicated `.venv` (Python 3.13) + standalone `Tectonic 0.17.0` LaTeX engine provisioned cleanly.
  - All 5 Himalayan tectonic source polygons (`MHT_W`, `MHT_C`, `MHT_E`, `THS_CRUST`, `FORELAND_DEEP`) validated (`shapely` topological validity + full coverage of Kathmandu, Pokhara, Biratnagar, Dhangadhi).
  - Pre-registered hypotheses (`docs/HYPOTHESES.md`) with explicit falsification thresholds and prior justifications + PPC bounds (`docs/PRIORS.md`) locked prior to catalog download.
  - `pytest tests/test_phase1_scaffold.py` passed (`3/3`).
- **Key Decisions:**
  1. **Dual Reproducibility Orchestration:** Configured both `Snakefile` (`snakemake --cores all`) and `Makefile` / `scripts/run_pipeline.py` with explicit `configs/smoke.yaml` and `configs/prod.yaml` profiles and deterministic global seed `20261126`.
  2. **Tectonic Source Zonation (`data/processed/zones/himalayan_zones.geojson`):** Defined 5 geologically grounded zones spanning the Nepal Himalayan arc ($25.5^\circ\text{N}\text{–}31.0^\circ\text{N}, 79.5^\circ\text{E}\text{–}89.0^\circ\text{E}$): `MHT_W` (Western MHT seismic gap), `MHT_C` (Central MHT / Gorkha–Kathmandu segment), `MHT_E` (Eastern MHT / 1934 Bihar–Nepal segment), `THS_CRUST` (Tibetan–Tethyan shallow crustal extensional grabens), and `FORELAND_DEEP` (Indo-Gangetic foreland & deep $>35\,\mathrm{km}$ Indian plate intraslab seismicity).
  3. **Pre-Registration Lock:** Formalized RQ1–RQ3 into testable hypotheses H1a/b, H2a/b, and H3a/b with quantitative falsification criteria in `docs/HYPOTHESES.md`, and specified all model priors + Prior Predictive Check bounds in `docs/PRIORS.md`.
  4. **Headless LaTeX Compilation:** Provisioned standalone `tectonic` compiler inside `.venv/Scripts/tectonic.exe` so `paper/main.tex` + `paper/references.bib` compiles cleanly to `paper/main.pdf` on Windows without external MiKTeX/TeXLive dependencies.
- **Open Risks Entering Phase 2:**
  - Nepal National Seismological Center (DMG/NSC) raw waveform/bulletin portal often lacks an unauthenticated bulk REST API; Phase 2 data acquisition script will probe public DMG/NSC endpoints, document exact availability in `data/raw/metadata.json`, and harmonize USGS ComCat + ISC-GEM extended authoritative records without silent fallbacks.
