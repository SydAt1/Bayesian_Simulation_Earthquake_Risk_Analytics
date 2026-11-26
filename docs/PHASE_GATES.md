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

---

## Phase 2: Catalog Acquisition, $M_w$ Harmonization, $M_c(t)$ Estimation & Declustering
- **Status:** PASSED (Gate Verified)
- **Catalog Provenance (`data/raw/metadata.json`):**
  - **USGS ComCat FDSN (`1900–2025`, $M \ge 3.8$):** $2,016$ earthquakes ($99$ tagged ISC-GEM historical backbone).
  - **ISC Bulletin / ISC-GEM FDSN (`1900–2025`, $M \ge 4.0$):** $2,152$ earthquakes fetched across 6 multi-year windows.
  - **Nepal DMG/NSC Audit:** `https://seismonepal.gov.np` returned HTTP `406 Not Acceptable` (no unauthenticated bulk FDSN/REST API); gap documented transparently in `data/raw/metadata.json`.
  - **Deduplicated Unified Catalog:** $2,547$ regional events ($1,942 \rightarrow 1,621$ cross-feed duplicates resolved by magnitude authority `ISC-GEM > GCMT/Mww > Mw > Ms > mb > ML`), with $2,104$ events inside the strict Nepal study box ($25.5^\circ\text{N}\text{–}31.0^\circ\text{N}, 79.5^\circ\text{E}\text{–}89.0^\circ\text{E}$): $1,121$ pre-2015 training events and $983$ prospective $2015\text{–}2025$ test events.
  - **Declustering Comparison:** Gardner–Knopoff (1974) retained $887$ mainshocks ($57.8\%$ dependent events removed); Reasenberg (1985) retained $1,427$ mainshocks ($32.2\%$ removed).
  - **Time-Varying $M_c(t)$ Evolution (GK Mainshocks):** Bayesian smooth completeness $\mu_c$ improved from $5.89$ ($M_{c,90} = 6.38 \pm 0.23$) in `1900–1963`, to $4.89$ ($M_{c,90} = 5.16 \pm 0.07$) in `1964–1993`, $4.48$ ($M_{c,90} = 4.74 \pm 0.05$) in `1994–2009`, and $4.37$ ($M_{c,90} = 4.69 \pm 0.07$) in `2010–2025`, closely bracketed by MAXC+0.2, MBS, and Stepp (1972).
- **Root-Cause Fixes Logged During Phase 2:**
  1. *Pandas 3.x `datetime64[us]` scaling bug:* Initial `.astype("int64") / 1e9` assumed nanosecond timestamps (`datetime64[ns]`), compressing multi-decade time intervals by $10^3\times$ under `pandas 3.1.1` (`datetime64[us]`) and causing GK declustering to over-remove $95\%$ of events. Fixed across `magnitudes.py`, `declustering.py`, and `data_fetch.py` using explicit `pd.Timedelta(seconds=1)` division; added regression test in `tests/test_phase2_catalog.py`.
  2. *Cross-feed historical 1934 deduplication:* Separated API `_feed_code` from `source_catalog` label and widened pre-1964 teleseismic spatial matching tolerance to $100\,\mathrm{km}$ / $45\,\mathrm{s}$, cleanly resolving the $55.6\,\mathrm{km}$ offset between ISC-GEM relocated and legacy ISS/ISC epicenters for the 15 Jan 1934 $M_w\,8.0$ Bihar–Nepal earthquake.
- **Diagnostics & Gate Checks:** `pytest tests/ -v` passed (`8/8`).
- **Open Risks Entering Phase 3:**
  - Time-varying completeness across 4 epochs must be accounted for via Weichert (1980) / uneven-exposure Poisson-GR likelihood so pre-1964 incompleteness at $M_w < 6.0$ does not bias $\lambda_z$ or $b_z$ downward.
