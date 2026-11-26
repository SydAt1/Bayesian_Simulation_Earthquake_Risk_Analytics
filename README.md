# Bayesian Simulation for Earthquake Risk Under Uncertainty

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Reproducible research codebase and publication manuscript (**BSSA** format) investigating joint epistemic and aleatory uncertainty propagation in Probabilistic Seismic Hazard Analysis (PSHA) across the **Himalayan Arc (Nepal focus: $25.5^\circ\text{N}\text{–}31.0^\circ\text{N}$, $79.5^\circ\text{E}\text{–}89.0^\circ\text{E}$)**.

---

## Core Research Scope

1. **Epistemic Uncertainty Attribution (RQ1):** Saltelli–Jansen global Sobol variance decomposition quantifying how catalog completeness ($M_c$), Gutenberg–Richter $b$-value, zone activity rate ($\lambda$), maximum tectonic magnitude ($M_{\max}$), source-zone geometry, and Ground Motion Model (GMM) epistemic weights contribute to 475-yr and 2475-yr $\mathrm{PGA}$ and $\mathrm{Sa}(1.0\,\mathrm{s})$ variance across Kathmandu, Pokhara, Biratnagar, and Dhangadhi.
2. **Joint Bayesian Hierarchical PSHA vs. Classical Logic-Tree PSHA (RQ2):** Hierarchical PyMC partial-pooling occurrence model with $M_w$ orthogonal regression error propagation, Bayesian smooth detection $M_c(t)$, and doubly truncated Gutenberg–Richter $M_{\max}$ benchmarked against classical Cornell–McGuire fixed logic-tree PSHA via prospective CSEP tests ($2015\text{–}2025$ holdout), CRPS, and PSIS-LOO-CV.
3. **Stationary Poisson vs. Spatiotemporal Clustering & Renewal (RQ3):** Bayesian Epidemic-Type Aftershock Sequence (ETAS) and Brownian Passage Time (BPT) MHT renewal extensions evaluated on equal footing against declustered stationary Poisson hazard.

---

## Repository Layout

```text
├── configs/                # Deterministic smoke.yaml and prod.yaml pipeline configs
├── data/
│   ├── raw/                # Raw catalog fetch metadata (metadata.json); large tables rebuilt via API
│   ├── interim/            # Harmonized & declustered intermediate catalogs
│   └── processed/zones/    # Himalayan tectonic source zones (himalayan_zones.geojson)
├── docs/                   # Pre-registered HYPOTHESES.md, PRIORS.md, PHASE_GATES.md, CITATIONS_TO_VERIFY.md
├── figures/                # Vector PDF/SVG figures (priors/, diagnostics/, results/)
├── logs/                   # Structured execution and MCMC progress logs
├── notebooks/              # Reproducible exploratory analysis scripts/notebooks
├── paper/                  # BSSA LaTeX manuscript (main.tex, references.bib, tables/*.tex, metrics.tex, main.pdf)
├── src/bayesian_psha/      # Core modular Python package
├── tests/                  # Pytest unit, synthetic recovery, and equivalence verification suite
├── Snakefile               # End-to-end Snakemake workflow
├── Makefile                # Convenience Make targets
├── pyproject.toml          # Pinned package metadata & dependencies
└── CITATION.cff            # Zenodo-ready citation metadata
```

---

## Exact Reproduction From Scratch

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
pip install -e .
```

### 2. Run Unit & Synthetic Recovery Tests
```bash
pytest tests/ -v
```

### 3. Fast Smoke Verification (~1–2 min)
```bash
snakemake --cores all --config mode=smoke
```

### 4. Full Publication Rebuild (Data $\rightarrow$ MCMC $\rightarrow$ 10,000 MC Catalogs $\rightarrow$ CSEP $\rightarrow$ Figures $\rightarrow$ PDF)
```bash
snakemake --cores all
# or equivalently:
make all
```

---

## Data Availability Statement

All seismic catalog records are fetched programmatically from public, open-access seismological repositories:
- **USGS ComCat FDSN Event Web Service** (`https://earthquake.usgs.gov/fdsnws/event/1/query`)
- **ISC Bulletin / ISC-GEM Global Instrumental Earthquake Catalogue** via ISC FDSN Web Service (`https://www.isc.ac.uk/fdsnws/event/1/query`)

Exact query URLs, bounding polygons, time windows, and UTC download timestamps are recorded automatically in `data/raw/metadata.json`. Nepal Department of Mines and Geology / National Seismological Center (DMG/NSC) public availability constraints are documented transparently in `data/raw/metadata.json` and Section 3 of the manuscript.
