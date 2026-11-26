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

---

## Phase 3: Bayesian Hierarchical & ETAS Models, Classical Baseline, Equivalence & SBC
- **Status:** PASSED (Gate Verified)
- **Prior Predictive Checks (`figures/priors/prior_predictive_checks.pdf`):**
  - Passed all 4 quantitative bounds (`docs/PRIORS.md` Section 7): 95% prior regional rate $[1.33, 192.65]\,\mathrm{yr}^{-1}$ (median $13.88\,\mathrm{yr}^{-1}$), 98% 100-yr $\max(M_w) \in [6.06, 8.66]$, $100\%$ subcritical ETAS realizations ($\eta < 1$), Kathmandu 475-yr prior median $\mathrm{PGA} = 0.667g$.
- **Classical vs. Stochastic Monte Carlo Equivalence (`verify_bayesian_classical_equivalence`):**
  - Analytical Cornell–McGuire 475-yr $\mathrm{PGA}$ ($0.7484g$) vs. 35,000-catalog stochastic Monte Carlo simulation ($0.7514g$) agreed within **$0.405\%$** relative difference (max 50-yr exceedance probability discrepancy $0.0046$).
- **MCMC Convergence Diagnostics (`figures/diagnostics/mcmc_traces_ranks.pdf`, `etas_traces_ranks.pdf`):**
  - **Gamma–Poisson Baseline:** $\max \hat{R} = 1.0015$, $\min\mathrm{ESS}_{\mathrm{bulk}} = 6,238$, $\min\mathrm{ESS}_{\mathrm{tail}} = 3,704$, **0 divergences**.
  - **Hierarchical Truncated GR (Full 1900–2025):** $\max \hat{R} = 1.0029$, $\min\mathrm{ESS}_{\mathrm{bulk}} = 940$, $\min\mathrm{ESS}_{\mathrm{tail}} = 1,393$, **0 divergences** ($\mu_b = 1.17 \pm 0.07$, $\tau_b = 0.10 \pm 0.08$, $\sigma_c = 0.165 \pm 0.028$).
  - **Hierarchical Truncated GR (Pre-2015 Train):** $\max \hat{R} = 1.0050$, $\min\mathrm{ESS}_{\mathrm{bulk}} = 798$, $\min\mathrm{ESS}_{\mathrm{tail}} = 1,130$, **0 divergences**.
  - **Hierarchical Reasenberg Sensitivity:** Upgraded from 750 to 1,500 draws/chain so $\min\mathrm{ESS}_{\mathrm{bulk}} > 700 > 400$ with **0 divergences**.
  - **Spatiotemporal Bayesian ETAS (`1994–2025`, $M_w \ge 4.6$, $N = 801$):** $\mu = 9.09 \pm 0.59\,\mathrm{yr}^{-1}$, branching ratio $\eta = 0.678 \pm 0.046$, Omori $p = 1.136$, $\alpha = 1.50$, **0 divergences**.
- **Simulation-Based Calibration (`100` synthetic catalogs, `figures/diagnostics/sbc_rank_ecdf.pdf`):**
  - Kolmogorov–Smirnov rank uniformity $p$-values: $\mu_b$ ($p = 0.441$), $\mu_{\log r}$ ($p = 0.308$), $b_{z,1}$ ($p = 0.906$), $\lambda_{z,1}$ ($p = 0.982$) — zero calibration bias detected.
- **Root-Cause Fixes Logged During Phase 3:**
  1. *Numba scalar `np.clip` typing error:* Replaced scalar `np.clip` in `gmm.py` `@njit` kernel with scalar `min(max(...))`.
  2. *Dense $O(N^2)$ ETAS autodiff bottleneck & uniform-area branching bias:* Refactored `etas_renewal.py` to precompute sparse 1D causal neighbor pairs ($d_{ij} \le 160\,\mathrm{km}, \Delta t_{ij} \le 5\,\mathrm{yr}$) and Zhuang et al. (2002) $35\,\mathrm{km}$ Gaussian KDE background spatial density $\hat{u}(\mathbf{x}_i)$, cutting HMC runtime $>10\times$ and yielding physically consistent $\eta = 0.678$.
  3. *SBC compilation overhead:* Leveraged `pm.Data` + `nutpie` `.with_data()` model reuse so 100 SBC replications executed in $68\,\mathrm{s}$.
- **Open Risks Entering Phase 4:**
  - Ensure 10,000-catalog posterior simulation propagates both epistemic posterior draws (producing 50%, 90%, and 95% credible intervals on hazard curves and UHS) and full aleatory ground-motion variability ($\sigma_{\mathrm{GMM}}$), and handle spatial map grid ($0.25^\circ$, ~925 nodes) efficiently via parallel Numba `prange`.

---

## Phase 4: 10,000-Catalog Joint Posterior Simulation, Curves, UHS, Maps & Sobol Attribution
- **Status:** PASSED (Gate Verified)
- **Monte Carlo Simulation & Site Hazard Summary (`results/prod/phase4_summary.json`):**
  - Executed $10,000$ synthetic 50-year catalogs each for Stationary Declustered Poisson, Spatiotemporal ETAS, and MHT BPT Renewal across Kathmandu, Pokhara, Biratnagar, and Dhangadhi, plus $1,500$-draw analytical epistemic curve ensembles (50%, 90%, and 95% CIs) and 12-period UHS (475-yr & 2475-yr).
  - **475-yr Mean Hazard Curve PGA (90% Epistemic CI):** Kathmandu $0.632g$ ($[0.464, 0.859]g$), Pokhara $0.450g$ ($[0.374, 0.535]g$), Biratnagar $0.273g$ ($[0.219, 0.343]g$), Dhangadhi $0.680g$ ($[0.562, 0.816]g$).
  - **Spatial Maps (`897` nodes at $0.25^\circ$):** Mean 475-yr $\mathrm{PGA}$ spans $0.100g\text{–}0.632g$ with epistemic $\mathrm{CoV} \in [0.061, 0.117]$ peaking along MHT locking-line transitions and deep Terai basin margins.
- **Hypothesis Evaluation (Logged Transparently):**
  - **H1a REFUTED at short-period PGA, regime-transition discovered at $T = 1.0\,\mathrm{s}$:** At 475-yr $\mathrm{PGA}$, MHT source-zone boundary / locking-line geometry (`zone_geom`, $\pm 0.30^\circ$) dominates total variance ($S_T = 0.629\text{–}0.927$), ahead of `GMM_choice` ($S_T = 0.057\text{–}0.297$), yielding $S_{T,\mathrm{GMM}} + S_{T,b} + S_{T,M_c} \in [0.080, 0.407] \le 0.70$. Conversely, at $T = 1.0\,\mathrm{s}$ ($\mathrm{Sa}(1.0\,\mathrm{s})$), distance attenuation weakens and $b$-value becomes the dominant uncertainty driver ($S_{T,b} = 0.523$ at Kathmandu, $0.792$ at Pokhara, $0.860$ at Dhangadhi at 2475-yr). Manuscript framing will highlight this spectral period regime flip explicitly.
  - **H1b SUPPORTED:** $S_{T,M_{\max}}$ increases from 475-yr $\mathrm{PGA}$ to 2475-yr $\mathrm{Sa}(1.0\,\mathrm{s})$ at all 4 focus sites (peaking at $S_{T,M_{\max}} = 0.061$ at Dhangadhi).
  - **H3a & H3b SUPPORTED:** Retaining undeclustered ETAS sequences increases 50-yr catalog event counts from $572$ to $1,683$ and raises 475-yr $\mathrm{PGA}$ by $+61.9\%\text{–}70.9\%$ (mean $66.2\% \ge 10\%$), while mean relative shift declines from $66.2\%$ (475-yr) to $61.6\%$ (2475-yr). MHT BPT renewal increases 475-yr $\mathrm{PGA}$ by $+17.7\%$ at Dhangadhi (520-yr Western Nepal seismic gap) while reducing it by $-16.9\%$ at Kathmandu.
- **Root-Cause Fixes Logged During Phase 4:**
  - *`SALib 1.6` submodule import:* Fixed `from SALib.sample.sobol import sample` / `from SALib.analyze.sobol import analyze` in `sobol_analysis.py`; `pytest` passed (`13/13`).
- **Open Risks Entering Phase 5:**
  - Prospective CSEP testing (`2015–2025`, containing the 2015 $M_w\,7.8$ Gorkha sequence and 2025 $M_w\,7.1$ Dingri sequence) must evaluate BOTH declustered mainshocks (fair test for stationary Poisson models) AND full undeclustered seismicity (testing Poisson vs. ETAS under severe clustering shock), reporting any CSEP N-test failures honestly!
