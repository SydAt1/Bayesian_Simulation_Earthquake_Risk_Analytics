# Pre-Registered Research Questions, Hypotheses, and Falsification Criteria

**Study Title:** *Bayesian Simulation for Earthquake Risk Under Uncertainty*  
**Study Region:** Himalayan Arc — Nepal Focus ($25.5^\circ\text{N}\text{–}31.0^\circ\text{N}$, $79.5^\circ\text{E}\text{–}89.0^\circ\text{E}$; query buffer $24.5^\circ\text{N}\text{–}32.0^\circ\text{N}$, $78.5^\circ\text{E}\text{–}90.0^\circ\text{E}$)  
**Focus Sites:** Kathmandu ($27.7172^\circ\text{N}, 85.3240^\circ\text{E}$), Pokhara ($28.2096^\circ\text{N}, 83.9856^\circ\text{E}$), Biratnagar ($26.4525^\circ\text{N}, 87.2718^\circ\text{E}$), and Dhangadhi ($28.6852^\circ\text{N}, 80.6216^\circ\text{E}$).  
**Pre-Registration Lock:** Committed in Phase 1 prior to catalog downloading, parameter inference, or hazard simulation. Any empirical refutation or null finding must be reported transparently without post-hoc modification of these criteria.

---

## Research Question 1: Epistemic Uncertainty Attribution in Seismic Hazard

> **RQ1:** *How much of the total variance in probabilistic seismic hazard—specifically 475-year and 2475-year return-period Peak Ground Acceleration ($\mathrm{PGA}$) and $1.0\,\mathrm{s}$ spectral acceleration ($\mathrm{Sa}(1.0\,\mathrm{s})$)—originates from catalog completeness ($M_c$), Gutenberg–Richter $b$-value, zone activity rate ($\lambda$), maximum magnitude ($M_{\max}$), source-zone geometry, and Ground Motion Model (GMM) epistemic choice?*

### Formal Hypothesis H1
In an active continental collision zone with heterogeneous historical-to-instrumental catalog completeness such as the Nepal Himalaya:
1. **H1a (Dominance of GMM and $M_c$–$b$ coupling):** Across the four focus sites at the 475-year return period ($\mathrm{PGA}$), Ground Motion Model epistemic selection and coupled catalog-recurrence parameters ($M_c$ and $b$-value) jointly account for more than $70\%$ of total epistemic hazard variance:
   $$S_{T,\mathrm{GMM}} + S_{T,b} + S_{T,M_c} > 0.70$$
   where $S_{T,i}$ denotes the Saltelli–Jansen total-order Sobol sensitivity index evaluated over the joint epistemic parameter space.
2. **H1b (Period and return-period scaling of $M_{\max}$):** The total-order Sobol sensitivity of maximum tectonic magnitude ($S_{T,M_{\max}}$) increases monotonically when moving from short-period, moderate-return hazard ($475\text{-yr }\mathrm{PGA}$) to long-period, rare-return hazard ($2475\text{-yr }\mathrm{Sa}(1.0\,\mathrm{s})$), reflecting strong nonlinear magnitude scaling at $T = 1.0\,\mathrm{s}$ on deep Himalayan Thrust ruptures.

### Explicit Falsification Criterion for H1
- **H1a is falsified** if $S_{T,\mathrm{GMM}} + S_{T,b} + S_{T,M_c} \le 0.70$ at $\ge 3$ of the 4 focus sites for 475-year $\mathrm{PGA}$.
- **H1b is falsified** if $S_{T,M_{\max}}(2475\text{-yr}, \mathrm{Sa}(1.0\,\mathrm{s})) \le S_{T,M_{\max}}(475\text{-yr}, \mathrm{PGA})$ at $\ge 3$ of the 4 focus sites.

---

## Research Question 2: Joint Bayesian PSHA vs. Classical Logic-Tree PSHA

> **RQ2:** *Does a fully Bayesian hierarchical model propagating magnitude conversion error, time-varying completeness, partially pooled recurrence rates, tectonic $M_{\max}$, and GMM weights jointly produce better-calibrated, higher-scoring out-of-sample forecasts than classical Cornell–McGuire PSHA with a fixed discrete logic tree?*

### Formal Hypothesis H2
When frozen strictly at 2014 ($1900\text{-}2014$, using strictly pre-2015 catalog events, completeness, zonation, and $M_{\max}$ priors prior to the 25 April 2015 $M_w\,7.8$ Gorkha earthquake sequence) and evaluated pseudo-prospectively (Savran et al., 2020) on out-of-sample seismicity ($2015\text{-}2025$, $M_w \ge 4.5$):
1. **H2a (Superior proper scoring rules):** The joint hierarchical Bayesian occurrence forecast achieves strictly positive information gain per event ($\Delta\mathrm{IG} > 0$ bits/event under the CSEP Poisson/negative-binomial joint log-likelihood) and strictly lower Continuous Ranked Probability Score ($\mathrm{CRPS}_{\mathrm{Bayes}} < \mathrm{CRPS}_{\mathrm{Classical}}$) on cell-wise event counts than both a classical 108-branch discrete logic-tree Cornell-McGuire PSHA model ($3 \times 3 \times 3$ source parameter levels $\times 4$ GMMs) and a spatially uniform Poisson null model.
2. **H2b (Superior tail calibration):** Incorporating posterior parameter correlations (specifically the posterior covariance among $\lambda_z$, $b_z$, and $M_c$) prevents the overconfident tail truncation observed in fixed-branch logic trees, passing CSEP N-test, L-test, and S-test two-sided consistency bounds ($\alpha = 0.05$) on declustered mainshock counts where point-estimate baselines under-dispersedly fail or exhibit lower tail $p$-values.

### Explicit Falsification Criterion for H2
- **H2a is falsified** if $\Delta\mathrm{IG}(\mathrm{Bayes} \text{ vs. } \mathrm{Classical}) \le 0$ OR $\mathrm{CRPS}_{\mathrm{Bayes}} \ge \mathrm{CRPS}_{\mathrm{Classical}}$ on the pseudo-prospective $2015\text{-}2025$ test catalog.
- **H2b is falsified** if the Bayesian model is rejected at $\alpha = 0.05$ on CSEP N-, L-, or S-tests on declustered mainshocks while the classical logic-tree model is not rejected.

---

## Research Question 3: Stationary Poisson vs. Spatiotemporal Clustering (ETAS / Renewal)

> **RQ3:** *How sensitive are 475-year and 2475-year ground-motion hazard estimates—and decadal seismicity forecasts—to the stationary declustered Poisson assumption versus an epidemic-type aftershock sequence (ETAS) / time-dependent renewal formulation?*

### Formal Hypothesis H3
1. **H3a (Material sensitivity at 475-year return period):** Retaining spatiotemporal clustering via a Bayesian ETAS formulation (versus declustered stationary Poisson) shifts mean 475-year $\mathrm{PGA}$ by at least $10\%$ ($|\mathrm{PGA}_{\mathrm{ETAS}} - \mathrm{PGA}_{\mathrm{Poisson}}| / \mathrm{PGA}_{\mathrm{Poisson}} \ge 0.10$) at one or more focus sites and yields substantially higher out-of-sample prospective likelihood on the full (undeclustered) $2015\text{–}2025$ catalog containing the Gorkha sequence.
2. **H3b (Diminishing relative sensitivity at 2475-year return period):** Relative divergence between declustered stationary Poisson and renewal/long-term ETAS background hazard is smaller at the 2475-year return period than at the 475-year return period because extreme ground-motion exceedances ($P = 2\%$ in $50\,\mathrm{yr}$) are dominated by upper-tail GMM aleatory variability ($\varepsilon \sigma_{\mathrm{GMM}}$) of large MHT mainshocks rather than moderate-magnitude aftershock clustering.

### Explicit Falsification Criterion for H3
- **H3a is falsified** if $|\mathrm{PGA}_{\mathrm{ETAS}} - \mathrm{PGA}_{\mathrm{Poisson}}| / \mathrm{PGA}_{\mathrm{Poisson}} < 0.10$ at **all** four focus sites for 475-year $\mathrm{PGA}$, OR if ETAS fails to outperform the stationary Poisson model in log-score on the full undeclustered $2015\text{–}2025$ test catalog.
- **H3b is falsified** if the mean relative difference across the four focus sites is strictly larger at 2475-year $\mathrm{PGA}$ than at 475-year $\mathrm{PGA}$.

---

## Summary Verification Matrix

| Hypothesis | Primary Metric(s) | Generating Module | Manuscript Target |
| :--- | :--- | :--- | :--- |
| **H1a, H1b** | Saltelli–Jansen Sobol $S_i, S_{Ti}$ at 475/2475-yr $\mathrm{PGA}$ & $\mathrm{Sa}(1.0\,\mathrm{s})$ | `src/bayesian_psha/sobol_analysis.py` | Section 5.4, Fig. 7, Table 4 |
| **H2a, H2b** | CSEP N/L/S quantile scores, $\Delta\mathrm{IG}$ (bits/event), CRPS, PSIS-LOO | `src/bayesian_psha/validation.py` | Section 5.5, Fig. 8, Table 5 |
| **H3a, H3b** | Relative shift $\Delta\mathrm{PGA}_{475}, \Delta\mathrm{PGA}_{2475}$; full-catalog log-score | `src/bayesian_psha/etas.py`, `simulation.py` | Section 5.3, Fig. 6, Table 3 |
