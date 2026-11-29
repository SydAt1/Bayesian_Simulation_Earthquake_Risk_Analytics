# Prior Specification, Physical Justification, and Predictive Checks

Every prior distribution in the Bayesian Himalayan PSHA pipeline is documented below with its exact parameterization, domain constraints, seismotectonic or statistical rationale, literature grounding, and quantitative Prior Predictive Check (PPC) acceptance bounds. Priors are verified programmatically via `src/bayesian_psha/priors_check.py`, saving diagnostic figures to `figures/priors/`.

---

## 1. Magnitude Harmonization Error Model ($M_w$ Uncertainty)

Observed magnitudes $M_{\mathrm{obs},i}$ reported in non-$M_w$ scales ($m_b, M_s, M_L, M_d$) are mapped to latent true moment magnitude $M_{w,i}$ via empirical orthogonal regression relations:

$$M_{w,i} \sim \mathcal{N}\!\left(\mu_{\mathrm{conv}}(M_{\mathrm{obs},i}, \mathrm{scale}_i),\, \sigma_{\mathrm{conv}}^2(\mathrm{scale}_i)\right)$$

| Scale | Conversion Relation | $\sigma_{\mathrm{conv}}$ Prior / Fixed Std | Tectonic & Statistical Justification |
| :--- | :--- | :--- | :--- |
|Authoritative $M_w$ (ISC-GEM / GCMT / USGS $M_{ww}$) | $\mu = M_{\mathrm{obs}}$ | $\sigma_{M_w} = 0.08$ (instrumental $\ge 1976$), $0.18$ (pre-1976 historical) | Reflects seismic moment tensor inversion uncertainty in global/regional catalogs (Scordilis, 2006; Di Giacomo et al., 2018). |
| Body-wave $m_b$ | $\mu = 0.85\,m_b + 1.03$ ($3.5 \le m_b \le 6.2$) | $\sigma_{\mathrm{conv}} = 0.29$ | Scordilis (2006) global orthogonal regression verified on Himalayan thrust events (Das et al., 2011; Stevens et al., 2018). |
| Surface-wave $M_s$ | $\mu = 0.67\,M_s + 2.07$ ($M_s \le 6.1$); $\mu = 0.99\,M_s + 0.08$ ($M_s > 6.1$) | $\sigma_{\mathrm{conv}} = 0.20$ ($M_s \le 6.1$), $0.17$ ($M_s > 6.1$) | Scordilis (2006) bilinear relation preventing saturation bias at $M_s > 6.1$. |
| Local / Duration $M_L, M_d$ | $\mu = 0.96\,M_L + 0.18$ | $\sigma_{\mathrm{conv}} = 0.32$ | Regional Himalayan local-to-moment scaling accounting for attenuation in Lesser/Higher Himalaya (Adhikari et al., 2015). |

---

## 2. Bayesian Time-Varying Completeness Model ($M_c(t)$)

Instrumental network density across Nepal and northern India improved across four distinct observational epochs:
- **Epoch E1 ($1900\text{–}1963$):** Pre-WWSSN teleseismic historical era.
- **Epoch E2 ($1964\text{–}1993$):** WWSSN global analog/early digital teleseismic era.
- **Epoch E3 ($1994\text{–}2009$):** Deployment of Nepal DMG/NSC—DASE national telemetered network (1994) and regional broadband stations.
- **Epoch E4 ($2010\text{–}2025$):** Modern dense regional broadband + global ComCat monitoring.

Following Ogata & Katsura (1993) and Mignan (2012), the detection probability of an event of magnitude $m$ in epoch $e$ is modeled via a smooth cumulative normal detection function $\Phi\!\left(\frac{m - \mu_{c,e}}{\sigma_{c,e}}\right)$ coupled to an exponential Gutenberg–Richter density $\beta \exp(-\beta m)$:

| Parameter | Prior Distribution | Support | Seismological Justification |
| :--- | :--- | :--- | :--- |
| $\mu_{c,\mathrm{E1}}$ ($1900\text{–}1963$) | $\mathcal{N}(5.70,\, 0.35^2)$ | $[4.5, 7.0]$ | Pre-WWSSN completeness across Tibet/Nepal estimated at $M_w \approx 5.5\text{–}6.0$ (Bilham et al., 2001; Stevens & Avouac, 2016). |
| $\mu_{c,\mathrm{E2}}$ ($1964\text{–}1993$) | $\mathcal{N}(4.85,\, 0.25^2)$ | $[4.0, 6.0]$ | WWSSN installation in 1964 lowered teleseismic detection across the Himalaya to $m_b \approx 4.7\text{–}5.0$. |
| $\mu_{c,\mathrm{E3}}$ ($1994\text{–}2009$) | $\mathcal{N}(4.45,\, 0.20^2)$ | $[3.8, 5.5]$ | Establishment of NSC/DMG seismic network and ISC digital reporting. |
| $\mu_{c,\mathrm{E4}}$ ($2010\text{–}2025$) | $\mathcal{N}(4.25,\, 0.20^2)$ | $[3.6, 5.2]$ | Modern ComCat global completeness threshold outside local unshared microseismic bulletins. |
| $\sigma_{c,e}$ (roll-off width) | $\mathrm{HalfNormal}(0.25)$ | $(0.05, 1.0]$ | Captures spatial heterogeneity of station coverage across western vs. eastern Nepal (Ogata & Katsura, 1993). |

---

## 3. Occurrence Model 1: Gamma–Poisson Conjugate Baseline

For each tectonic zone $z \in \{1,\dots,Z\}$ above reference threshold $M_0 = 4.5$:

| Parameter | Prior Distribution | Support | Justification |
| :--- | :--- | :--- | :--- |
| $\lambda_z$ (annual rate, $M_w \ge M_0$) | $\mathrm{Gamma}(\alpha_0 = 1.5,\, \beta_0 = 0.5\,\mathrm{yr})$ | $(0, \infty)$ | Weakly informative prior with prior mean $3.0\,\mathrm{yr}^{-1}$ and $95\%$ interval $[0.19, 8.7]\,\mathrm{yr}^{-1}$ per zone, spanning plausible Himalayan zone rates without dominating data ($T_{\mathrm{eff}} = 0.5\,\mathrm{yr}$ pseudo-exposure). |
| $b_z$ (zone $b$-value, independent) | $\mathrm{TruncatedNormal}(1.00,\, 0.20^2,\, 0.50,\, 1.80)$ | $[0.50, 1.80]$ | Centered on universal tectonic average $b = 1.0$ (Schorlemmer et al., 2005) with broad dispersion allowing thrust ($b \approx 0.85$) and extensional ($b \approx 1.15$) regimes. |

---

## 4. Occurrence Model 2: Hierarchical Partial-Pooling Truncated GR + Tectonic $M_{\max}$

Across $Z = 5$ Himalayan tectonic zones (`MHT_W`, `MHT_C`, `MHT_E`, `THS_CRUST`, `FORELAND_DEEP`), zone-level Gutenberg–Richter parameters and zone rates per unit area are partially pooled:

$$\mu_b \sim \mathcal{N}(1.00,\, 0.12^2), \qquad \tau_b \sim \mathrm{HalfNormal}(0.15)$$
$$b_z = \mathrm{clip}(\mu_b + \tau_b \eta_{b,z},\, 0.55,\, 1.70), \qquad \eta_{b,z} \sim \mathcal{N}(0, 1)$$

$$\mu_{\log r} \sim \mathcal{N}(-10.5,\, 1.2^2), \qquad \tau_{\log r} \sim \mathrm{HalfNormal}(0.80)$$
$$\log r_z = \mu_{\log r} + \tau_{\log r} \eta_{r,z}, \qquad \lambda_z = A_z \exp(\log r_z), \qquad \eta_{r,z} \sim \mathcal{N}(0, 1)$$

where $A_z$ is the geodesic area ($\mathrm{km}^2$) of zone $z$, so $r_z = \lambda_z / A_z$ represents the normalized annual seismicity density ($\mathrm{events}\cdot\mathrm{yr}^{-1}\cdot\mathrm{km}^{-2}$ for $M_w \ge M_0$), ensuring area-invariant pooling across zones of differing area.

### Tectonic $M_{\max,z}$ Priors
Magnitude distribution follows the doubly truncated Gutenberg–Richter density on $[M_0, M_{\max,z}]$ (Page, 1968; Weichert, 1980):
$$f(m \mid b_z, M_0, M_{\max,z}) = \frac{\beta_z \exp\!\left(-\beta_z (m - M_0)\right)}{1 - \exp\!\left(-\beta_z (M_{\max,z} - M_0)\right)}, \qquad \beta_z = b_z \ln 10.$$

Because instrumental catalogs poorly constrain the upper truncation point $M_{\max,z}$ from below alone (Holschneider et al., 2011; Zöller et al., 2013), $M_{\max,z}$ requires an informed geodetic/paleoseismic tectonic prior:

| Tectonic Zone(s) | Variant | Prior on $M_{\max,z}$ | Bounds $[M_{\min,\mathrm{prior}}, M_{\max,\mathrm{prior}}]$ | Geodetic & Paleoseismic Justification |
| :--- | :--- | :--- | :--- | :--- |
| **MHT Interface** (`MHT_W`, `MHT_C`, `MHT_E`) | **Frozen-2014** ($\le 2014$) | $\mathrm{TruncatedNormal}(8.45,\, 0.22^2)$ | $[8.00,\, 8.85]$ | Strictly pre-2015 GPS coupling ($17\text{-}21\,\mathrm{mm/yr}$, Ader et al., 2012) and historical/paleoseismic constraints on 1505, 1934, and medieval ruptures (Bilham et al., 2001; Ambraseys & Douglas, 2004; Lavé et al., 2005; Sapkota et al., 2013; Bollinger et al., 2014), excluding post-2015 supercycle studies. |
| **MHT Interface** (`MHT_W`, `MHT_C`, `MHT_E`) | **Non-Frozen Full** (`1900-2025`) | $\mathrm{TruncatedNormal}(8.60\text{-}8.65,\, 0.25^2)$ | $[8.10,\, 9.10]$ | Incorporates post-2015 geodetic moment-budget supercycle models requiring millenary $M_w \ge 9.0$ ruptures (Stevens & Avouac, 2015, 2016; Bilham, 2019). |
| **Tibetan Shallow Crustal** (`THS_CRUST`) | Both (`Frozen-2014` & `Full`) | $\mathrm{TruncatedNormal}(7.30,\, 0.25^2)$ | $[6.80,\, 7.90]$ | N-S trending South Tibetan rifts (Thakkhola, Pumqu-Xainza) host normal-faulting events up to $M_w\,7.1\text{-}7.5$ limited by $\sim 15\text{-}18\,\mathrm{km}$ seismogenic crust (Elliott et al., 2010; Wells & Coppersmith, 1994). |
| **Foreland & Deep Intraslab** (`FORELAND_DEEP`) | Both (`Frozen-2014` & `Full`) | $\mathrm{TruncatedNormal}(7.20,\, 0.25^2)$ | $[6.90,\, 7.80]$ | Constrained by deep Indian lower-crust/Moho events such as 1988 Udayapur ($M_w\,6.84$, $58.1\,\mathrm{km}$) and 2011 Sikkim ($M_w\,6.9$) without megathrust rupture area (Monsalve et al., 2006). |

---

## 5. Spatiotemporal Clustering Extension: Bayesian ETAS & Renewal Models

For the temporal/spatiotemporal ETAS conditional intensity above threshold $M_0$:
$$\lambda_{\mathrm{ETAS}}(t, \mathbf{x} \mid \mathcal{H}_t) = \mu u(\mathbf{x}) + \sum_{t_i < t} K_0 e^{\alpha(M_i - M_0)} \frac{(p - 1) c^{p - 1}}{(t - t_i + c)^p} g(\|\mathbf{x} - \mathbf{x}_i\| \mid M_i)$$

| Parameter | Prior Distribution | Support | Seismological Justification |
| :--- | :--- | :--- | :--- |
| $\mu$ (background rate, $M_w \ge M_0$) | $\mathrm{LogNormal}(\ln 4.0,\, 0.6^2)$ | $(0, \infty)$ | Himalayan regional independent background rate $\sim 2\text{–}8\,\mathrm{yr}^{-1}$ for $M_w \ge 4.5$. |
| $\eta = \text{branching ratio}$ | $\mathrm{Beta}(3.0,\, 2.0)$ | $(0, 0.99)$ | Constrains subcriticality ($\eta < 1$) to guarantee stationary long-term existence (Helmstetter & Sornette, 2002); $K_0$ derived deterministically from $(\eta, \alpha, \beta)$. |
| $\alpha$ (productivity exponent, $\ln$-scale) | $\mathcal{N}(1.60,\, 0.35^2)$ truncated $[0.5, 2.8]$ | $[0.5, 2.8]$ | Corresponds to $\alpha_{10} \approx 0.70\text{–}1.0\,\mathrm{mag}^{-1}$ observed in global thrust sequences including 2015 Gorkha (Ogata, 1998; Adhikari et al., 2015; Bai et al., 2017). |
| $c$ (Omori time offset, days) | $\mathrm{LogNormal}(\ln 0.05,\, 0.7^2)$ | $[0.002, 1.0]$ | Captures early post-mainshock incompleteness scale of minutes-to-hours ($\sim 0.02\text{–}0.15\,\mathrm{d}$). |
| $p$ (Omori decay exponent) | $\mathrm{TruncatedNormal}(1.12,\, 0.12^2,\, 1.01,\, 1.60)$ | $[1.01, 1.60]$ | Strictly $> 1$ for finite total productivity; Gorkha aftershock sequence exhibited $p \approx 1.08\text{–}1.20$ (Adhikari et al., 2015). |
| $d_0, \gamma_s, q_s$ (isotropic spatial kernel) | $d_0 \sim \mathrm{LogNormal}(\ln 3.0, 0.5^2)\,\mathrm{km}$, $q_s \sim \mathrm{TruncatedNormal}(1.7, 0.2^2, 1.2, 2.5)$ | $q_s > 1$ | Power-law spatial aftershock decay scaling with rupture length $e^{0.5(M_i - M_0)}$ (Ogata, 1998; Zhuang et al., 2002). |

For the **MHT Characteristic Renewal comparison** (Brownian Passage Time, Matthews et al., 2002), the aperiodicity parameter uses $\alpha_{\mathrm{BPT}} \sim \mathrm{TruncatedNormal}(0.45,\, 0.12^2,\, 0.20,\, 0.85)$ following working-group consensus for plate-boundary megathrusts.

---

## 6. Ground Motion Model (GMM) Epistemic Weights Prior

To account for epistemic uncertainty across tectonic regimes in the Himalaya, four verified GMMs are combined:
1. **ASK14** (Abrahamson, Silva, & Kamai, 2014 — NGA-West2 active shallow crust).
2. **BSSA14** (Boore, Stewart, Seyhan, & Atkinson, 2014 — NGA-West2 active shallow crust).
3. **CB14** (Campbell & Bozorgnia, 2014 — NGA-West2 active shallow crust with hanging-wall & basin terms).
4. **BCHydro / Abrahamson et al. (2016) [AGA16]** (Subduction interface & intraslab model, essential for low-angle MHT megathrust ruptures up to $M_w\,9.0$ and deep Indian-slab events where shallow crustal NGA-West2 models extrapolate beyond $M_w\,8.0\text{–}8.5$; verified on 2015 Gorkha recordings by Chadha et al., 2016 and Stevens et al., 2018).

Epistemic weights $\mathbf{w}_r = (w_{r,1},\dots,w_{r,K})$ per tectonic regime $r \in \{\text{MHT Interface}, \text{Shallow Crust}, \text{Deep/Foreland}\}$ follow an informative Dirichlet prior:
$$\mathbf{w}_{\mathrm{MHT}} \sim \mathrm{Dirichlet}(\boldsymbol{\alpha} = [2.5,\, 2.5,\, 2.5,\, 5.5]), \qquad \mathbf{w}_{\mathrm{Crust}} \sim \mathrm{Dirichlet}(\boldsymbol{\alpha} = [4.0,\, 4.0,\, 4.0,\, 1.0]), \qquad \mathbf{w}_{\mathrm{Deep}} \sim \mathrm{Dirichlet}(\boldsymbol{\alpha} = [2.0,\, 2.0,\, 2.0,\, 6.0]).$$
In contrast, the classical Cornell–McGuire baseline uses fixed mean point weights $\bar{\mathbf{w}}_r = \boldsymbol{\alpha}_r / \sum_k \alpha_{r,k}$.

---

## 7. Quantitative Prior Predictive Check (PPC) Criteria

Before conditioning on catalog observations, $N = 2,000$ synthetic 100-year catalogs and site hazard curves are drawn strictly from the prior distributions (`src/bayesian_psha/priors_check.py`). All priors must satisfy:
1. **Physical Rate Plausibility:** $95\%$ prior predictive interval of total regional annual rate ($M_w \ge 4.5$) falls within $[0.5,\, 150]\,\mathrm{events/yr}$ (ruling out degenerate zero-seismicity or explosive $10^5\,\mathrm{yr}^{-1}$ priors, while comfortably spanning observed Himalayan rates of $\sim 8\text{–}20\,\mathrm{events/yr}$).
2. **Magnitude Scaling Plausibility:** $99\%$ of prior-simulated maximum magnitudes in 100-year catalogs fall within $[6.2,\, 9.1]$, with zero realizations violating $M_{\max} \le 9.10$ or $b \le 0$.
3. **ETAS Subcriticality:** $100\%$ of prior ETAS realizations satisfy branching ratio $\eta < 1.0$, guaranteeing non-explosive synthetic catalogs.
4. **Ground-Motion Plausibility:** Prior predictive 475-year $\mathrm{PGA}$ at Kathmandu has median within $[0.10g,\, 1.00g]$ and $95\%$ interval within $[0.02g,\, 3.00g]$ (physically realizable ground accelerations bounded below extreme unphysical >$10g$ artifacts).
