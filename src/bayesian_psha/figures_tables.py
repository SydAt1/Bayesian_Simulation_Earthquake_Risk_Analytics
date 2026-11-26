"""Programmatic Generation of BSSA Vector Figures (PDF/SVG), LaTeX Tables, and Traceable Macros."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bayesian_psha.sbc_diagnostics import OKABE_ITO
from bayesian_psha.zones import load_tectonic_zones

plt.rcParams.update(
    {
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "pdf.fonttype": 42,  # TrueType vector text in PDF
        "ps.fonttype": 42,
    }
)


def _save_dual(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def generate_all_publication_figures(
    root: Path,
    cfg: dict[str, Any],
    p2: dict[str, Any],
    p3: dict[str, Any],
    p4: dict[str, Any],
    p5: dict[str, Any],
    mode: str = "prod",
) -> list[str]:
    """Generate all 8 publication vector figures in figures/results/."""
    fig_dir = root / "figures" / "results"
    interim_dir = root / "data" / "interim"
    res_dir = root / "results" / mode

    df_cat = pd.read_parquet(interim_dir / f"catalog_harmonized_{mode}.parquet")
    df_study = df_cat[df_cat["in_study_bbox"]].copy()
    p3_npz = np.load(interim_dir / f"phase3_posteriors_{mode}.npz")
    maps_npz = np.load(res_dir / "spatial_hazard_maps.npz")
    classical = json.loads((res_dir / "classical_baseline.json").read_text(encoding="utf-8"))
    zones = load_tectonic_zones(root / "data" / "processed" / "zones" / "himalayan_zones.geojson")
    sites = cfg["sites"]

    created = []

    # =========================================================================
    # FIGURE 1: Himalayan Seismotectonic Map & Time-Varying Mc(t) Comparison
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    zone_colors = ["#0072B2", "#56B4E9", "#009E73", "#CC79A7", "#E69F00"]
    for zi, z in enumerate(zones):
        xs, ys = z.polygon.exterior.xy
        ax1.fill(xs, ys, facecolor=zone_colors[zi], alpha=0.14, edgecolor=zone_colors[zi], lw=1.4)
        c = z.polygon.centroid
        ax1.text(c.x, c.y, z.zone_id.replace("_", "-"), fontsize=7.8, fontweight="bold", ha="center", va="center", color="#222222",
                 bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.72})

    sub_plot = df_study[df_study["mw_mean"] >= 4.2].sort_values("mw_mean")
    sizes = 4.0 + 3.2 * ((sub_plot["mw_mean"].to_numpy() - 4.0) ** 2.3)
    sc = ax1.scatter(
        sub_plot["lon"],
        sub_plot["lat"],
        s=sizes,
        c=np.clip(sub_plot["depth_km"].to_numpy(), 0.0, 80.0),
        cmap="viridis_r",
        alpha=0.72,
        edgecolors="black",
        linewidths=0.25,
        zorder=4,
    )
    cbar = fig.colorbar(sc, ax=ax1, fraction=0.042, pad=0.02)
    cbar.set_label("Hypocentral Depth (km)")

    for sname, sinfo in sites.items():
        ax1.scatter(sinfo["lon"], sinfo["lat"], marker="^", s=85, color="#D55E00", edgecolors="white", lw=0.9, zorder=7)
        ax1.text(sinfo["lon"] + 0.12, sinfo["lat"] + 0.08, sname, fontsize=8.3, fontweight="bold", color="#881100", zorder=8)

    # Annotate key historical/modern ruptures
    ax1.annotate("1934 $M_w$ 8.0", xy=(86.94, 27.28), xytext=(87.4, 26.0),
                 arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=7.8, fontweight="bold")
    ax1.annotate("2015 $M_w$ 7.8", xy=(84.73, 28.23), xytext=(83.2, 29.5),
                 arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=7.8, fontweight="bold")
    ax1.annotate("2025 $M_w$ 7.1", xy=(87.38, 28.60), xytext=(87.2, 30.2),
                 arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=7.8, fontweight="bold")

    ax1.set_xlim(79.3, 89.2)
    ax1.set_ylim(25.3, 31.2)
    ax1.set_xlabel("Longitude ($^\\circ$E)")
    ax1.set_ylabel("Latitude ($^\\circ$N)")
    ax1.set_title("(a) Himalayan Source Zones & Harmonized Catalog (1900–2025)")
    ax1.grid(True, ls=":", alpha=0.45)

    mc_rows = p2["mc_comparison_gk"]
    x_ep = np.arange(len(mc_rows))
    ep_labels = [f"{r['start_year']}–{r['end_year']}" for r in mc_rows]
    ax2.plot(x_ep - 0.12, [r["mc_stepp"] for r in mc_rows], "s--", color=OKABE_ITO[4], lw=1.5, label="Stepp (1972)")
    ax2.errorbar(x_ep - 0.04, [r["mc_maxc"] for r in mc_rows], yerr=[1.645 * r["mc_maxc_sd"] for r in mc_rows],
                 fmt="o-", color=OKABE_ITO[2], lw=1.6, capsize=3, label="MAXC+0.2 (90% CI)")
    ax2.errorbar(x_ep + 0.04, [r["mc_mbs"] for r in mc_rows], yerr=[1.645 * r["mc_mbs_sd"] for r in mc_rows],
                 fmt="^-", color=OKABE_ITO[3], lw=1.6, capsize=3, label="MBS (90% CI)")
    ax2.errorbar(x_ep + 0.12, [r["mc_bayes_90"] for r in mc_rows], yerr=[1.645 * r["mc_bayes_90_sd"] for r in mc_rows],
                 fmt="D-", color=OKABE_ITO[0], lw=2.0, capsize=3.5, label="Bayesian $M_{c,90}$ (90% CI)")
    ax2.plot(x_ep + 0.12, [r["mc_bayes_mu"] for r in mc_rows], "d:", color=OKABE_ITO[5], lw=1.4, label="Bayesian $\\mu_c$ (50% det.)")
    ax2.set_xticks(x_ep)
    ax2.set_xticklabels(ep_labels, rotation=15)
    ax2.set_ylabel("Completeness Magnitude ($M_w$)")
    ax2.set_title("(b) Time-Varying Completeness $M_c(t)$ Across Estimators")
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True)

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig1_seismotectonic_catalog_mc")
    created.append("fig1_seismotectonic_catalog_mc.pdf")

    # =========================================================================
    # FIGURE 2: Clean Vector Probabilistic Graphical Model / Workflow DAG
    # =========================================================================
    fig, ax = plt.subplots(figsize=(11.5, 4.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    nodes = [
        (1.3, 4.1, "Raw Catalogs\nUSGS ComCat + ISC-GEM\n($M_{\\mathrm{obs}}, \\mathrm{scale}_i$)", "#EAEAEA", "rect"),
        (1.3, 2.5, "Latent $M_{w,i}$\n$M_{w,i} \\sim \\mathcal{N}(\\mu_{\\mathrm{conv}}, \\sigma_{M_w}^2)$", "#D6EAF8", "ellipse"),
        (1.3, 0.9, "Bayesian Detection\n$\\Phi((m - \\mu_{c,e})/\\sigma_c)$", "#D6EAF8", "ellipse"),
        (4.3, 4.2, "Hyperpriors\n$(\\mu_b, \\tau_b, \\mu_{\\log r}, \\tau_{\\log r})$", "#D5F5E3", "ellipse"),
        (4.3, 2.5, "Zone Recurrence\n$(\\lambda_z, b_z)$ [Pooled]\n+ Tectonic $M_{\\max,z}$", "#D5F5E3", "ellipse"),
        (4.3, 0.9, "Clustering / Renewal\nETAS $(\\mu, \\eta, \\alpha, c, p)$\n& BPT $(\\alpha_{\\mathrm{BPT}})$", "#FCF3CF", "ellipse"),
        (7.5, 3.6, "Zone Geometry $\\delta\\phi$\n& Rupture Scaling", "#FADBD8", "ellipse"),
        (7.5, 1.6, "GMM Ensemble $\\mathbf{w}_r$\nASK14, BSSA14, CB14, AGA16\n+ Aleatory $\\sigma_{\\mathrm{GMM}}(\\tau, \\phi)$", "#FADBD8", "ellipse"),
        (10.5, 2.6, "10,000-Catalog MC\nHazard Curves, UHS,\nMaps, Sobol $S_T$, CSEP", "#EBDEF0", "rect"),
    ]
    for x, y, txt, col, shp in nodes:
        box_style = "round,pad=0.38" if shp == "rect" else "round4,pad=0.42"
        ax.text(
            x, y, txt, ha="center", va="center", fontsize=8.4, fontweight="medium",
            bbox={"boxstyle": box_style, "fc": col, "ec": "#333333", "lw": 1.3},
        )

    arrows = [
        ((1.3, 3.55), (1.3, 2.98)),
        ((2.35, 2.5), (3.20, 2.5)),
        ((2.35, 0.9), (3.25, 2.15)),
        ((4.3, 3.72), (4.3, 3.05)),
        ((2.35, 2.3), (3.20, 1.15)),
        ((5.45, 2.5), (9.35, 2.7)),
        ((5.45, 0.9), (9.35, 2.35)),
        ((8.65, 3.5), (9.45, 2.95)),
        ((8.75, 1.7), (9.45, 2.35)),
    ]
    for (x0, y0), (x1, y1) in arrows:
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops={"arrowstyle": "-|>", "lw": 1.35, "color": "#333333"})

    ax.set_title("Joint Hierarchical Bayesian PSHA Directed Acyclic Graph (DAG) & Uncertainty Propagation Pipeline", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig2_methods_dag")
    created.append("fig2_methods_dag.pdf")

    # =========================================================================
    # FIGURE 3: Zone Partial-Pooling Posteriors & Spatiotemporal ETAS Posterior
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.0))
    z_ids = [z.zone_id for z in zones]
    x_z = np.arange(len(z_ids))
    h_b = p3_npz["hier_b"]
    b_b = p3_npz["base_b"]
    w_full = classical["weichert_full"]

    ax1.errorbar(x_z - 0.12, np.mean(h_b, axis=0),
                 yerr=[np.mean(h_b, axis=0) - np.percentile(h_b, 5, axis=0), np.percentile(h_b, 95, axis=0) - np.mean(h_b, axis=0)],
                 fmt="o", color=OKABE_ITO[0], lw=1.8, capsize=3.5, label="Hierarchical Bayes (90% CI)")
    ax1.errorbar(x_z + 0.02, np.mean(b_b, axis=0),
                 yerr=[np.mean(b_b, axis=0) - np.percentile(b_b, 5, axis=0), np.percentile(b_b, 95, axis=0) - np.mean(b_b, axis=0)],
                 fmt="s", color=OKABE_ITO[2], lw=1.4, capsize=3, label="Unpooled Gamma–Poisson")
    ax1.scatter(x_z + 0.15, [w["b_mle"] for w in w_full], marker="^", s=48, color=OKABE_ITO[1], zorder=5, label="Classical Weichert MLE")
    ax1.axhline(p3["hierarchical_posterior_summary"]["hyperparameters"]["mu_b"]["mean"], color="gray", ls="--", lw=1.0, label="Hyper-mean $\\mu_b$")
    ax1.set_xticks(x_z)
    ax1.set_xticklabels([z.replace("_", "\n") for z in z_ids], fontsize=7.8)
    ax1.set_ylabel("Gutenberg–Richter $b$-value")
    ax1.set_title("(a) Partial Pooling Shrinkage of Zone $b_z$")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=7.5)

    h_lam = p3_npz["hier_lambda"]
    ax2.errorbar(x_z - 0.08, np.mean(h_lam, axis=0),
                 yerr=[np.mean(h_lam, axis=0) - np.percentile(h_lam, 5, axis=0), np.percentile(h_lam, 95, axis=0) - np.mean(h_lam, axis=0)],
                 fmt="o", color=OKABE_ITO[0], lw=1.8, capsize=3.5, label="Hierarchical Bayes (90% CI)")
    ax2.scatter(x_z + 0.10, [w["lambda_mle"] for w in w_full], marker="^", s=48, color=OKABE_ITO[1], zorder=5, label="Classical Weichert MLE")
    ax2.set_xticks(x_z)
    ax2.set_xticklabels([z.replace("_", "\n") for z in z_ids], fontsize=7.8)
    ax2.set_ylabel("Annual Rate $\\lambda_z$ ($M_w \\geq 4.5$, $\\mathrm{yr}^{-1}$)")
    ax2.set_title("(b) Zone Activity Rates $\\lambda_z$")
    ax2.grid(True, ls=":", alpha=0.5)
    ax2.legend(fontsize=7.8)

    ax3.scatter(p3_npz["etas_mu_yr"][::3], p3_npz["etas_branch"][::3], s=10, alpha=0.35, color=OKABE_ITO[3])
    ax3.axvline(np.mean(p3_npz["etas_mu_yr"]), color="black", ls="--", lw=1.0)
    ax3.axhline(np.mean(p3_npz["etas_branch"]), color="black", ls=":", lw=1.0)
    ax3.set_xlabel("ETAS Background Rate $\\mu$ ($M_w \\geq 4.6$, $\\mathrm{yr}^{-1}$)")
    ax3.set_ylabel("Branching Ratio $\\eta$")
    ax3.set_title("(c) Joint Posterior of ETAS $(\\mu, \\eta)$")
    ax3.grid(True, ls=":", alpha=0.5)

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig3_posterior_zones_etas")
    created.append("fig3_posterior_zones_etas.pdf")

    # =========================================================================
    # FIGURE 4: Site-Specific Seismic Hazard Curves (50%, 90%, 95% CIs vs Classical)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    for ax, sname in zip(axes.ravel(), sites.keys()):
        sd = p4["focus_sites_hazard"][sname]
        cd = classical["sites_hazard"][sname]
        x = np.asarray(sd["iml_grid_g"])

        ax.fill_between(x, np.maximum(sd["annual_rate_ci95"][0], 1e-7), sd["annual_rate_ci95"][1], color=OKABE_ITO[5], alpha=0.22, label="95% Credible Interval")
        ax.fill_between(x, np.maximum(sd["annual_rate_ci90"][0], 1e-7), sd["annual_rate_ci90"][1], color=OKABE_ITO[0], alpha=0.28, label="90% Credible Interval")
        ax.fill_between(x, np.maximum(sd["annual_rate_ci50"][0], 1e-7), sd["annual_rate_ci50"][1], color=OKABE_ITO[0], alpha=0.45, label="50% Credible Interval")
        ax.loglog(x, sd["annual_rate_mean"], color=OKABE_ITO[0], lw=2.2, label="Bayesian Mean")
        ax.loglog(x, sd["annual_rate_median"], color="#003366", lw=1.4, ls="--", label="Bayesian Median")
        ax.loglog(cd["iml_grid_g"], cd["mean_annual_rate"], color=OKABE_ITO[1], lw=1.9, ls="-.", label="Classical Logic Tree")

        ax.axhline(1.0 / 475.0, color="#444444", ls=":", lw=1.0)
        ax.axhline(1.0 / 2475.0, color="#777777", ls=":", lw=1.0)
        ax.text(0.006, 1.0 / 475.0 * 1.18, "$T_R = 475$ yr", fontsize=7.5, color="#333333")
        ax.text(0.006, 1.0 / 2475.0 * 1.18, "$T_R = 2475$ yr", fontsize=7.5, color="#555555")

        ax.set_xlim(0.005, 3.0)
        ax.set_ylim(1e-5, 2.0)
        ax.set_xlabel("Peak Ground Acceleration, PGA ($g$)")
        ax.set_ylabel("Annual Rate of Exceedance $\\nu$ ($\\mathrm{yr}^{-1}$)")
        ax.set_title(f"{sname} ($V_{{S30}}={int(sites[sname]['vs30'])}$ m/s) — 475-yr Mean: {sd['pga_475_mean_curve_g']:.2f}$g$")
        ax.grid(True, which="both", ls=":", alpha=0.4)
        if sname == "Kathmandu":
            ax.legend(loc="lower left", fontsize=7.5)

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig4_site_hazard_curves")
    created.append("fig4_site_hazard_curves.pdf")

    # =========================================================================
    # FIGURE 5: Uniform Hazard Spectra (UHS) at 475-yr and 2475-yr Return Periods
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.0))
    for ax, sname in zip(axes.ravel(), sites.keys()):
        sd = p4["focus_sites_hazard"][sname]
        cd = classical["sites_hazard"][sname]
        pers = np.asarray(sd["uhs_periods_s"], dtype=float)
        pers_plot = np.where(pers == 0.0, 0.02, pers)

        u4 = sd["uhs_475"]
        u24 = sd["uhs_2475"]
        ax.fill_between(pers_plot, u4["ci90_lo"], u4["ci90_hi"], color=OKABE_ITO[0], alpha=0.25, label="475-yr Bayes 90% CI")
        ax.plot(pers_plot, u4["mean_g"], "o-", ms=3.5, color=OKABE_ITO[0], lw=2.0, label="475-yr Bayes Mean")
        ax.plot(pers_plot, cd["uhs_475_g"], "--", color=OKABE_ITO[0], lw=1.3, alpha=0.85, label="475-yr Classical")

        ax.fill_between(pers_plot, u24["ci90_lo"], u24["ci90_hi"], color=OKABE_ITO[1], alpha=0.22, label="2475-yr Bayes 90% CI")
        ax.plot(pers_plot, u24["mean_g"], "s-", ms=3.5, color=OKABE_ITO[1], lw=2.0, label="2475-yr Bayes Mean")
        ax.plot(pers_plot, cd["uhs_2475_g"], "--", color=OKABE_ITO[1], lw=1.3, alpha=0.85, label="2475-yr Classical")

        ax.set_xscale("log")
        ax.set_xlim(0.02, 3.0)
        ax.set_xlabel("Spectral Period $T$ (s) [PGA plotted at 0.02 s]")
        ax.set_ylabel("Spectral Acceleration $\\mathrm{Sa}(T)$ ($g$)")
        ax.set_title(f"{sname} Uniform Hazard Spectra")
        ax.grid(True, which="both", ls=":", alpha=0.45)
        if sname == "Kathmandu":
            ax.legend(loc="upper right", fontsize=7.3, ncol=2)

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig5_uniform_hazard_spectra")
    created.append("fig5_uniform_hazard_spectra.pdf")

    # =========================================================================
    # FIGURE 6: Spatial Hazard Maps, Uncertainty Maps & ETAS/Renewal Comparison
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 8.2))
    lats_1d = maps_npz["lats_1d"]
    lons_1d = maps_npz["lons_1d"]
    lon_g, lat_g = np.meshgrid(lons_1d, lats_1d)

    def _overlay_zones_sites(ax_m: plt.Axes) -> None:
        for z in zones:
            xs, ys = z.polygon.exterior.xy
            ax_m.plot(xs, ys, color="white", lw=0.85, alpha=0.85)
        for sn, si in sites.items():
            ax_m.scatter(si["lon"], si["lat"], marker="^", s=52, color="#FF3300", edgecolors="white", lw=0.7, zorder=6)
            ax_m.text(si["lon"] + 0.1, si["lat"] + 0.06, sn[:3].upper(), color="white", fontsize=7.5, fontweight="bold")
        ax_m.set_xlim(float(lons_1d[0]), float(lons_1d[-1]))
        ax_m.set_ylim(float(lats_1d[0]), float(lats_1d[-1]))
        ax_m.set_xlabel("Longitude ($^\\circ$E)")
        ax_m.set_ylabel("Latitude ($^\\circ$N)")

    im0 = axes[0, 0].pcolormesh(lon_g, lat_g, maps_npz["pga475_mean"], cmap="viridis", shading="auto")
    _overlay_zones_sites(axes[0, 0])
    axes[0, 0].set_title("(a) Posterior Mean 475-yr PGA ($g$)")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.045, pad=0.02, label="PGA ($g$)")

    im1 = axes[0, 1].pcolormesh(lon_g, lat_g, maps_npz["pga475_ci90_width"], cmap="cividis", shading="auto")
    _overlay_zones_sites(axes[0, 1])
    axes[0, 1].set_title("(b) Epistemic Uncertainty: 475-yr PGA 90% CI Width ($g$)")
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.045, pad=0.02, label="$\\mathrm{PGA}_{95}-\\mathrm{PGA}_{05}$ ($g$)")

    im2 = axes[1, 0].pcolormesh(lon_g, lat_g, maps_npz["pga2475_mean"], cmap="plasma", shading="auto")
    _overlay_zones_sites(axes[1, 0])
    axes[1, 0].set_title("(c) Posterior Mean 2475-yr PGA ($g$)")
    fig.colorbar(im2, ax=axes[1, 0], fraction=0.045, pad=0.02, label="PGA ($g$)")

    # Panel (d): Stationary Poisson vs ETAS Clustering vs BPT MHT Renewal (RQ3 / H3)
    cl_comp = p4["clustering_vs_poisson"]
    s_list = list(sites.keys())
    x_s = np.arange(len(s_list))
    w_bar = 0.25
    axes[1, 1].bar(x_s - w_bar, [cl_comp[s]["poisson_mc_pga475_g"] for s in s_list], width=w_bar, color=OKABE_ITO[0], label="Declustered Poisson (MC)")
    axes[1, 1].bar(x_s, [cl_comp[s]["etas_mc_pga475_g"] for s in s_list], width=w_bar, color=OKABE_ITO[1], label="Spatiotemporal ETAS (MC)")
    axes[1, 1].bar(x_s + w_bar, [cl_comp[s]["bpt_renewal_mc_pga475_g"] for s in s_list], width=w_bar, color=OKABE_ITO[2], label="MHT BPT Renewal (MC)")
    axes[1, 1].set_xticks(x_s)
    axes[1, 1].set_xticklabels(s_list)
    axes[1, 1].set_ylabel("50-yr 90th Percentile (475-yr) PGA ($g$)")
    axes[1, 1].set_title("(d) Poisson vs. ETAS Clustering vs. BPT Renewal (RQ3)")
    axes[1, 1].grid(True, axis="y", ls=":", alpha=0.5)
    axes[1, 1].legend(fontsize=8.0)

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig6_spatial_hazard_uncertainty_maps")
    created.append("fig6_spatial_hazard_uncertainty_maps.pdf")

    # =========================================================================
    # FIGURE 7: Global Sobol Variance Decomposition (Spectral Regime Flip, RQ1)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.6))
    sob = p4["sobol_decomposition"]["sites"]
    factors = p4["sobol_decomposition"]["factors"]
    f_labels = ["$M_c$", "$b$-value", "$\\lambda$ rate", "$M_{\\max}$", "Zone Geom.", "GMM Choice"]
    f_cols = [OKABE_ITO[4], OKABE_ITO[0], OKABE_ITO[2], OKABE_ITO[6], OKABE_ITO[1], OKABE_ITO[3]]

    for ax, metric_key, title_tag in [
        (axes[0], "PGA_475", "(a) Total-Order Sobol $S_T$ — 475-yr Short-Period PGA"),
        (axes[1], "Sa1p0_2475", "(b) Total-Order Sobol $S_T$ — 2475-yr Long-Period $\\mathrm{Sa}(1.0\\,\\mathrm{s})$"),
    ]:
        s_names = list(sites.keys())
        x_pos = np.arange(len(s_names))
        bw = 0.13
        for fi, (f, flab) in enumerate(zip(factors, f_labels)):
            vals = [sob[sn][metric_key]["ST"][f] for sn in s_names]
            errs = [sob[sn][metric_key]["ST_conf"][f] for sn in s_names]
            ax.bar(x_pos + (fi - 2.5) * bw, vals, width=bw, yerr=errs, capsize=2, color=f_cols[fi], label=flab)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(s_names)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Total-Order Sobol Sensitivity Index $S_{T,i}$")
        ax.set_title(title_tag)
        ax.grid(True, axis="y", ls=":", alpha=0.5)
        if metric_key == "PGA_475":
            ax.legend(ncol=2, fontsize=8.0, loc="upper left")

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig7_sobol_variance_decomposition")
    created.append("fig7_sobol_variance_decomposition.pdf")

    # =========================================================================
    # FIGURE 8: Prospective CSEP Validation, Single-Source Ablations & Sensitivity
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.0, 4.6))

    csep_gk = p5["csep_prospective_validation"]["declustered_mainshock_evaluation"]
    csep_full = p5["csep_prospective_validation"]["full_undeclustered_evaluation"]
    models_c = ["Bayes\nHier. (GK)", "Classical\nTree (GK)", "Uniform\nNull (GK)", "Bayes\nETAS (Full)", "Bayes\nPois. (Full)"]
    means_c = [
        csep_gk["bayesian_hierarchical"]["forecast_mean_events"],
        csep_gk["classical_logic_tree"]["forecast_mean_events"],
        csep_gk["uniform_poisson_null"]["forecast_mean_events"],
        csep_full["bayesian_etas"]["forecast_mean_events"],
        csep_full["bayesian_stationary_poisson"]["forecast_mean_events"],
    ]
    ci_lo = [
        means_c[0] - csep_gk["bayesian_hierarchical"]["forecast_ci95_events"][0],
        means_c[1] - csep_gk["classical_logic_tree"]["forecast_ci95_events"][0],
        means_c[2] - csep_gk["uniform_poisson_null"]["forecast_ci95_events"][0],
        means_c[3] - csep_full["bayesian_etas"]["forecast_ci95_events"][0],
        means_c[4] - csep_full["bayesian_stationary_poisson"]["forecast_ci95_events"][0],
    ]
    ci_hi = [
        csep_gk["bayesian_hierarchical"]["forecast_ci95_events"][1] - means_c[0],
        csep_gk["classical_logic_tree"]["forecast_ci95_events"][1] - means_c[1],
        csep_gk["uniform_poisson_null"]["forecast_ci95_events"][1] - means_c[2],
        csep_full["bayesian_etas"]["forecast_ci95_events"][1] - means_c[3],
        csep_full["bayesian_stationary_poisson"]["forecast_ci95_events"][1] - means_c[4],
    ]
    xc = np.arange(len(models_c))
    ax1.errorbar(xc, means_c, yerr=[ci_lo, ci_hi], fmt="o", color=OKABE_ITO[0], lw=1.8, capsize=4, label="Forecast 95% PI")
    ax1.scatter([0, 1, 2], [csep_gk["bayesian_hierarchical"]["n_obs_events"]] * 3, marker="*", s=95, color=OKABE_ITO[1], zorder=6, label="Observed GK ($N=131$)")
    ax1.scatter([3, 4], [csep_full["bayesian_etas"]["n_obs_events"]] * 2, marker="D", s=55, color="#AA0000", zorder=6, label="Observed Full ($N=538$)")
    ax1.set_xticks(xc)
    ax1.set_xticklabels(models_c, fontsize=7.6)
    ax1.set_ylabel("2015–2025 Event Count ($M_w \\geq 4.5$)")
    ax1.set_title("(a) Prospective CSEP N-Test (2015–2025)")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=7.4, loc="upper left")

    # Panel (b): Ablations (% change in 90% CI width at Kathmandu & Dhangadhi)
    ab_keys = ["Freeze_Zone_Geometry", "Freeze_GMM_Weights", "Freeze_b_Value", "Freeze_Activity_Rate", "Freeze_Mc_Coupling", "Freeze_Mmax"]
    ab_labs = ["No Zone Geom.", "No GMM Unc.", "No $b$ Unc.", "No $\\lambda$ Unc.", "No $M_c$ Coupl.", "No $M_{\\max}$ Unc."]
    ya = np.arange(len(ab_keys))
    ktm_ab = [p5["uncertainty_ablations"]["Kathmandu"][k]["ci90_width_change_pct_475"] for k in ab_keys]
    dng_ab = [p5["uncertainty_ablations"]["Dhangadhi"][k]["ci90_width_change_pct_475"] for k in ab_keys]
    ax2.barh(ya - 0.17, ktm_ab, height=0.34, color=OKABE_ITO[0], label="Kathmandu")
    ax2.barh(ya + 0.17, dng_ab, height=0.34, color=OKABE_ITO[2], label="Dhangadhi")
    ax2.axvline(0.0, color="black", lw=1.0)
    ax2.set_yticks(ya)
    ax2.set_yticklabels(ab_labs, fontsize=8.0)
    ax2.set_xlabel("Change in 475-yr PGA 90% CI Width (%)")
    ax2.set_title("(b) Single-Source Epistemic Ablations")
    ax2.grid(True, axis="x", ls=":", alpha=0.5)
    ax2.legend(fontsize=7.8)

    # Panel (c): Sensitivity Forest Plot at Kathmandu
    sens = p5["sensitivity_analyses"]
    s_order = [
        ("Reference_Hierarchical_GK", "Reference (Bayes GK)"),
        ("Prior_Diffuse_b_sd0p35", "Diffuse $b$ Prior ($\\sigma=0.35$)"),
        ("Prior_LowThrust_b_0p88", "Thrust $b$ Prior ($\\mu=0.88$)"),
        ("Mmax_Conservative_minus0p35", "$M_{\\max} - 0.35$ mag"),
        ("Mmax_Supercycle_plus0p35", "$M_{\\max} + 0.35$ mag"),
        ("Mc_Fixed_MAXC", "Fixed $M_c$: MAXC+0.2"),
        ("Mc_Fixed_MBS", "Fixed $M_c$: MBS"),
        ("Mc_Fixed_Stepp1972", "Fixed $M_c$: Stepp (1972)"),
        ("Declustering_Reasenberg_1985", "Reasenberg (1985)"),
        ("Undeclustered_Naive_Poisson", "Naive Undeclustered"),
    ]
    ys = np.arange(len(s_order))
    s_means = [sens[k]["Kathmandu"]["pga475_mean_g"] for k, _ in s_order]
    s_lo = [s_means[i] - sens[k]["Kathmandu"]["pga475_ci90_g"][0] for i, (k, _) in enumerate(s_order)]
    s_hi = [sens[k]["Kathmandu"]["pga475_ci90_g"][1] - s_means[i] for i, (k, _) in enumerate(s_order)]
    ax3.errorbar(s_means, ys, xerr=[s_lo, s_hi], fmt="o", color=OKABE_ITO[3], lw=1.5, capsize=3)
    ax3.axvline(s_means[0], color=OKABE_ITO[0], ls="--", lw=1.2)
    ax3.set_yticks(ys)
    ax3.set_yticklabels([lab for _, lab in s_order], fontsize=7.6)
    ax3.set_xlabel("Kathmandu 475-yr PGA ($g$, Mean & 90% CI)")
    ax3.set_title("(c) Methodological & Prior Sensitivity")
    ax3.grid(True, axis="x", ls=":", alpha=0.5)

    fig.tight_layout()
    _save_dual(fig, fig_dir, "fig8_csep_ablations_sensitivity")
    created.append("fig8_csep_ablations_sensitivity.pdf")

    return created


def generate_latex_tables_and_macros(
    root: Path,
    p2: dict[str, Any],
    p3: dict[str, Any],
    p4: dict[str, Any],
    p5: dict[str, Any],
) -> None:
    """Programmatically write paper/metrics.tex and paper/tables/*.tex from pipeline JSONs."""
    paper_dir = root / "paper"
    tab_dir = paper_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)
    res_prod = root / "results" / "prod"
    classical = json.loads((res_prod / "classical_baseline.json").read_text(encoding="utf-8"))
    meta_raw = json.loads((root / "data" / "raw" / "metadata.json").read_text(encoding="utf-8"))

    banner = "% AUTO-GENERATED by src/bayesian_psha/figures_tables.py -- DO NOT EDIT MANUALLY\n"

    # -------------------------------------------------------------------------
    # 1. Macro definitions in paper/metrics.tex
    # -------------------------------------------------------------------------
    ktm = p4["focus_sites_hazard"]["Kathmandu"]
    pok = p4["focus_sites_hazard"]["Pokhara"]
    bir = p4["focus_sites_hazard"]["Biratnagar"]
    dhg = p4["focus_sites_hazard"]["Dhangadhi"]
    csep_gk = p5["csep_prospective_validation"]["declustered_mainshock_evaluation"]
    csep_fl = p5["csep_prospective_validation"]["full_undeclustered_evaluation"]
    csep_h2 = p5["csep_prospective_validation"]["hypothesis_H2_and_clustering_forecast_check"]
    loo = p5["psis_loo_waic_comparison"]
    diag_h = p3["mcmc_diagnostics"]["hierarchical_truncated_gr"]
    etas_f = p3["etas_posterior_full"]
    eq_v = p3["equivalence_verification"]

    macros = [
        banner,
        f"\\newcommand{{\\NUsgsRaw}}{{{meta_raw['deduplication']['n_usgs_input']}}}",
        f"\\newcommand{{\\NIscRaw}}{{{meta_raw['deduplication']['n_isc_input']}}}",
        f"\\newcommand{{\\NDedupTotal}}{{{p2['n_total_with_buffer']}}}",
        f"\\newcommand{{\\NStudyEvents}}{{{p2['n_study_bbox']}}}",
        f"\\newcommand{{\\NGKMain}}{{{p2['n_mainshocks_gardner_knopoff']}}}",
        f"\\newcommand{{\\NReasMain}}{{{p2['n_mainshocks_reasenberg']}}}",
        f"\\newcommand{{\\PctRemovedGK}}{{{100.0 * p2['fraction_removed_gk']:.1f}\\%}}",
        f"\\newcommand{{\\PctRemovedReas}}{{{100.0 * p2['fraction_removed_reas']:.1f}\\%}}",
        f"\\newcommand{{\\HierMaxRhat}}{{{diag_h['max_rhat']:.4f}}}",
        f"\\newcommand{{\\HierMinESS}}{{{int(round(diag_h['min_ess_bulk']))}}}",
        f"\\newcommand{{\\HierDivergences}}{{{diag_h['n_divergences']}}}",
        f"\\newcommand{{\\EquivRelDiffPct}}{{{100.0 * eq_v['rel_diff_pga475']:.2f}\\%}}",
        f"\\newcommand{{\\HyperMuB}}{{{p3['hierarchical_posterior_summary']['hyperparameters']['mu_b']['mean']:.2f}}}",
        f"\\newcommand{{\\EtasMuYr}}{{{etas_f['mu_yr_mean']:.2f}}}",
        f"\\newcommand{{\\EtasBranch}}{{{etas_f['branching_ratio_mean']:.3f}}}",
        f"\\newcommand{{\\EtasPOmori}}{{{etas_f['p_omori_mean']:.3f}}}",
        f"\\newcommand{{\\NCatalogsMC}}{{{p4['n_synthetic_catalogs']:,}}}",
        f"\\newcommand{{\\KtmPGAFourSevenFive}}{{{ktm['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\KtmPGAFourSevenFiveCI}}{{{ktm['pga_475_ci90_g'][0]:.3f}\\text{{--}}{ktm['pga_475_ci90_g'][1]:.3f}}}",
        f"\\newcommand{{\\KtmPGATwoFourSevenFive}}{{{ktm['pga_2475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\PokPGAFourSevenFive}}{{{pok['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\BirPGAFourSevenFive}}{{{bir['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\DhgPGAFourSevenFive}}{{{dhg['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\ClassKtmPGAFourSevenFive}}{{{classical['sites_hazard']['Kathmandu']['pga_475_mean_curve']:.3f}}}",
        f"\\newcommand{{\\EtasMeanShiftFourSevenFive}}{{{100.0 * p4['hypothesis_H3_check']['mean_abs_etas_rel_diff_475']:.1f}\\%}}",
        f"\\newcommand{{\\EtasMeanShiftTwoFourSevenFive}}{{{100.0 * p4['hypothesis_H3_check']['mean_abs_etas_rel_diff_2475']:.1f}\\%}}",
        f"\\newcommand{{\\DhgBPTRelShift}}{{{100.0 * p4['clustering_vs_poisson']['Dhangadhi']['bpt_vs_poisson_rel_diff_475']:+.1f}\\%}}",
        f"\\newcommand{{\\KtmBPTRelShift}}{{{100.0 * p4['clustering_vs_poisson']['Kathmandu']['bpt_vs_poisson_rel_diff_475']:+.1f}\\%}}",
        f"\\newcommand{{\\DeltaELPDLoo}}{{{loo['delta_elpd_loo_hier_minus_base']:+.2f}}}",
        f"\\newcommand{{\\SEDeltaELPDLoo}}{{{loo['se_delta_elpd_loo']:.2f}}}",
        f"\\newcommand{{\\MaxParetoK}}{{{loo['hierarchical_truncated_gr']['max_pareto_k']:.3f}}}",
        f"\\newcommand{{\\CSEPObsGK}}{{{csep_gk['bayesian_hierarchical']['n_obs_events']}}}",
        f"\\newcommand{{\\CSEPObsFull}}{{{csep_fl['bayesian_etas']['n_obs_events']}}}",
        f"\\newcommand{{\\IGBayesVsClass}}{{{csep_h2['ig_bayes_vs_classical_bits_per_event']:+.4f}}}",
        f"\\newcommand{{\\IGBayesVsUnif}}{{{csep_h2['ig_bayes_vs_uniform_bits_per_event']:+.4f}}}",
        f"\\newcommand{{\\SBCMinKSPval}}{{{min(v['ks_pvalue'] for v in p3['sbc_calibration']['ks_uniformity_tests'].values()):.3f}}}",
    ]
    (paper_dir / "metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 1: Epoch Completeness Mc(t) & Tectonic Zone Posterior Summaries
    # -------------------------------------------------------------------------
    t1 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Time-varying magnitude of completeness ($M_c$) estimates across historical-to-modern epochs (top, Gardner--Knopoff mainshocks) and posterior recurrence parameters across the five Himalayan tectonic zones (bottom, $M_w \\geq 4.5$, 90\\% credible intervals).}",
        "\\label{tab:mc_zones}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\textbf{Observational Epoch} & \\textbf{Events ($N$)} & \\textbf{Stepp (1972)} & \\textbf{MAXC+0.2} & \\textbf{MBS} & \\textbf{Bayesian $M_{c,90}$ ($\\mu_c$)} \\\\",
        "\\midrule",
    ]
    for r in p2["mc_comparison_gk"]:
        ep_lbl = f"{r['start_year']}--{r['end_year']}"
        t1.append(
            f"{ep_lbl} & {r['n_events']} & {r['mc_stepp']:.2f} & "
            f"${r['mc_maxc']:.2f} \\pm {r['mc_maxc_sd']:.2f}$ & "
            f"${r['mc_mbs']:.2f} \\pm {r['mc_mbs_sd']:.2f}$ & "
            f"${r['mc_bayes_90']:.2f} \\pm {r['mc_bayes_90_sd']:.2f}$ (${r['mc_bayes_mu']:.2f}$) \\\\"
        )
    t1.extend(
        [
            "\\midrule",
            "\\textbf{Tectonic Zone} & \\textbf{Area ($\\mathrm{km}^2$)} & \\textbf{$N_{\\mathrm{GK}}$ ($M_w\\geq 4.5$)} & "
            "\\textbf{$\\lambda_z$ ($\\mathrm{yr}^{-1}$, 90\\% CI)} & \\textbf{$b_z$ (90\\% CI)} & \\textbf{$M_{\\max,z}$ (90\\% CI)} \\\\",
            "\\midrule",
        ]
    )
    z_post = p3["hierarchical_posterior_summary"]["zones"]
    for zid, zstat in p2["zone_statistics"].items():
        zp = z_post[zid]
        z_tex = zid.replace("_", "\\_")
        t1.append(
            f"\\texttt{{{z_tex}}} & {zstat['area_km2']:,.0f} & {zstat['n_mw_ge_4p5_gk']} & "
            f"${zp['lambda_mean']:.2f}$ $[{zp['lambda_ci90'][0]:.2f}, {zp['lambda_ci90'][1]:.2f}]$ & "
            f"${zp['b_mean']:.2f}$ $[{zp['b_ci90'][0]:.2f}, {zp['b_ci90'][1]:.2f}]$ & "
            f"${zp['mmax_mean']:.2f}$ $[{zp['mmax_ci90'][0]:.2f}, {zp['mmax_ci90'][1]:.2f}]$ \\\\"
        )
    t1.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table1_mc_zones.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 2: Focus-Site Hazard Comparison (Bayesian CIs vs Classical, ETAS, BPT)
    # -------------------------------------------------------------------------
    t2 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Site-specific ground-motion hazard summary ($g$) at 475-year and 2475-year return periods comparing the joint Bayesian hierarchical model (mean, median, 90\\% and 95\\% epistemic credible intervals), classical fixed logic-tree PSHA, and 10,000-catalog Monte Carlo Poisson, ETAS, and BPT renewal models.}",
        "\\label{tab:site_hazard}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Focus Site} & \\textbf{Bayes Mean} & \\textbf{Bayes 90\\% CI} & \\textbf{Bayes 95\\% CI} & \\textbf{Classical} & \\textbf{ETAS MC} & \\textbf{BPT Renewal MC} \\\\",
        "\\midrule",
        "\\multicolumn{7}{l}{\\textit{Panel A: 475-Year Return Period PGA ($P_{\\mathrm{exc},50}=10\\%$)}} \\\\",
    ]
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        sh = p4["focus_sites_hazard"][sname]
        ch = classical["sites_hazard"][sname]
        cl = p4["clustering_vs_poisson"][sname]
        t2.append(
            f"{sname} & {sh['pga_475_mean_curve_g']:.3f} & $[{sh['pga_475_ci90_g'][0]:.3f}, {sh['pga_475_ci90_g'][1]:.3f}]$ & "
            f"$[{sh['pga_475_ci95_g'][0]:.3f}, {sh['pga_475_ci95_g'][1]:.3f}]$ & {ch['pga_475_mean_curve']:.3f} & "
            f"{cl['etas_mc_pga475_g']:.3f} ({100*cl['etas_vs_poisson_rel_diff_475']:+.1f}\\%) & "
            f"{cl['bpt_renewal_mc_pga475_g']:.3f} ({100*cl['bpt_vs_poisson_rel_diff_475']:+.1f}\\%) \\\\"
        )
    t2.append("\\midrule")
    t2.append("\\multicolumn{7}{l}{\\textit{Panel B: 2475-Year Return Period PGA ($P_{\\mathrm{exc},50}=2\\%$)}} \\\\")
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        sh = p4["focus_sites_hazard"][sname]
        ch = classical["sites_hazard"][sname]
        cl = p4["clustering_vs_poisson"][sname]
        t2.append(
            f"{sname} & {sh['pga_2475_mean_curve_g']:.3f} & $[{sh['pga_2475_ci90_g'][0]:.3f}, {sh['pga_2475_ci90_g'][1]:.3f}]$ & "
            f"$[{sh['pga_2475_ci95_g'][0]:.3f}, {sh['pga_2475_ci95_g'][1]:.3f}]$ & {ch['pga_2475_mean_curve']:.3f} & "
            f"{cl['etas_mc_pga2475_g']:.3f} ({100*cl['etas_vs_poisson_rel_diff_2475']:+.1f}\\%) & "
            f"{cl['bpt_renewal_mc_pga2475_g']:.3f} \\\\"
        )
    t2.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table2_site_hazard.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 3: Global Sobol Variance Decomposition Indices (ST and S1)
    # -------------------------------------------------------------------------
    sob = p4["sobol_decomposition"]["sites"]
    t3 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Saltelli--Jansen total-order Sobol sensitivity indices $S_{T,i}$ (with first-order $S_{1,i}$ in parentheses for dominant terms) across epistemic uncertainty sources ($N = 28{,}672$ evaluations per site), demonstrating the regime shift from MHT boundary geometry + GMM dominance at short-period PGA to $b$-value dominance at $\\mathrm{Sa}(1.0\\,\\mathrm{s})$ (RQ1).}",
        "\\label{tab:sobol}",
        "\\small",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "\\textbf{Site} & \\textbf{Metric} & \\textbf{$M_c$} & \\textbf{$b$-value} & \\textbf{$\\lambda$ rate} & \\textbf{$M_{\\max}$} & \\textbf{Zone Geom.} & \\textbf{GMM Choice} \\\\",
        "\\midrule",
    ]
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        for mkey, mlbl in [("PGA_475", "475-yr PGA"), ("PGA_2475", "2475-yr PGA"), ("Sa1p0_475", "475-yr Sa(1s)"), ("Sa1p0_2475", "2475-yr Sa(1s)")]:
            st = sob[sname][mkey]["ST"]
            s1 = sob[sname][mkey]["S1"]
            t3.append(
                f"{sname} & {mlbl} & {st['Mc']:.3f} & {st['b_value']:.3f} ({s1['b_value']:.2f}) & "
                f"{st['lambda_rate']:.3f} & {st['Mmax']:.4f} & {st['zone_geom']:.3f} ({s1['zone_geom']:.2f}) & "
                f"{st['GMM_choice']:.3f} ({s1['GMM_choice']:.2f}) \\\\"
            )
        if sname != "Dhangadhi":
            t3.append("\\midrule")
    t3.extend(["\\bottomrule", "\\end{tabular}", "\\end{table}"])
    (tab_dir / "table3_sobol_indices.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 4: Prospective CSEP Validation (2015-2025) & PSIS-LOO-CV Comparison
    # -------------------------------------------------------------------------
    t4 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Out-of-sample prospective CSEP evaluation on the 2015--2025 test catalog ($M_w \\geq 4.5$, trained strictly on 1900--2014 data) and in-sample PSIS-LOO-CV / WAIC model comparison (RQ2 and RQ3).}",
        "\\label{tab:csep_loo}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Forecast Model} & \\textbf{$N_{\\mathrm{obs}}$} & \\textbf{$\\hat{N}$ (95\\% PI)} & \\textbf{N-test ($\\delta_1, \\delta_2$)} & \\textbf{L-test $\\gamma_L$} & \\textbf{S-test $\\gamma_S$} & \\textbf{Log-Score} & \\textbf{CRPS (Spatial)} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textit{Target A: Declustered GK Mainshocks (2015--2025)}} \\\\",
    ]
    for mkey, mlbl in [
        ("bayesian_hierarchical", "Bayesian Hierarchical PSHA"),
        ("classical_logic_tree", "Classical Logic-Tree PSHA"),
        ("uniform_poisson_null", "Spatially Uniform Poisson Null"),
    ]:
        r = csep_gk[mkey]
        s_flag = "" if r["S_test_pass"] else "$^{\\dagger}$"
        t4.append(
            f"{mlbl} & {r['n_obs_events']} & {r['forecast_mean_events']:.1f} $[{r['forecast_ci95_events'][0]}, {r['forecast_ci95_events'][1]}]$ & "
            f"({r['N_test_delta1']:.2f}, {r['N_test_delta2']:.2f}) & {r['L_test_gamma']:.3f} & "
            f"{r['S_test_gamma']:.3f}{s_flag} & {r['joint_log_score']:.2f} & {r['crps_spatial']:.4f} \\\\"
        )
    t4.append("\\midrule")
    t4.append("\\multicolumn{8}{l}{\\textit{Target B: Full Undeclustered Catalog Including 2015 Gorkha \\& 2025 Dingri Sequences}} \\\\")
    for mkey, mlbl in [
        ("bayesian_etas", "Bayesian Spatiotemporal ETAS"),
        ("bayesian_stationary_poisson", "Bayesian Stationary Poisson"),
        ("classical_stationary_poisson", "Classical Stationary Poisson"),
    ]:
        r = csep_fl[mkey]
        n_flag = "" if r["N_test_pass"] else "$^{\\dagger}$"
        t4.append(
            f"{mlbl} & {r['n_obs_events']} & {r['forecast_mean_events']:.1f} $[{r['forecast_ci95_events'][0]}, {r['forecast_ci95_events'][1]}]$ & "
            f"({r['N_test_delta1']:.3f}, {r['N_test_delta2']:.3f}){n_flag} & {r['L_test_gamma']:.3f} & "
            f"{r['S_test_gamma']:.3f} & {r['joint_log_score']:.1f} & {r['crps_spatial']:.4f} \\\\"
        )
    loo_note = (
        r"\multicolumn{8}{l}{\footnotesize \textit{In-Sample Cross-Validation:} "
        rf"Hierarchical GR $\mathrm{{ELPD}}_{{\mathrm{{LOO}}}} = {loo['hierarchical_truncated_gr']['elpd_loo']:.1f} \pm {loo['hierarchical_truncated_gr']['se_elpd_loo']:.1f}$ "
        rf"vs.\ Unpooled Baseline ${loo['gamma_poisson_baseline']['elpd_loo']:.1f} \pm {loo['gamma_poisson_baseline']['se_elpd_loo']:.1f}$ "
        rf"($\Delta\mathrm{{ELPD}}_{{\mathrm{{LOO}}}} = {loo['delta_elpd_loo_hier_minus_base']:+.1f} \pm {loo['se_delta_elpd_loo']:.1f}$). "
        r"$^{\dagger}$Rejected at $\alpha=0.05$.} \\"
    )
    t4.extend(["\\midrule", loo_note, "\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table4_csep_loo_validation.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 5: Single-Source Ablations & Methodological Sensitivity Synthesis
    # -------------------------------------------------------------------------
    ab_ktm = p5["uncertainty_ablations"]["Kathmandu"]
    ab_dhg = p5["uncertainty_ablations"]["Dhangadhi"]
    sens = p5["sensitivity_analyses"]
    t5 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Single-source epistemic uncertainty ablations (top) and prior, completeness ($M_c$), declustering, and $M_{\\max}$ sensitivity analyses (bottom) at Kathmandu and Dhangadhi (475-year PGA).}",
        "\\label{tab:ablations_sens}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Ablation / Sensitivity Configuration} & \\textbf{Kathmandu Mean ($g$)} & \\textbf{Kathmandu $\\Delta W_{90}$ / 90\\% CI} & \\textbf{Dhangadhi Mean ($g$)} & \\textbf{Dhangadhi $\\Delta W_{90}$ / 90\\% CI} \\\\",
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Panel A: Single-Source Epistemic Uncertainty Ablations ($\\Delta W_{90}$ = 90\\% CI Width Change)}} \\\\",
    ]
    for akey, albl in [
        ("Full_Joint_Bayesian", "Full Joint Bayesian Ensemble"),
        ("Freeze_Zone_Geometry", "Freeze Zone Geometry ($\\delta\\phi = 0$)"),
        ("Freeze_GMM_Weights", "Freeze GMM Ensemble Weights"),
        ("Freeze_b_Value", "Freeze Gutenberg--Richter $b_z$"),
        ("Freeze_Activity_Rate", "Freeze Activity Rate $\\lambda_z$"),
        ("Freeze_Mc_Coupling", "Freeze $M_c$ Coupling"),
        ("Freeze_Mmax", "Freeze Tectonic $M_{\\max,z}$"),
        ("All_Point_Estimates", "Collapse All Sources to Point Means"),
    ]:
        ak = ab_ktm[akey]
        ad = ab_dhg[akey]
        t5.append(
            f"{albl} & {ak['pga475_mean_curve_g']:.3f} ({ak['mean_shift_pct_475']:+.1f}\\%) & "
            f"{ak['pga475_ci90_width_g']:.3f}$g$ ({ak['ci90_width_change_pct_475']:+.1f}\\%) & "
            f"{ad['pga475_mean_curve_g']:.3f} ({ad['mean_shift_pct_475']:+.1f}\\%) & "
            f"{ad['pga475_ci90_width_g']:.3f}$g$ ({ad['ci90_width_change_pct_475']:+.1f}\\%) \\\\"
        )
    t5.append("\\midrule")
    t5.append("\\multicolumn{5}{l}{\\textit{Panel B: Prior, Completeness ($M_c$), Declustering, and $M_{\\max}$ Bounds Sensitivity}} \\\\")
    for skey, slbl in [
        ("Reference_Hierarchical_GK", "Reference (Bayes $M_c$, GK Decluster)"),
        ("Prior_Diffuse_b_sd0p35", "Diffuse $b$ Prior ($\\sigma_b = 0.35$)"),
        ("Prior_LowThrust_b_0p88", "Thrust-Centered $b$ Prior ($\\mu_b = 0.88$)"),
        ("Mmax_Conservative_minus0p35", "Conservative $M_{\\max}$ ($-0.35$ mag)"),
        ("Mmax_Supercycle_plus0p35", "Supercycle $M_{\\max}$ ($+0.35$ mag)"),
        ("Mc_Fixed_MAXC", "Deterministic $M_c$: MAXC+0.2"),
        ("Mc_Fixed_MBS", "Deterministic $M_c$: MBS"),
        ("Mc_Fixed_Stepp1972", "Deterministic $M_c$: Stepp (1972)"),
        ("Declustering_Reasenberg_1985", "Reasenberg (1985) Declustering"),
        ("Undeclustered_Naive_Poisson", "Undeclustered Naive Poisson"),
    ]:
        sv = sens[skey]
        t5.append(
            f"{slbl} & {sv['Kathmandu']['pga475_mean_g']:.3f} & "
            f"$[{sv['Kathmandu']['pga475_ci90_g'][0]:.3f}, {sv['Kathmandu']['pga475_ci90_g'][1]:.3f}]$ & "
            f"{sv['Dhangadhi']['pga475_mean_g']:.3f} & "
            f"$[{sv['Dhangadhi']['pga475_ci90_g'][0]:.3f}, {sv['Dhangadhi']['pga475_ci90_g'][1]:.3f}]$ \\\\"
        )
    t5.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table5_ablations_sensitivity.tex").write_text("\n".join(t5) + "\n", encoding="utf-8")
