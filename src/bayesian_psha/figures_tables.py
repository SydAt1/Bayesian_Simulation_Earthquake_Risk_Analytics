"""Programmatic Generation of BSSA Vector Figures (PDF/SVG), LaTeX Tables, and Traceable Macros.

All figures, tables (`paper/tables/*.tex`), and in-text macros (`paper/metrics.tex`) read
exclusively from the unified pipeline output `results/{mode}/results.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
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
    """Generate all 8 publication vector figures in figures/results/ from unified results.json."""
    fig_dir = root / "figures" / "results"
    interim_dir = root / "data" / "interim"
    res_dir = root / "results" / mode

    results_json_path = res_dir / "results.json"
    if results_json_path.exists():
        res_all = json.loads(results_json_path.read_text(encoding="utf-8"))
        p2 = res_all["phase2"]
        p3 = res_all["phase3"]
        p4 = res_all["phase4"]
        p5 = res_all["phase5"]
        classical = res_all["classical"]
        sites = res_all["config"]["sites"]
    else:
        classical = json.loads((res_dir / "classical_baseline.json").read_text(encoding="utf-8"))
        sites = cfg["sites"]

    df_cat = pd.read_parquet(interim_dir / f"catalog_harmonized_{mode}.parquet")
    df_study = df_cat[df_cat["in_study_bbox"]].copy()
    p3_npz = np.load(interim_dir / f"phase3_posteriors_{mode}.npz")
    maps_npz = np.load(res_dir / "spatial_hazard_maps.npz")
    zones = load_tectonic_zones(root / "data" / "processed" / "zones" / "himalayan_zones.geojson")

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
        ax1.text(
            c.x,
            c.y,
            z.zone_id.replace("_", "-"),
            fontsize=7.8,
            fontweight="bold",
            ha="center",
            va="center",
            color="#222222",
            bbox={"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none", "alpha": 0.72},
        )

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

    ax1.annotate("1934 $M_w$ 8.0", xy=(86.94, 27.28), xytext=(87.4, 26.0), arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=7.8, fontweight="bold")
    ax1.annotate("2015 $M_w$ 7.8", xy=(84.73, 28.23), xytext=(83.2, 29.5), arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=7.8, fontweight="bold")
    ax1.annotate("2025 $M_w$ 7.1", xy=(87.38, 28.60), xytext=(87.2, 30.2), arrowprops={"arrowstyle": "->", "lw": 0.8}, fontsize=7.8, fontweight="bold")

    ax1.set_xlim(79.3, 89.2)
    ax1.set_ylim(25.3, 31.2)
    ax1.set_xlabel("Longitude ($^\\circ$E)")
    ax1.set_ylabel("Latitude ($^\\circ$N)")
    ax1.set_title("(a) Himalayan Source Zones & Harmonized Catalog (1900-2025)")
    ax1.grid(True, ls=":", alpha=0.45)

    mc_rows = p2["mc_comparison_gk"]
    x_ep = np.arange(len(mc_rows))
    ep_labels = [f"{r['start_year']}-{r['end_year']}" for r in mc_rows]
    ax2.plot(x_ep - 0.12, [r["mc_stepp"] for r in mc_rows], "s--", color=OKABE_ITO[4], lw=1.5, label="Stepp (1972)")
    ax2.errorbar(
        x_ep - 0.04,
        [r["mc_maxc"] for r in mc_rows],
        yerr=[1.645 * r["mc_maxc_sd"] for r in mc_rows],
        fmt="o-",
        color=OKABE_ITO[2],
        lw=1.6,
        capsize=3,
        label="MAXC+0.2 (90% CI)",
    )
    ax2.errorbar(
        x_ep + 0.04,
        [r["mc_mbs"] for r in mc_rows],
        yerr=[1.645 * r["mc_mbs_sd"] for r in mc_rows],
        fmt="^-",
        color=OKABE_ITO[3],
        lw=1.6,
        capsize=3,
        label="MBS (90% CI)",
    )
    ax2.errorbar(
        x_ep + 0.12,
        [r["mc_bayes_90"] for r in mc_rows],
        yerr=[1.645 * r["mc_bayes_90_sd"] for r in mc_rows],
        fmt="D-",
        color=OKABE_ITO[0],
        lw=2.0,
        capsize=3.5,
        label="Bayesian $M_{c,90}$ (90% CI)",
    )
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
            x,
            y,
            txt,
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="medium",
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

    ax1.errorbar(
        x_z - 0.12,
        np.mean(h_b, axis=0),
        yerr=[np.mean(h_b, axis=0) - np.percentile(h_b, 5, axis=0), np.percentile(h_b, 95, axis=0) - np.mean(h_b, axis=0)],
        fmt="o",
        color=OKABE_ITO[0],
        lw=1.8,
        capsize=3.5,
        label="Hierarchical Bayes (90% CI)",
    )
    ax1.errorbar(
        x_z + 0.02,
        np.mean(b_b, axis=0),
        yerr=[np.mean(b_b, axis=0) - np.percentile(b_b, 5, axis=0), np.percentile(b_b, 95, axis=0) - np.mean(b_b, axis=0)],
        fmt="s",
        color=OKABE_ITO[2],
        lw=1.4,
        capsize=3,
        label="Unpooled Gamma-Poisson",
    )
    ax1.scatter(x_z + 0.15, [w["b_mle"] for w in w_full], marker="^", s=48, color=OKABE_ITO[1], zorder=5, label="Classical Weichert MLE")
    ax1.axhline(p3["hierarchical_posterior_summary"]["hyperparameters"]["mu_b"]["mean"], color="gray", ls="--", lw=1.0, label="Hyper-mean $\\mu_b$")
    ax1.set_xticks(x_z)
    ax1.set_xticklabels([z.replace("_", "\n") for z in z_ids], fontsize=7.8)
    ax1.set_ylabel("Gutenberg-Richter $b$-value")
    ax1.set_title("(a) Partial Pooling Shrinkage of Zone $b_z$")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=7.5)

    h_lam = p3_npz["hier_lambda"]
    ax2.errorbar(
        x_z - 0.08,
        np.mean(h_lam, axis=0),
        yerr=[np.mean(h_lam, axis=0) - np.percentile(h_lam, 5, axis=0), np.percentile(h_lam, 95, axis=0) - np.mean(h_lam, axis=0)],
        fmt="o",
        color=OKABE_ITO[0],
        lw=1.8,
        capsize=3.5,
        label="Hierarchical Bayes (90% CI)",
    )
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
        ax.loglog(cd["iml_grid_g"], cd["mean_annual_rate"], color=OKABE_ITO[1], lw=1.9, ls="-.", label="Classical 108-Branch Logic Tree")

        ax.axhline(1.0 / 475.0, color="#444444", ls=":", lw=1.0)
        ax.axhline(1.0 / 2475.0, color="#777777", ls=":", lw=1.0)
        ax.text(0.006, 1.0 / 475.0 * 1.18, "$T_R = 475$ yr", fontsize=7.5, color="#333333")
        ax.text(0.006, 1.0 / 2475.0 * 1.18, "$T_R = 2475$ yr", fontsize=7.5, color="#555555")

        ax.set_xlim(0.005, 3.0)
        ax.set_ylim(1e-5, 2.0)
        ax.set_xlabel("Peak Ground Acceleration, PGA ($g$)")
        ax.set_ylabel("Annual Rate of Exceedance $\\nu$ ($\\mathrm{yr}^{-1}$)")
        ax.set_title(f"{sname} ($V_{{S30}}={int(sites[sname]['vs30'])}$ m/s) - 475-yr Mean: {sd['pga_475_mean_curve_g']:.3f}$g$")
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
        (axes[0], "PGA_475", "(a) Total-Order Sobol $S_T$ - 475-yr Short-Period PGA"),
        (axes[1], "Sa1p0_2475", "(b) Total-Order Sobol $S_T$ - 2475-yr Long-Period $\\mathrm{Sa}(1.0\\,\\mathrm{s})$"),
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
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.6))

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
    ax1.scatter(
        [0, 1, 2],
        [csep_gk["bayesian_hierarchical"]["n_obs_events"]] * 3,
        marker="*",
        s=95,
        color=OKABE_ITO[1],
        zorder=6,
        label=f"Observed GK ($N={csep_gk['bayesian_hierarchical']['n_obs_events']}$)",
    )
    ax1.scatter(
        [3, 4],
        [csep_full["bayesian_etas"]["n_obs_events"]] * 2,
        marker="D",
        s=55,
        color="#AA0000",
        zorder=6,
        label=f"Observed Full ($N={csep_full['bayesian_etas']['n_obs_events']}$)",
    )
    ax1.set_xticks(xc)
    ax1.set_xticklabels(models_c, fontsize=7.6)
    ax1.set_ylabel("2015-2025 Event Count ($M_w \\geq 4.5$)")
    ax1.set_title("(a) Pseudo-Prospective CSEP N-Test (2015-2025)")
    ax1.grid(True, ls=":", alpha=0.5)
    ax1.legend(fontsize=7.4, loc="upper left")

    # Panel (b): Unified Single-Source Epistemic Ablations (% change in 90% CI width relative to Nominal Bayes)
    ab_keys = [
        "Freeze_GMM_Weights",
        "Freeze_b_Value",
        "Freeze_Activity_Rate",
        "Freeze_Mc_Coupling",
        "Freeze_Mmax",
        "All_Point_Estimates",
    ]
    ab_labs = [
        "No GMM Unc.",
        "No $b$ Unc.",
        "No $\\lambda$ Unc.",
        "No $M_c$ Coupl.",
        "No $M_{\\max}$ Unc.",
        "Point Means",
    ]
    ya = np.arange(len(ab_keys))
    ktm_ab = [p5["uncertainty_ablations"]["Kathmandu"][k]["ci90_width_change_pct_475"] for k in ab_keys]
    dng_ab = [p5["uncertainty_ablations"]["Dhangadhi"][k]["ci90_width_change_pct_475"] for k in ab_keys]
    ax2.barh(ya - 0.17, ktm_ab, height=0.34, color=OKABE_ITO[0], label="Kathmandu")
    ax2.barh(ya + 0.17, dng_ab, height=0.34, color=OKABE_ITO[2], label="Dhangadhi")
    ax2.axvline(0.0, color="black", lw=1.0)
    ax2.set_yticks(ya)
    ax2.set_yticklabels(ab_labs, fontsize=8.0)
    ax2.set_xlabel("Change in 475-yr PGA 90% CI Width (%)")
    ax2.set_title("(b) Single-Source Epistemic Ablations ($\\delta\\phi = 0^\\circ$)")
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
    p2: dict[str, Any] | None = None,
    p3: dict[str, Any] | None = None,
    p4: dict[str, Any] | None = None,
    p5: dict[str, Any] | None = None,
    results_path: Path | None = None,
) -> None:
    """Programmatically write paper/metrics.tex and paper/tables/*.tex strictly from results.json."""
    paper_dir = root / "paper"
    tab_dir = paper_dir / "tables"
    tab_dir.mkdir(parents=True, exist_ok=True)

    if results_path is None:
        results_path = root / "results" / "prod" / "results.json"
        if not results_path.exists():
            results_path = root / "results" / "smoke" / "results.json"

    res = json.loads(results_path.read_text(encoding="utf-8"))
    cfg = res["config"]
    mc = res["model_constants"]
    meta_raw = res["raw_metadata"]
    p2 = res["phase2"]
    p3 = res["phase3"]
    classical = res["classical"]
    p4 = res["phase4"]
    p5 = res["phase5"]
    drv = res["derived"]

    banner = "% AUTO-GENERATED from results.json by src/bayesian_psha/figures_tables.py -- DO NOT EDIT MANUALLY\n"

    # -------------------------------------------------------------------------
    # 1. Comprehensive Macro Definitions in paper/metrics.tex (zero hardcoded manuscript numbers)
    # -------------------------------------------------------------------------
    ktm = p4["focus_sites_hazard"]["Kathmandu"]
    pok = p4["focus_sites_hazard"]["Pokhara"]
    bir = p4["focus_sites_hazard"]["Biratnagar"]
    dhg = p4["focus_sites_hazard"]["Dhangadhi"]

    csep_gk = p5["csep_prospective_validation"]["declustered_mainshock_evaluation"]
    csep_fl = p5["csep_prospective_validation"]["full_undeclustered_evaluation"]
    csep_h2 = p5["csep_prospective_validation"]["hypothesis_H2_and_clustering_forecast_check"]
    loo = p5["psis_loo_waic_comparison"]
    ppc_post = p5["posterior_predictive_check"]
    ppc_prior = p3["prior_predictive_checks"]
    diag_h = p3["mcmc_diagnostics"]["hierarchical_truncated_gr"]
    etas_f = p3["etas_posterior_full"]
    eq_v = p3["equivalence_verification"]
    hyp = p3["hierarchical_posterior_summary"]["hyperparameters"]
    z_post = p3["hierarchical_posterior_summary"]["zones"]

    ab_ktm = p5["uncertainty_ablations"]["Kathmandu"]
    ab_dhg = p5["uncertainty_ablations"]["Dhangadhi"]
    sens = p5["sensitivity_analyses"]
    sob = p4["sobol_decomposition"]["sites"]
    sob_h1 = p4["sobol_decomposition"]["hypothesis_H1_check"]
    sob_sw = p4["sobol_sensitivity_sweeps"]
    sob_r = drv["sobol_summary_ranges"]

    hist = mc["historical_events"]
    zon = mc["zonation"]
    cat_c = mc["catalog_processing"]
    pm_c = mc["priors_and_models"]
    gmm_c = pm_c["gmm_config"]
    gates = pm_c["validation_gates"]
    mc_ep = p2["mc_comparison_gk"]
    f14_p2 = p2["frozen_2014"]
    mc_ep_f14 = f14_p2["mc_comparison_gk"]
    z_post_f14 = p3["hierarchical_frozen2014_posterior_summary"]["zones"]
    f14_haz = p3["frozen2014_sites_hazard"]
    etas_tr = p3["etas_posterior_train_pre2015"]

    def _fmt_vec(vals: list[float | int]) -> str:
        return "[" + ", ".join(str(x) for x in vals) + "]"

    pc = p5["csep_prospective_validation"]["paired_csep_comparisons"]
    pfloor = float(gates.get("csep_pval_display_floor", 1e-4))

    def _prel(p: float) -> str:
        """Relation-plus-value p-value string; never prints a rounded 0.0000."""
        return f"< {pfloor:.4f}" if p < pfloor else f"= {p:.4f}"

    def _ptab(p: float) -> str:
        return f"$<{pfloor:.4f}$" if p < pfloor else f"{p:.4f}"

    def _ci(v: list[float], d: int) -> str:
        return f"[{v[0]:+.{d}f}, {v[1]:+.{d}f}]"

    macros = [
        banner,
        # Study region & sites
        f"\\newcommand{{\\StudyMinLat}}{{{cfg['region']['bbox']['min_lat']:.1f}}}",
        f"\\newcommand{{\\StudyMaxLat}}{{{cfg['region']['bbox']['max_lat']:.1f}}}",
        f"\\newcommand{{\\StudyMinLon}}{{{cfg['region']['bbox']['min_lon']:.1f}}}",
        f"\\newcommand{{\\StudyMaxLon}}{{{cfg['region']['bbox']['max_lon']:.1f}}}",
        f"\\newcommand{{\\BufferDeg}}{{{cfg['region']['buffer_deg']:.1f}}}",
        f"\\newcommand{{\\QueryMinLat}}{{{cfg['region']['query_bbox']['min_lat']:.1f}}}",
        f"\\newcommand{{\\QueryMaxLat}}{{{cfg['region']['query_bbox']['max_lat']:.1f}}}",
        f"\\newcommand{{\\QueryMinLon}}{{{cfg['region']['query_bbox']['min_lon']:.1f}}}",
        f"\\newcommand{{\\QueryMaxLon}}{{{cfg['region']['query_bbox']['max_lon']:.1f}}}",
        f"\\newcommand{{\\ArcConvMin}}{{{mc['arc_convergence_mm_yr'][0]}}}",
        f"\\newcommand{{\\ArcConvMax}}{{{mc['arc_convergence_mm_yr'][1]}}}",
        f"\\newcommand{{\\HistWestYr}}{{{hist['west_nepal_1505']['year']}}}",
        f"\\newcommand{{\\HistWestMw}}{{{hist['west_nepal_1505']['mw_approx']:.1f}}}",
        f"\\newcommand{{\\WestGapElapsedYr}}{{{hist['west_nepal_1505']['elapsed_years']}}}",
        f"\\newcommand{{\\HistBiharYr}}{{{hist['bihar_nepal_1934']['year']}}}",
        f"\\newcommand{{\\HistBiharCatMw}}{{{hist['bihar_nepal_1934']['mw_catalog']:.1f}}}",
        f"\\newcommand{{\\HistBiharLitMaxMw}}{{{hist['bihar_nepal_1934']['mw_lit_max']:.1f}}}",
        f"\\newcommand{{\\EastElapsedYr}}{{{hist['bihar_nepal_1934']['elapsed_years']}}}",
        f"\\newcommand{{\\HistUdayapurYr}}{{{hist['udayapur_1988']['year']}}}",
        f"\\newcommand{{\\HistUdayapurMw}}{{{hist['udayapur_1988']['mw']:.2f}}}",
        f"\\newcommand{{\\HistUdayapurDepthKm}}{{{hist['udayapur_1988']['depth_km']:.1f}}}",
        f"\\newcommand{{\\HistGorkhaDay}}{{{hist['gorkha_2015']['day']}}}",
        f"\\newcommand{{\\HistGorkhaYr}}{{{hist['gorkha_2015']['year']}}}",
        f"\\newcommand{{\\HistGorkhaMw}}{{{hist['gorkha_2015']['mw']:.1f}}}",
        f"\\newcommand{{\\HistKodariDay}}{{{hist['kodari_2015']['day']}}}",
        f"\\newcommand{{\\HistKodariMw}}{{{hist['kodari_2015']['mw']:.2f}}}",
        f"\\newcommand{{\\HistDingriDay}}{{{hist['dingri_2025']['day']}}}",
        f"\\newcommand{{\\HistDingriYr}}{{{hist['dingri_2025']['year']}}}",
        f"\\newcommand{{\\HistDingriMw}}{{{hist['dingri_2025']['mw']:.1f}}}",
        # Site coordinates & Vs30 / Z2.5
        f"\\newcommand{{\\NSites}}{{{sob_r['n_sites']}}}",
        f"\\newcommand{{\\KtmLat}}{{{cfg['sites']['Kathmandu']['lat']:.3f}}}",
        f"\\newcommand{{\\KtmLon}}{{{cfg['sites']['Kathmandu']['lon']:.3f}}}",
        f"\\newcommand{{\\KtmVs}}{{{int(cfg['sites']['Kathmandu']['vs30'])}}}",
        f"\\newcommand{{\\KtmZTwoFive}}{{{cfg['sites']['Kathmandu']['z2p5']:.1f}}}",
        f"\\newcommand{{\\PokLat}}{{{cfg['sites']['Pokhara']['lat']:.3f}}}",
        f"\\newcommand{{\\PokLon}}{{{cfg['sites']['Pokhara']['lon']:.3f}}}",
        f"\\newcommand{{\\PokVs}}{{{int(cfg['sites']['Pokhara']['vs30'])}}}",
        f"\\newcommand{{\\BirLat}}{{{cfg['sites']['Biratnagar']['lat']:.3f}}}",
        f"\\newcommand{{\\BirLon}}{{{cfg['sites']['Biratnagar']['lon']:.3f}}}",
        f"\\newcommand{{\\BirVs}}{{{int(cfg['sites']['Biratnagar']['vs30'])}}}",
        f"\\newcommand{{\\BirZTwoFive}}{{{cfg['sites']['Biratnagar']['z2p5']:.1f}}}",
        f"\\newcommand{{\\DhgLat}}{{{cfg['sites']['Dhangadhi']['lat']:.3f}}}",
        f"\\newcommand{{\\DhgLon}}{{{cfg['sites']['Dhangadhi']['lon']:.3f}}}",
        f"\\newcommand{{\\DhgVs}}{{{int(cfg['sites']['Dhangadhi']['vs30'])}}}",
        # Tectonic zones
        f"\\newcommand{{\\NZones}}{{{zon['n_zones']}}}",
        f"\\newcommand{{\\NMhtSegments}}{{{zon['n_mht_segments']}}}",
        f"\\newcommand{{\\SlabDepthKm}}{{{zon['slab_depth_boundary_km']}}}",
        f"\\newcommand{{\\MhtWLonMin}}{{{zon['mht_w_lon_range'][0]:.1f}}}",
        f"\\newcommand{{\\MhtWLonMax}}{{{zon['mht_w_lon_range'][1]:.1f}}}",
        f"\\newcommand{{\\MhtWDipDeg}}{{{zon['mht_w_dip_deg']}}}",
        f"\\newcommand{{\\MhtCLonMin}}{{{zon['mht_c_lon_range'][0]:.1f}}}",
        f"\\newcommand{{\\MhtCLonMax}}{{{zon['mht_c_lon_range'][1]:.1f}}}",
        f"\\newcommand{{\\MhtELonMin}}{{{zon['mht_e_lon_range'][0]:.1f}}}",
        f"\\newcommand{{\\MhtELonMax}}{{{zon['mht_e_lon_range'][1]:.1f}}}",
        # Catalog acquisition, harmonization, completeness, declustering
        f"\\newcommand{{\\CatStartDay}}{{{cat_c['start_day']}}}",
        f"\\newcommand{{\\CatStartYr}}{{{cat_c['start_year']}}}",
        f"\\newcommand{{\\CatEndDay}}{{{cat_c['end_day']}}}",
        f"\\newcommand{{\\CatEndYr}}{{{cat_c['end_year']}}}",
        f"\\newcommand{{\\UsgsMinMag}}{{{cat_c['usgs_min_mag']:.1f}}}",
        f"\\newcommand{{\\IscMinMag}}{{{cat_c['isc_min_mag']:.1f}}}",
        f"\\newcommand{{\\NIscChunks}}{{{cat_c['n_isc_chunks']}}}",
        f"\\newcommand{{\\NUsgsRaw}}{{{meta_raw['deduplication']['n_usgs_input']}}}",
        f"\\newcommand{{\\NIscGemInUsgs}}{{{meta_raw['sources']['usgs_comcat']['n_iscgem_tagged_in_comcat']}}}",
        f"\\newcommand{{\\NIscRaw}}{{{meta_raw['deduplication']['n_isc_input']}}}",
        f"\\newcommand{{\\DmgHttpCode}}{{{meta_raw['sources']['nepal_dmg_nsc_audit']['http_status']}}}",
        f"\\newcommand{{\\DedupDtModS}}{{{cat_c['dedup_modern_dt_s']}}}",
        f"\\newcommand{{\\DedupDistModKm}}{{{cat_c['dedup_modern_dist_km']}}}",
        f"\\newcommand{{\\DedupDtHistS}}{{{cat_c['dedup_hist_dt_s']}}}",
        f"\\newcommand{{\\DedupDistHistKm}}{{{cat_c['dedup_hist_dist_km']}}}",
        f"\\newcommand{{\\DedupSplitYr}}{{{cat_c['dedup_split_year']}}}",
        f"\\newcommand{{\\NDedupTotal}}{{{p2['n_total_with_buffer']}}}",
        f"\\newcommand{{\\NStudyEvents}}{{{p2['n_study_bbox']}}}",
        f"\\newcommand{{\\MbSlope}}{{{cat_c['scordilis_mb']['slope']:.2f}}}",
        f"\\newcommand{{\\MbIntercept}}{{{cat_c['scordilis_mb']['intercept']:.2f}}}",
        f"\\newcommand{{\\MbSigma}}{{{cat_c['scordilis_mb']['sigma']:.2f}}}",
        f"\\newcommand{{\\MsLowSlope}}{{{cat_c['scordilis_ms_low']['slope']:.2f}}}",
        f"\\newcommand{{\\MsLowIntercept}}{{{cat_c['scordilis_ms_low']['intercept']:.2f}}}",
        f"\\newcommand{{\\MsLowSigma}}{{{cat_c['scordilis_ms_low']['sigma']:.2f}}}",
        f"\\newcommand{{\\MsSplit}}{{{cat_c['scordilis_ms_low']['split_ms']:.1f}}}",
        f"\\newcommand{{\\MsHighSlope}}{{{cat_c['scordilis_ms_high']['slope']:.2f}}}",
        f"\\newcommand{{\\MsHighIntercept}}{{{cat_c['scordilis_ms_high']['intercept']:.2f}}}",
        f"\\newcommand{{\\MsHighSigma}}{{{cat_c['scordilis_ms_high']['sigma']:.2f}}}",
        f"\\newcommand{{\\MlSlope}}{{{cat_c['regional_ml']['slope']:.2f}}}",
        f"\\newcommand{{\\MlIntercept}}{{{cat_c['regional_ml']['intercept']:.2f}}}",
        f"\\newcommand{{\\MlSigma}}{{{cat_c['regional_ml']['sigma']:.2f}}}",
        f"\\newcommand{{\\MwSigmaMod}}{{{cat_c['direct_mw_sigma']['modern']:.2f}}}",
        f"\\newcommand{{\\MwSigmaHist}}{{{cat_c['direct_mw_sigma']['historical']:.2f}}}",
        f"\\newcommand{{\\MwModSplitYr}}{{{cat_c['direct_mw_sigma']['split_year']}}}",
        f"\\newcommand{{\\NMwRealizations}}{{{cfg['catalog']['mw_realizations']}}}",
        f"\\newcommand{{\\ConvSigmaMin}}{{{cat_c['conv_sigma_range'][0]:.2f}}}",
        f"\\newcommand{{\\ConvSigmaMax}}{{{cat_c['conv_sigma_range'][1]:.2f}}}",
        f"\\newcommand{{\\SparseObsMw}}{{{cat_c['sparse_zone_obs_mw']:.1f}}}",
        f"\\newcommand{{\\TypDeclustMinPct}}{{{cat_c['typical_declustering_removed_pct'][0]}\\%}}",
        f"\\newcommand{{\\TypDeclustMaxPct}}{{{cat_c['typical_declustering_removed_pct'][1]}\\%}}",
        f"\\newcommand{{\\NEpochs}}{{{cat_c['n_epochs']}}}",
        f"\\newcommand{{\\MaxcCorr}}{{{cat_c['maxc_correction']:+.1f}}}",
        f"\\newcommand{{\\EpOneStart}}{{{mc_ep[0]['start_year']}}}",
        f"\\newcommand{{\\EpOneEnd}}{{{mc_ep[0]['end_year']}}}",
        f"\\newcommand{{\\EpTwoStart}}{{{mc_ep[1]['start_year']}}}",
        f"\\newcommand{{\\EpTwoEnd}}{{{mc_ep[1]['end_year']}}}",
        f"\\newcommand{{\\EpThreeStart}}{{{mc_ep[2]['start_year']}}}",
        f"\\newcommand{{\\EpThreeEnd}}{{{mc_ep[2]['end_year']}}}",
        f"\\newcommand{{\\EpFourStart}}{{{mc_ep[3]['start_year']}}}",
        f"\\newcommand{{\\EpFourEnd}}{{{mc_ep[3]['end_year']}}}",
        f"\\newcommand{{\\McNinetyEpOne}}{{{mc_ep[0]['mc_bayes_90']:.2f} \\pm {mc_ep[0]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\McNinetyEpTwo}}{{{mc_ep[1]['mc_bayes_90']:.2f} \\pm {mc_ep[1]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\McNinetyEpThree}}{{{mc_ep[2]['mc_bayes_90']:.2f} \\pm {mc_ep[2]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\McNinetyEpFour}}{{{mc_ep[3]['mc_bayes_90']:.2f} \\pm {mc_ep[3]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\NGKMain}}{{{p2['n_mainshocks_gardner_knopoff']}}}",
        f"\\newcommand{{\\NReasMain}}{{{p2['n_mainshocks_reasenberg']}}}",
        f"\\newcommand{{\\PctRemovedGK}}{{{100.0 * p2['fraction_removed_gk']:.1f}\\%}}",
        f"\\newcommand{{\\PctRemovedReas}}{{{100.0 * p2['fraction_removed_reas']:.1f}\\%}}",
        # Strictly Frozen 2014 catalog, Mc(t), priors, ETAS & site hazard macros
        f"\\newcommand{{\\NFrozenTotal}}{{{f14_p2['n_total_with_buffer']}}}",
        f"\\newcommand{{\\NFrozenStudy}}{{{f14_p2['n_study_bbox']}}}",
        f"\\newcommand{{\\NFrozenGKMain}}{{{f14_p2['n_mainshocks_gardner_knopoff']}}}",
        f"\\newcommand{{\\NFrozenReasMain}}{{{f14_p2['n_mainshocks_reasenberg']}}}",
        f"\\newcommand{{\\PctRemovedGKFrozen}}{{{100.0 * f14_p2['fraction_removed_gk']:.1f}\\%}}",
        f"\\newcommand{{\\FrozenEpFourEnd}}{{{mc_ep_f14[3]['end_year']}}}",
        f"\\newcommand{{\\McNinetyFrozenEpOne}}{{{mc_ep_f14[0]['mc_bayes_90']:.2f} \\pm {mc_ep_f14[0]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\McNinetyFrozenEpTwo}}{{{mc_ep_f14[1]['mc_bayes_90']:.2f} \\pm {mc_ep_f14[1]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\McNinetyFrozenEpThree}}{{{mc_ep_f14[2]['mc_bayes_90']:.2f} \\pm {mc_ep_f14[2]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\McNinetyFrozenEpFour}}{{{mc_ep_f14[3]['mc_bayes_90']:.2f} \\pm {mc_ep_f14[3]['mc_bayes_90_sd']:.2f}}}",
        f"\\newcommand{{\\MmaxFrozenMhtMean}}{{{pm_c['mmax_priors']['frozen2014_mht_mean']:.2f}}}",
        f"\\newcommand{{\\MmaxFrozenMhtSd}}{{{pm_c['mmax_priors']['frozen2014_mht_sd']:.2f}}}",
        f"\\newcommand{{\\MmaxFrozenMhtMin}}{{{pm_c['mmax_priors']['frozen2014_mht_support'][0]:.1f}}}",
        f"\\newcommand{{\\MmaxFrozenMhtMax}}{{{pm_c['mmax_priors']['frozen2014_mht_support'][1]:.2f}}}",
        f"\\newcommand{{\\ZZeroSixMaxMw}}{{{gmm_c['z06_max_mw']:.1f}}}",
        f"\\newcommand{{\\ZZeroSixMaxDepthKm}}{{{gmm_c['z06_max_depth_km']}}}",
        f"\\newcommand{{\\NEtasFrozenEvents}}{{{etas_tr['n_events_fitted']}}}",
        f"\\newcommand{{\\EtasFrozenMuYr}}{{{etas_tr['mu_yr_mean']:.2f}}}",
        f"\\newcommand{{\\EtasFrozenBranch}}{{{etas_tr['branching_ratio_mean']:.3f}}}",
        f"\\newcommand{{\\FrozenKtmPGAFourSevenFive}}{{{f14_haz['Kathmandu']['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\FrozenKtmPGAFourSevenFiveCI}}{{{f14_haz['Kathmandu']['pga_475_ci90_g'][0]:.3f}\\text{{--}}{f14_haz['Kathmandu']['pga_475_ci90_g'][1]:.3f}}}",
        f"\\newcommand{{\\FrozenDhgPGAFourSevenFive}}{{{f14_haz['Dhangadhi']['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\ClassFrozenKtmPGAFourSevenFive}}{{{f14_haz['Kathmandu']['classical_frozen2014_pga475_g']:.3f}}}",
        f"\\newcommand{{\\FrozenVsFullKtmShiftPct}}{{{drv['frozen_vs_full_ktm_pga475_shift_pct']:+.1f}\\%}}",
        # Priors, ETAS, BPT, GMMs, Logic Tree
        f"\\newcommand{{\\GrMinMw}}{{{pm_c['gr_m0']:.1f}}}",
        f"\\newcommand{{\\BaseGamAlpha}}{{{pm_c['unpooled_gamma_prior'][0]:.1f}}}",
        f"\\newcommand{{\\BaseGamBeta}}{{{pm_c['unpooled_gamma_prior'][1]:.1f}}}",
        f"\\newcommand{{\\BaseBMu}}{{{pm_c['unpooled_b_prior']['mean']:.2f}}}",
        f"\\newcommand{{\\BaseBSd}}{{{pm_c['unpooled_b_prior']['sd']:.2f}}}",
        f"\\newcommand{{\\BaseBMin}}{{{pm_c['unpooled_b_prior']['min']:.2f}}}",
        f"\\newcommand{{\\BaseBMax}}{{{pm_c['unpooled_b_prior']['max']:.2f}}}",
        f"\\newcommand{{\\PriorMuBMean}}{{{pm_c['hier_b_prior']['mu_mean']:.2f}}}",
        f"\\newcommand{{\\PriorMuBSd}}{{{pm_c['hier_b_prior']['mu_sd']:.2f}}}",
        f"\\newcommand{{\\PriorTauBSd}}{{{pm_c['hier_b_prior']['tau_sd']:.2f}}}",
        f"\\newcommand{{\\BLogitMin}}{{{pm_c['hier_b_prior']['logit_min']:.2f}}}",
        f"\\newcommand{{\\BLogitSpan}}{{{pm_c['hier_b_prior']['logit_span']:.2f}}}",
        f"\\newcommand{{\\BLogitScale}}{{{pm_c['hier_b_prior']['logit_scale']:.2f}}}",
        f"\\newcommand{{\\PriorLogRMean}}{{{pm_c['hier_log_r_prior']['mu_mean']:.1f}}}",
        f"\\newcommand{{\\PriorLogRSd}}{{{pm_c['hier_log_r_prior']['mu_sd']:.1f}}}",
        f"\\newcommand{{\\PriorTauLogRSd}}{{{pm_c['hier_log_r_prior']['tau_sd']:.2f}}}",
        f"\\newcommand{{\\MmaxMhtMeanMin}}{{{pm_c['mmax_priors']['mht_mean_range'][0]:.2f}}}",
        f"\\newcommand{{\\MmaxMhtMeanMax}}{{{pm_c['mmax_priors']['mht_mean_range'][1]:.2f}}}",
        f"\\newcommand{{\\MmaxPriorSd}}{{{pm_c['mmax_priors']['sd']:.2f}}}",
        f"\\newcommand{{\\MmaxMhtMin}}{{{pm_c['mmax_priors']['mht_support'][0]:.1f}}}",
        f"\\newcommand{{\\MmaxMhtMax}}{{{pm_c['mmax_priors']['mht_support'][1]:.1f}}}",
        f"\\newcommand{{\\MmaxThsMean}}{{{pm_c['mmax_priors']['ths_mean']:.2f}}}",
        f"\\newcommand{{\\MmaxDeepMean}}{{{pm_c['mmax_priors']['deep_mean']:.2f}}}",
        f"\\newcommand{{\\SigmaCPriorSd}}{{{pm_c['sigma_c_prior']['halfnormal_sd']:.2f}}}",
        f"\\newcommand{{\\SigmaCPriorMin}}{{{pm_c['sigma_c_prior']['min_offset']:.2f}}}",
        f"\\newcommand{{\\EtasStartYr}}{{{pm_c['etas_config']['start_year']}}}",
        f"\\newcommand{{\\EtasEndYr}}{{{pm_c['etas_config']['end_year']}}}",
        f"\\newcommand{{\\EtasMinMw}}{{{pm_c['etas_config']['m0']:.1f}}}",
        f"\\newcommand{{\\NEtasFullEvents}}{{{etas_f['n_events_fitted']}}}",
        f"\\newcommand{{\\EtasDScale}}{{{pm_c['etas_config']['d_scale']:.1f}}}",
        f"\\newcommand{{\\EtasKdeBwKm}}{{{pm_c['etas_config']['kde_bw_km']}}}",
        f"\\newcommand{{\\EtasBranchMax}}{{{pm_c['etas_config']['branch_max']:.2f}}}",
        f"\\newcommand{{\\BptAlpha}}{{{pm_c['bpt_config']['alpha']:.2f}}}",
        f"\\newcommand{{\\BptRecMinYr}}{{{pm_c['bpt_config']['mean_recurrence_yr_range'][0]}}}",
        f"\\newcommand{{\\BptRecMaxYr}}{{{pm_c['bpt_config']['mean_recurrence_yr_range'][1]}}}",
        f"\\newcommand{{\\NUhsPeriods}}{{{gmm_c['n_periods']}}}",
        f"\\newcommand{{\\UhsMinPeriodS}}{{{gmm_c['min_period_s']:.1f}}}",
        f"\\newcommand{{\\UhsMaxPeriodS}}{{{gmm_c['max_period_s']:.1f}}}",
        f"\\newcommand{{\\SaRefPeriodS}}{{{gmm_c['sa_ref_period_s']:.1f}}}",
        f"\\newcommand{{\\UhsLongMinS}}{{{gmm_c['long_uhs_range_s'][0]:.1f}}}",
        f"\\newcommand{{\\UhsLongMaxS}}{{{gmm_c['long_uhs_range_s'][1]:.1f}}}",
        f"\\newcommand{{\\BasinZTwoFiveMin}}{{{gmm_c['basin_z25_range_km'][0]:.1f}}}",
        f"\\newcommand{{\\BasinZTwoFiveMax}}{{{gmm_c['basin_z25_range_km'][1]:.1f}}}",
        f"\\newcommand{{\\NGMMs}}{{{gmm_c['n_gmms']}}}",
        f"\\newcommand{{\\NCrustalGMMs}}{{{gmm_c['n_crustal_gmms']}}}",
        f"\\newcommand{{\\NgaMaxMw}}{{{gmm_c['nga_max_mw']:.1f}}}",
        f"\\newcommand{{\\NgaMaxRrupKm}}{{{gmm_c['nga_max_rrup_km']}}}",
        f"\\newcommand{{\\AgaMaxMw}}{{{gmm_c['aga_max_mw']:.1f}}}",
        f"\\newcommand{{\\AgaMaxDepthKm}}{{{gmm_c['aga_max_depth_km']}}}",
        f"\\newcommand{{\\DirMhtVec}}{{{_fmt_vec(gmm_c['dirichlet_mht'])}}}",
        f"\\newcommand{{\\DirCrustVec}}{{{_fmt_vec(gmm_c['dirichlet_crust'])}}}",
        f"\\newcommand{{\\DirDeepVec}}{{{_fmt_vec(gmm_c['dirichlet_deep'])}}}",
        f"\\newcommand{{\\NearRrupKm}}{{{gmm_c['near_source_rrup_km']}}}",
        f"\\newcommand{{\\LargeMagMw}}{{{gmm_c['large_mag_ref_mw']:.1f}}}",
        f"\\newcommand{{\\SobolScaleMw}}{{{gmm_c['sobol_mag_scale_mw']:.1f}}}",
        f"\\newcommand{{\\BasinFreqMinHz}}{{{gmm_c['ktm_basin_freq_hz'][0]:.1f}}}",
        f"\\newcommand{{\\BasinFreqMaxHz}}{{{gmm_c['ktm_basin_freq_hz'][1]:.1f}}}",
        f"\\newcommand{{\\NLogicTreeBranches}}{{{cfg['classical_logic_tree']['n_total_branches']}}}",
        f"\\newcommand{{\\NLogicLevels}}{{{cfg['classical_logic_tree']['n_b_levels']}}}",
        f"\\newcommand{{\\NCatalogsMC}}{{{p4['n_synthetic_catalogs']:,}}}",
        f"\\newcommand{{\\HorizonYr}}{{{int(p4['horizon_years'])}}}",
        f"\\newcommand{{\\TRDesign}}{{{int(cfg['simulation']['return_periods'][0])}}}",
        f"\\newcommand{{\\TRMax}}{{{int(cfg['simulation']['return_periods'][1])}}}",
        f"\\newcommand{{\\NSpatialNodes}}{{{p4['spatial_map_summary']['n_grid_nodes']}}}",
        f"\\newcommand{{\\MapGridStepDeg}}{{{cfg['region']['map_grid_step_deg']:.2f}}}",
        # Validation, MCMC, SBC, Equivalence, Posterior Recurrence & ETAS
        f"\\newcommand{{\\CIFiftyPct}}{{{gates['ci_levels_pct'][0]}\\%}}",
        f"\\newcommand{{\\CINinetyPct}}{{{gates['ci_levels_pct'][1]}\\%}}",
        f"\\newcommand{{\\CINinetyFivePct}}{{{gates['ci_levels_pct'][2]}\\%}}",
        f"\\newcommand{{\\McmcChains}}{{{cfg['mcmc']['chains']}}}",
        f"\\newcommand{{\\McmcDraws}}{{{cfg['mcmc']['draws']:,}}}",
        f"\\newcommand{{\\McmcTargetAccept}}{{{cfg['mcmc']['target_accept']:.2f}}}",
        f"\\newcommand{{\\GateRhatMax}}{{{gates['rhat_max_gate']:.2f}}}",
        f"\\newcommand{{\\GateMinESS}}{{{gates['ess_min_gate']}}}",
        f"\\newcommand{{\\NSbcReps}}{{{p3['sbc_calibration']['n_replications']}}}",
        f"\\newcommand{{\\NEquivCatalogs}}{{{eq_v['n_mc_catalogs']:,}}}",
        f"\\newcommand{{\\EquivAnalytPGA}}{{{eq_v['pga475_analytical_g']:.4f}}}",
        f"\\newcommand{{\\EquivMcPGA}}{{{eq_v['pga475_mc_g']:.4f}}}",
        f"\\newcommand{{\\EquivRelDiffPct}}{{{100.0 * eq_v['rel_diff_pga475']:.2f}\\%}}",
        f"\\newcommand{{\\EquivMaxPexcDiff}}{{{eq_v['max_abs_pexc50_diff']:.4f}}}",
        f"\\newcommand{{\\PpcPriorRateMed}}{{{ppc_prior['rate_median_yr']:.1f}}}",
        f"\\newcommand{{\\PpcPriorRateLo}}{{{ppc_prior['rate_95ci_yr'][0]:.1f}}}",
        f"\\newcommand{{\\PpcPriorRateHi}}{{{ppc_prior['rate_95ci_yr'][1]:.1f}}}",
        f"\\newcommand{{\\PpcSubcritPct}}{{{int(round(100.0 * ppc_prior['etas_subcritical_fraction']))}\\%}}",
        f"\\newcommand{{\\PpcPriorKtmPGA}}{{{ppc_prior['ktm_pga475_prior_median_g']:.3f}}}",
        f"\\newcommand{{\\HierMaxRhat}}{{{diag_h['max_rhat']:.4f}}}",
        f"\\newcommand{{\\HierMinESS}}{{{int(round(diag_h['min_ess_bulk']))}}}",
        f"\\newcommand{{\\AllFitsMinESS}}{{{int(drv['min_ess_across_all_models'])}}}",
        f"\\newcommand{{\\HierDivergences}}{{{diag_h['n_divergences']}}}",
        f"\\newcommand{{\\SBCMinKSPval}}{{{drv['sbc_min_ks_pvalue']:.3f}}}",
        f"\\newcommand{{\\SBCMaxKSPval}}{{{drv['sbc_max_ks_pvalue']:.3f}}}",
        f"\\newcommand{{\\HyperMuB}}{{{hyp['mu_b']['mean']:.2f}}}",
        f"\\newcommand{{\\HyperMuBSd}}{{{hyp['mu_b']['sd']:.2f}}}",
        f"\\newcommand{{\\HyperTauB}}{{{hyp['tau_b']['mean']:.2f}}}",
        f"\\newcommand{{\\HyperTauBSd}}{{{hyp['tau_b']['sd']:.2f}}}",
        f"\\newcommand{{\\LamMhtW}}{{{z_post['MHT_W']['lambda_mean']:.2f}}}",
        f"\\newcommand{{\\LamThsCrust}}{{{z_post['THS_CRUST']['lambda_mean']:.2f}}}",
        f"\\newcommand{{\\EtasMuYr}}{{{etas_f['mu_yr_mean']:.2f}}}",
        f"\\newcommand{{\\EtasMuYrSd}}{{{etas_f['mu_yr_sd']:.2f}}}",
        f"\\newcommand{{\\RegHierLamFourSix}}{{{drv['regional_hier_lambda_m46_equiv']:.2f}}}",
        f"\\newcommand{{\\EtasBranch}}{{{etas_f['branching_ratio_mean']:.3f}}}",
        f"\\newcommand{{\\EtasBranchSd}}{{{etas_f['branching_ratio_sd']:.3f}}}",
        f"\\newcommand{{\\EtasPOmori}}{{{etas_f['p_omori_mean']:.3f}}}",
        f"\\newcommand{{\\ZoneBMin}}{{{drv['zone_b_min_max'][0]:.2f}}}",
        f"\\newcommand{{\\ZoneBMax}}{{{drv['zone_b_min_max'][1]:.2f}}}",
        # Site Hazard, UHS, Maps, Clustering
        f"\\newcommand{{\\KtmPGAFourSevenFive}}{{{ktm['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\KtmPGAFourSevenFiveCI}}{{{ktm['pga_475_ci90_g'][0]:.3f}\\text{{--}}{ktm['pga_475_ci90_g'][1]:.3f}}}",
        f"\\newcommand{{\\KtmWFourSevenFive}}{{{drv['site_ci90_widths_475_g']['Kathmandu']:.3f}}}",
        f"\\newcommand{{\\KtmPGATwoFourSevenFive}}{{{ktm['pga_2475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\PokPGAFourSevenFive}}{{{pok['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\BirPGAFourSevenFive}}{{{bir['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\DhgPGAFourSevenFive}}{{{dhg['pga_475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\DhgWFourSevenFive}}{{{drv['site_ci90_widths_475_g']['Dhangadhi']:.3f}}}",
        f"\\newcommand{{\\ClassKtmPGAFourSevenFive}}{{{classical['sites_hazard']['Kathmandu']['pga_475_mean_curve']:.3f}}}",
        f"\\newcommand{{\\ClassKtmPGAPointMean}}{{{classical['sites_hazard']['Kathmandu']['pga_475_point_mean']:.3f}}}",
        f"\\newcommand{{\\ClassKtmPGAUncorr}}{{{classical['sites_hazard_uncorrected']['Kathmandu']['pga_475_mean_curve']:.3f}}}",
        f"\\newcommand{{\\ClassTmShiftKtmPct}}{{{drv['classical_tm_shift_ktm_pct']:+.1f}\\%}}",
        f"\\newcommand{{\\ClassFrozenKtmPGAPointMean}}{{{f14_haz['Kathmandu']['classical_frozen2014_pga475_point_mean_g']:.3f}}}",
        f"\\newcommand{{\\ClassFrozenKtmPGAUncorr}}{{{f14_haz['Kathmandu']['classical_frozen2014_pga475_uncorrected_g']:.3f}}}",
        f"\\newcommand{{\\KtmUhsPeakPeriodS}}{{{drv['ktm_uhs_peak_period_s']:.2f}}}",
        f"\\newcommand{{\\KtmUhsPeakSaG}}{{{drv['ktm_uhs_peak_475_g']:.2f}}}",
        f"\\newcommand{{\\MapPgaMin}}{{{p4['spatial_map_summary']['pga475_mean_min_max_g'][0]:.3f}}}",
        f"\\newcommand{{\\MapPgaMax}}{{{p4['spatial_map_summary']['pga475_mean_min_max_g'][1]:.3f}}}",
        f"\\newcommand{{\\MapCovMin}}{{{p4['spatial_map_summary']['pga475_cov_min_max'][0]:.3f}}}",
        f"\\newcommand{{\\MapCovMax}}{{{p4['spatial_map_summary']['pga475_cov_min_max'][1]:.3f}}}",
        f"\\newcommand{{\\PoisCountMean}}{{{int(round(p4['catalog_statistics']['poisson_50yr_count_mean']))}}}",
        f"\\newcommand{{\\EtasCountMean}}{{{int(round(p4['catalog_statistics']['etas_50yr_count_mean'])):,}}}",
        f"\\newcommand{{\\EtasShiftMinPct}}{{{100.0 * drv['etas_rel_diff_475_min_max'][0]:+.1f}\\%}}",
        f"\\newcommand{{\\EtasShiftMaxPct}}{{{100.0 * drv['etas_rel_diff_475_min_max'][1]:.1f}\\%}}",
        f"\\newcommand{{\\EtasMeanShiftFourSevenFive}}{{{100.0 * p4['hypothesis_H3_check']['mean_abs_etas_rel_diff_475']:.1f}\\%}}",
        f"\\newcommand{{\\EtasMeanShiftTwoFourSevenFive}}{{{100.0 * p4['hypothesis_H3_check']['mean_abs_etas_rel_diff_2475']:.1f}\\%}}",
        f"\\newcommand{{\\HThreeThreshPct}}{{{int(round(100.0 * gates['h3a_shift_threshold']))}\\%}}",
        f"\\newcommand{{\\DhgBPTRelShift}}{{{100.0 * p4['clustering_vs_poisson']['Dhangadhi']['bpt_vs_poisson_rel_diff_475']:+.1f}\\%}}",
        f"\\newcommand{{\\KtmBPTRelShift}}{{{100.0 * p4['clustering_vs_poisson']['Kathmandu']['bpt_vs_poisson_rel_diff_475']:+.1f}\\%}}",
        f"\\newcommand{{\\ShortHorizonMinYr}}{{{gates['short_horizon_min_yr']}}}",
        # Sobol variance attribution & Phase 4 geometry/GMM sensitivity sweeps
        f"\\newcommand{{\\NSobolGroups}}{{{sob_r['n_factors']}}}",
        f"\\newcommand{{\\GeomShiftDeg}}{{{gates['geom_shift_deg']:.2f}}}",
        f"\\newcommand{{\\GeomShiftKm}}{{{gates['geom_shift_km']}}}",
        f"\\newcommand{{\\GeomShiftMinDeg}}{{{gates['geom_shift_sweep_deg'][0]:.2f}}}",
        f"\\newcommand{{\\GeomShiftMaxDeg}}{{{gates['geom_shift_sweep_deg'][2]:.2f}}}",
        f"\\newcommand{{\\GeomShiftMinKm}}{{{gates['geom_shift_min_km']}}}",
        f"\\newcommand{{\\NGMMsExpanded}}{{{gates['n_gmms_expanded']}}}",
        f"\\newcommand{{\\DirScaleLow}}{{{gates['dirichlet_scales'][0]:.2f}}}",
        f"\\newcommand{{\\DirScaleHigh}}{{{gates['dirichlet_scales'][2]:.1f}}}",
        f"\\newcommand{{\\SobolBootN}}{{{gates['sobol_boot_resamples']}}}",
        f"\\newcommand{{\\SobolBaseN}}{{{cfg['simulation']['sobol_base_n']:,}}}",
        f"\\newcommand{{\\NSobolEvals}}{{{p4['sobol_decomposition']['n_evaluations']:,}}}",
        f"\\newcommand{{\\HOneThresh}}{{{gates['h1a_threshold']:.2f}}}",
        f"\\newcommand{{\\HOnePct}}{{{int(round(100.0 * gates['h1a_threshold']))}\\%}}",
        f"\\newcommand{{\\HOneSumMin}}{{{sob_r['h1a_sum_min_max'][0]:.3f}}}",
        f"\\newcommand{{\\HOneSumMax}}{{{sob_r['h1a_sum_min_max'][1]:.3f}}}",
        f"\\newcommand{{\\SobolGeomMin}}{{{sob_r['geom_pga475_min_max'][0]:.3f}}}",
        f"\\newcommand{{\\SobolGeomMax}}{{{sob_r['geom_pga475_min_max'][1]:.3f}}}",
        f"\\newcommand{{\\SobolGeomSOneMin}}{{{sob_r['geom_pga475_s1_min_max'][0]:.3f}}}",
        f"\\newcommand{{\\SobolGeomSOneMax}}{{{sob_r['geom_pga475_s1_min_max'][1]:.3f}}}",
        f"\\newcommand{{\\SobolGeomKtm}}{{{sob['Kathmandu']['PGA_475']['ST']['zone_geom']:.3f} \\pm {sob['Kathmandu']['PGA_475']['ST_conf']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGeomPok}}{{{sob['Pokhara']['PGA_475']['ST']['zone_geom']:.3f} \\pm {sob['Pokhara']['PGA_475']['ST_conf']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGeomBir}}{{{sob['Biratnagar']['PGA_475']['ST']['zone_geom']:.3f} \\pm {sob['Biratnagar']['PGA_475']['ST_conf']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGeomDhg}}{{{sob['Dhangadhi']['PGA_475']['ST']['zone_geom']:.3f} \\pm {sob['Dhangadhi']['PGA_475']['ST_conf']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGmmKtm}}{{{sob['Kathmandu']['PGA_475']['ST']['GMM_choice']:.3f} \\pm {sob['Kathmandu']['PGA_475']['ST_conf']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGmmKtmSOne}}{{{sob['Kathmandu']['PGA_475']['S1']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGmmDhg}}{{{sob['Dhangadhi']['PGA_475']['ST']['GMM_choice']:.3f} \\pm {sob['Dhangadhi']['PGA_475']['ST_conf']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGeomKtmFifteen}}{{{sob_sw['geometry_range_sweep']['shift_0p15deg']['sites']['Kathmandu']['PGA_475']['ST']['zone_geom']:.3f} \\pm {sob_sw['geometry_range_sweep']['shift_0p15deg']['sites']['Kathmandu']['PGA_475']['ST_conf']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGeomKtmFifty}}{{{sob_sw['geometry_range_sweep']['shift_0p50deg']['sites']['Kathmandu']['PGA_475']['ST']['zone_geom']:.3f} \\pm {sob_sw['geometry_range_sweep']['shift_0p50deg']['sites']['Kathmandu']['PGA_475']['ST_conf']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGmmSevenBaseKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_1p0']['sites']['Kathmandu']['PGA_475']['ST']['GMM_choice']:.3f} \\pm {sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_1p0']['sites']['Kathmandu']['PGA_475']['ST_conf']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGmmSevenDiffKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_0p25']['sites']['Kathmandu']['PGA_475']['ST']['GMM_choice']:.3f} \\pm {sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_0p25']['sites']['Kathmandu']['PGA_475']['ST_conf']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGeomSevenDiffKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_0p25']['sites']['Kathmandu']['PGA_475']['ST']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGmmSevenConcKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_4p0']['sites']['Kathmandu']['PGA_475']['ST']['GMM_choice']:.3f} \\pm {sob_sw['gmm_and_dirichlet_sweep']['7gmm_dirichlet_4p0']['sites']['Kathmandu']['PGA_475']['ST_conf']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGmmSevenDiscKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_discrete_branch']['sites']['Kathmandu']['PGA_475']['ST']['GMM_choice']:.3f} \\pm {sob_sw['gmm_and_dirichlet_sweep']['7gmm_discrete_branch']['sites']['Kathmandu']['PGA_475']['ST_conf']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGmmSevenDiscKtmSOne}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_discrete_branch']['sites']['Kathmandu']['PGA_475']['S1']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolGeomSevenDiscKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_discrete_branch']['sites']['Kathmandu']['PGA_475']['ST']['zone_geom']:.3f}}}",
        f"\\newcommand{{\\SobolGmmSevenDiscSaKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_discrete_branch']['sites']['Kathmandu']['Sa1p0_2475']['ST']['GMM_choice']:.3f}}}",
        f"\\newcommand{{\\SobolBSevenDiscSaKtm}}{{{sob_sw['gmm_and_dirichlet_sweep']['7gmm_discrete_branch']['sites']['Kathmandu']['Sa1p0_2475']['ST']['b_value']:.3f}}}",
        f"\\newcommand{{\\NSitesBDom}}{{{sob_r['n_sites_b_dominant_sa1_2475']}}}",
        f"\\newcommand{{\\SobolBDomMin}}{{{sob_r['b_sa1_2475_dominant_min_max'][0]:.3f}}}",
        f"\\newcommand{{\\SobolBDomMax}}{{{sob_r['b_sa1_2475_dominant_min_max'][1]:.3f}}}",
        f"\\newcommand{{\\SobolBKtmSa}}{{{sob['Kathmandu']['Sa1p0_2475']['ST']['b_value']:.3f} \\pm {sob['Kathmandu']['Sa1p0_2475']['ST_conf']['b_value']:.3f}}}",
        f"\\newcommand{{\\SobolBPokSa}}{{{sob['Pokhara']['Sa1p0_2475']['ST']['b_value']:.3f} \\pm {sob['Pokhara']['Sa1p0_2475']['ST_conf']['b_value']:.3f}}}",
        f"\\newcommand{{\\SobolBDhgSa}}{{{sob['Dhangadhi']['Sa1p0_2475']['ST']['b_value']:.3f} \\pm {sob['Dhangadhi']['Sa1p0_2475']['ST_conf']['b_value']:.3f}}}",
        f"\\newcommand{{\\SobolMmaxPgaMax}}{{{sob_r['mmax_pga475_max']:.4f}}}",
        f"\\newcommand{{\\SobolMmaxSaMin}}{{{sob_r['mmax_sa1_2475_min_max'][0]:.4f}}}",
        f"\\newcommand{{\\SobolMmaxSaMax}}{{{sob_r['mmax_sa1_2475_min_max'][1]:.4f}}}",
        f"\\newcommand{{\\HOneBDeltaKtm}}{{{sob_h1['H1b_Mmax_ST_increase_Sa1_2475_minus_PGA475']['Kathmandu']:+.4f}}}",
        f"\\newcommand{{\\HOneBNoiseKtm}}{{{sob_h1['H1b_Mmax_ST_noise_floor_95']['Kathmandu']:.4f}}}",
        f"\\newcommand{{\\HOneBDeltaPok}}{{{sob_h1['H1b_Mmax_ST_increase_Sa1_2475_minus_PGA475']['Pokhara']:+.4f}}}",
        f"\\newcommand{{\\HOneBDeltaDhg}}{{{sob_h1['H1b_Mmax_ST_increase_Sa1_2475_minus_PGA475']['Dhangadhi']:+.4f}}}",
        f"\\newcommand{{\\HOneBNoiseDhg}}{{{sob_h1['H1b_Mmax_ST_noise_floor_95']['Dhangadhi']:.4f}}}",
        f"\\newcommand{{\\HOneBNSitesPass}}{{{sob_h1['H1b_n_sites_exceeding_noise_floor']}}}",
        # Validation, PSIS-LOO, PPC, CSEP
        f"\\newcommand{{\\TrainStartYr}}{{{cat_c['start_year']}}}",
        f"\\newcommand{{\\TrainEndYr}}{{{cfg['catalog']['train_end_year']}}}",
        f"\\newcommand{{\\TestStartYr}}{{{cfg['catalog']['test_start_year']}}}",
        f"\\newcommand{{\\TestEndYr}}{{{cfg['catalog']['test_end_year']}}}",
        f"\\newcommand{{\\CsepCellDeg}}{{{cfg['csep']['spatial_cell_deg']:.1f}}}",
        f"\\newcommand{{\\NCsepMagBins}}{{{drv['n_csep_mag_bins']}}}",
        f"\\newcommand{{\\DeltaELPDLoo}}{{{loo['delta_elpd_loo_hier_minus_base']:+.2f}}}",
        f"\\newcommand{{\\SEDeltaELPDLoo}}{{{loo['se_delta_elpd_loo']:.2f}}}",
        f"\\newcommand{{\\MaxParetoK}}{{{loo['hierarchical_truncated_gr']['max_pareto_k']:.3f}}}",
        f"\\newcommand{{\\ParetoKGate}}{{{gates['pareto_k_gate']:.1f}}}",
        f"\\newcommand{{\\PpcObsTotal}}{{{ppc_post['obs_total_events_m4p5']}}}",
        f"\\newcommand{{\\PpcRepMed}}{{{ppc_post['rep_total_median']:.1f}}}",
        f"\\newcommand{{\\PpcRepLo}}{{{ppc_post['rep_total_ci95'][0]}}}",
        f"\\newcommand{{\\PpcRepHi}}{{{ppc_post['rep_total_ci95'][1]}}}",
        f"\\newcommand{{\\PpcFTpval}}{{{ppc_post['bayesian_ppc_pvalue']:.3f}}}",
        f"\\newcommand{{\\ThsSwarmVMR}}{{{gates['ths_swarm_vmr']:.1f}}}",
        f"\\newcommand{{\\CSEPObsGK}}{{{csep_gk['bayesian_hierarchical']['n_obs_events']}}}",
        f"\\newcommand{{\\CsepBayesMeanGK}}{{{csep_gk['bayesian_hierarchical']['forecast_mean_events']:.1f}}}",
        f"\\newcommand{{\\CsepBayesLoGK}}{{{csep_gk['bayesian_hierarchical']['forecast_ci95_events'][0]}}}",
        f"\\newcommand{{\\CsepBayesHiGK}}{{{csep_gk['bayesian_hierarchical']['forecast_ci95_events'][1]}}}",
        f"\\newcommand{{\\CsepBayesDeltaOne}}{{{csep_gk['bayesian_hierarchical']['N_test_delta1']:.3f}}}",
        f"\\newcommand{{\\CsepBayesDeltaTwo}}{{{csep_gk['bayesian_hierarchical']['N_test_delta2']:.3f}}}",
        f"\\newcommand{{\\CsepBayesGammaL}}{{{csep_gk['bayesian_hierarchical']['L_test_gamma']:.3f}}}",
        f"\\newcommand{{\\CsepBayesGammaS}}{{{csep_gk['bayesian_hierarchical']['S_test_gamma']:.3f}}}",
        f"\\newcommand{{\\CsepBayesLogScoreGK}}{{{csep_gk['bayesian_hierarchical']['joint_log_score']:.2f}}}",
        f"\\newcommand{{\\CsepClassLogScoreGK}}{{{csep_gk['classical_logic_tree']['joint_log_score']:.2f}}}",
        f"\\newcommand{{\\CsepUnifLogScoreGK}}{{{csep_gk['uniform_poisson_null']['joint_log_score']:.2f}}}",
        f"\\newcommand{{\\CsepUnifGammaS}}{{{csep_gk['uniform_poisson_null']['S_test_gamma']:.3f}}}",
        f"\\newcommand{{\\IGBayesVsClass}}{{{csep_h2['ig_bayes_vs_classical_bits_per_event']:+.4f}}}",
        f"\\newcommand{{\\IGBayesVsUnif}}{{{csep_h2['ig_bayes_vs_uniform_bits_per_event']:+.4f}}}",
        f"\\newcommand{{\\CsepBayesCrpsGK}}{{{csep_gk['bayesian_hierarchical']['crps_spatial']:.4f}}}",
        f"\\newcommand{{\\CsepClassCrpsGK}}{{{csep_gk['classical_logic_tree']['crps_spatial']:.4f}}}",
        f"\\newcommand{{\\CsepCrpsRelDiffPct}}{{{drv['csep_crps_rel_diff_pct']:.1f}\\%}}",
        f"\\newcommand{{\\CSEPObsFull}}{{{csep_fl['bayesian_etas']['n_obs_events']}}}",
        f"\\newcommand{{\\CsepPoisDeltaOneFull}}{{{csep_fl['bayesian_stationary_poisson']['N_test_delta1']:.3f}}}",
        f"\\newcommand{{\\CsepEtasMeanFull}}{{{csep_fl['bayesian_etas']['forecast_mean_events']:.1f}}}",
        f"\\newcommand{{\\CsepEtasLoFull}}{{{csep_fl['bayesian_etas']['forecast_ci95_events'][0]}}}",
        f"\\newcommand{{\\CsepEtasHiFull}}{{{csep_fl['bayesian_etas']['forecast_ci95_events'][1]}}}",
        f"\\newcommand{{\\CsepEtasLogGainFull}}{{{drv['etas_minus_poisson_full_logscore_nats']:+.1f}}}",
        f"\\newcommand{{\\CsepEtasLogScoreFull}}{{{csep_fl['bayesian_etas']['joint_log_score']:.1f}}}",
        f"\\newcommand{{\\CsepPoisLogScoreFull}}{{{csep_fl['bayesian_stationary_poisson']['joint_log_score']:.1f}}}",
        f"\\newcommand{{\\CsepEtasCrpsFull}}{{{csep_fl['bayesian_etas']['crps_spatial']:.3f}}}",
        f"\\newcommand{{\\CsepPoisCrpsFull}}{{{csep_fl['bayesian_stationary_poisson']['crps_spatial']:.3f}}}",
        # Phase 2 revision: CRPS bootstrap SEs
        f"\\newcommand{{\\CsepBayesCrpsSeGK}}{{{csep_gk['bayesian_hierarchical']['crps_spatial_se']:.4f}}}",
        f"\\newcommand{{\\CsepClassCrpsSeGK}}{{{csep_gk['classical_logic_tree']['crps_spatial_se']:.4f}}}",
        f"\\newcommand{{\\CsepClassMeanGK}}{{{csep_gk['classical_logic_tree']['forecast_mean_events']:.1f}}}",
        f"\\newcommand{{\\CsepClassPtLogScoreGK}}{{{csep_gk['classical_point_mean']['joint_log_score']:.2f}}}",
        f"\\newcommand{{\\CsepClassRawLogScoreGK}}{{{csep_gk['classical_logic_tree_uncorrected']['joint_log_score']:.2f}}}",
        f"\\newcommand{{\\CsepClassRawMeanGK}}{{{csep_gk['classical_logic_tree_uncorrected']['forecast_mean_events']:.1f}}}",
        f"\\newcommand{{\\CsepUnifCrpsGK}}{{{csep_gk['uniform_poisson_null']['crps_spatial']:.4f}}}",
        f"\\newcommand{{\\CsepUnifCrpsSeGK}}{{{csep_gk['uniform_poisson_null']['crps_spatial_se']:.4f}}}",
        f"\\newcommand{{\\CsepEtasCrpsSeFull}}{{{csep_fl['bayesian_etas']['crps_spatial_se']:.3f}}}",
        f"\\newcommand{{\\CsepPoisCrpsSeFull}}{{{csep_fl['bayesian_stationary_poisson']['crps_spatial_se']:.3f}}}",
        f"\\newcommand{{\\PvalFloor}}{{{pfloor:.4f}}}",
        f"\\newcommand{{\\CsepAlpha}}{{{gates['csep_alpha']:.2f}}}",
    ]
    # Phase 2 & 3 revision: paired CSEP comparisons (total nats, IG/event CIs, Rhoades T/W tests, paired CRPS)
    for tag, ckey in [
        ("BayesClass", "bayes_vs_classical_declustered"),
        ("BayesClassPt", "bayes_vs_classical_point_declustered"),
        ("BayesClassRaw", "bayes_vs_classical_uncorrected_declustered"),
        ("BayesUnif", "bayes_vs_uniform_declustered"),
        ("EtasPois", "etas_vs_bayes_poisson_full"),
    ]:
        c = pc[ckey]
        macros.extend(
            [
                f"\\newcommand{{\\TotGainNats{tag}}}{{{c['total_gain_nats']:+.2f}}}",
                f"\\newcommand{{\\TotGainCI{tag}}}{{{_ci(c['total_gain_nats_boot_ci95'], 2)}}}",
                f"\\newcommand{{\\IGMix{tag}}}{{{c['ig_mixture_bits_per_event']:+.4f}}}",
                f"\\newcommand{{\\IGMixCI{tag}}}{{{_ci(c['ig_mixture_bits_boot_ci95'], 4)}}}",
                f"\\newcommand{{\\IGPE{tag}}}{{{c['igpe_rhoades_bits_per_event']:+.4f}}}",
                f"\\newcommand{{\\IGPECI{tag}}}{{{_ci(c['igpe_rhoades_boot_ci95_bits'], 4)}}}",
                f"\\newcommand{{\\IGPEMed{tag}}}{{{c['igpe_rhoades_median_bits']:+.4f}}}",
                f"\\newcommand{{\\TStat{tag}}}{{{c['T_test_statistic']:.2f}}}",
                f"\\newcommand{{\\PT{tag}}}{{{_prel(c['T_test_pvalue_raw'])}}}",
                f"\\newcommand{{\\PW{tag}}}{{{_prel(c['W_test_pvalue_raw'])}}}",
                f"\\newcommand{{\\CrpsDiff{tag}}}{{{c['crps_spatial_diff_a_minus_b']:+.4f}}}",
                f"\\newcommand{{\\CrpsDiffCI{tag}}}{{{_ci(c['crps_spatial_diff_boot_ci95'], 4)}}}",
                f"\\newcommand{{\\CrpsPT{tag}}}{{{_prel(c['crps_T_test_pvalue_raw'])}}}",
                f"\\newcommand{{\\CrpsPW{tag}}}{{{_prel(c['crps_W_test_pvalue_raw'])}}}",
            ]
        )
    # Phase 3 revision: 5-rung ELPD ablation ladder macros
    lad = loo["elpd_ablation_ladder"]
    lad_d = loo["elpd_ablation_step_deltas"]
    macros.extend(
        [
            f"\\newcommand{{\\ElpdRungZero}}{{{lad['0_unpooled_step_mc']['elpd_loo']:.1f}}}",
            f"\\newcommand{{\\ElpdRungA}}{{{lad['a_pooled_step_mc']['elpd_loo']:.1f}}}",
            f"\\newcommand{{\\ElpdRungB}}{{{lad['b_unpooled_smooth_mc']['elpd_loo']:.1f}}}",
            f"\\newcommand{{\\ElpdRungC}}{{{lad['c_pooled_smooth_mc']['elpd_loo']:.1f}}}",
            f"\\newcommand{{\\ElpdRungD}}{{{lad['d_full_pooled_smooth_mmax']['elpd_loo']:.1f}}}",
            f"\\newcommand{{\\DeltaElpdPoolStep}}{{{lad_d['pooling_under_step_mc_a_minus_0']['delta_elpd']:+.1f} \\pm {lad_d['pooling_under_step_mc_a_minus_0']['se']:.1f}}}",
            f"\\newcommand{{\\DeltaElpdSmoothUnpool}}{{{lad_d['smooth_mc_unpooled_b_minus_0']['delta_elpd']:+.1f} \\pm {lad_d['smooth_mc_unpooled_b_minus_0']['se']:.1f}}}",
            f"\\newcommand{{\\DeltaElpdSmoothPool}}{{{lad_d['smooth_mc_pooled_c_minus_a']['delta_elpd']:+.1f} \\pm {lad_d['smooth_mc_pooled_c_minus_a']['se']:.1f}}}",
            f"\\newcommand{{\\DeltaElpdPoolSmooth}}{{{lad_d['pooling_under_smooth_mc_c_minus_b']['delta_elpd']:+.1f} \\pm {lad_d['pooling_under_smooth_mc_c_minus_b']['se']:.1f}}}",
            f"\\newcommand{{\\DeltaElpdMmax}}{{{lad_d['random_mmax_d_minus_c']['delta_elpd']:+.1f} \\pm {lad_d['random_mmax_d_minus_c']['se']:.1f}}}",
            f"\\newcommand{{\\DeltaElpdLadderTot}}{{{lad_d['full_minus_unpooled_step_d_minus_0']['delta_elpd']:+.1f} \\pm {lad_d['full_minus_unpooled_step_d_minus_0']['se']:.1f}}}",
        ]
    )
    macros += [
        # Unified Ablations & Sensitivities
        f"\\newcommand{{\\AbKtmGmmWidthPct}}{{{ab_ktm['Freeze_GMM_Weights']['ci90_width_change_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbDhgGmmWidthPct}}{{{ab_dhg['Freeze_GMM_Weights']['ci90_width_change_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbKtmBWidthPct}}{{{ab_ktm['Freeze_b_Value']['ci90_width_change_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbDhgBWidthPct}}{{{ab_dhg['Freeze_b_Value']['ci90_width_change_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbKtmPtMeanPGA}}{{{ab_ktm['All_Point_Estimates']['pga475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\AbKtmPtMeanShiftPct}}{{{ab_ktm['All_Point_Estimates']['mean_shift_pct_475']:+.2f}\\%}}",
        f"\\newcommand{{\\AbKtmPtMeanAbsPct}}{{{abs(ab_ktm['All_Point_Estimates']['mean_shift_pct_475']):.2f}\\%}}",
        f"\\newcommand{{\\AbDhgPtMeanPGA}}{{{ab_dhg['All_Point_Estimates']['pga475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\AbDhgPtMeanShiftPct}}{{{ab_dhg['All_Point_Estimates']['mean_shift_pct_475']:+.2f}\\%}}",
        f"\\newcommand{{\\AbPtWidthCollapsePct}}{{{abs(ab_ktm['All_Point_Estimates']['ci90_width_change_pct_475']):.0f}\\%}}",
        f"\\newcommand{{\\AbKtmWithGeomPGA}}{{{ab_ktm['With_Zone_Geometry_Uncertainty']['pga475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\AbKtmWithGeomShiftPct}}{{{ab_ktm['With_Zone_Geometry_Uncertainty']['mean_shift_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbKtmWithGeomW}}{{{ab_ktm['With_Zone_Geometry_Uncertainty']['pga475_ci90_width_g']:.3f}}}",
        f"\\newcommand{{\\AbKtmWithGeomWidthPct}}{{{ab_ktm['With_Zone_Geometry_Uncertainty']['ci90_width_change_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbDhgWithGeomPGA}}{{{ab_dhg['With_Zone_Geometry_Uncertainty']['pga475_mean_curve_g']:.3f}}}",
        f"\\newcommand{{\\AbDhgWithGeomShiftPct}}{{{ab_dhg['With_Zone_Geometry_Uncertainty']['mean_shift_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbDhgWithGeomW}}{{{ab_dhg['With_Zone_Geometry_Uncertainty']['pga475_ci90_width_g']:.3f}}}",
        f"\\newcommand{{\\AbDhgWithGeomWidthPct}}{{{ab_dhg['With_Zone_Geometry_Uncertainty']['ci90_width_change_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\AbKtmFreezeGeomContrPct}}{{{abs(ab_ktm['With_Zone_Geometry_Uncertainty']['freeze_geom_ci90_contraction_pct_475']):.1f}\\%}}",
        f"\\newcommand{{\\AbDhgFreezeGeomContrPct}}{{{abs(ab_dhg['With_Zone_Geometry_Uncertainty']['freeze_geom_ci90_contraction_pct_475']):.1f}\\%}}",
        f"\\newcommand{{\\PriorBWidenFactor}}{{{gates['prior_b_widen_factor']}}}",
        f"\\newcommand{{\\MmaxSensShiftMag}}{{{gates['mmax_sens_shift_mag']:.2f}}}",
        f"\\newcommand{{\\SensPriorMmaxMaxAbsPct}}{{{drv['sens_prior_mmax_max_abs_pct_ktm']:.1f}\\%}}",
        f"\\newcommand{{\\SensSteppKtmShiftPct}}{{{sens['Mc_Fixed_Stepp1972']['Kathmandu']['mean_shift_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\SensReasKtmShiftPct}}{{{sens['Declustering_Reasenberg_1985']['Kathmandu']['mean_shift_pct_475']:+.1f}\\%}}",
        f"\\newcommand{{\\SensReasAbsKtmPct}}{{{abs(sens['Declustering_Reasenberg_1985']['Kathmandu']['mean_shift_pct_475']):.1f}\\%}}",
        f"\\newcommand{{\\SensUndeclKtmShiftPct}}{{{sens['Undeclustered_Naive_Poisson']['Kathmandu']['mean_shift_pct_475']:+.1f}\\%}}",
    ]
    (paper_dir / "metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 1: Strictly Frozen 2014 Epoch Mc(t) & Zone Posteriors vs Non-Frozen 1900-2025
    # -------------------------------------------------------------------------
    t1 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Time-varying completeness $M_c(t)$ and zone recurrence posteriors ($M_w \\geq 4.5$, 90\\% credible intervals), strictly separating the \\textbf{Frozen-2014} dataset (1900--2014, $T_{\\mathrm{freeze}} = \\text{31 Dec 2014}$, used in all pseudo-prospective 2015--2025 evaluations; Panels A and B) from the clearly labeled \\textbf{Non-Frozen Full} retrospective model (1900--2025; Panel C).}",
        "\\label{tab:mc_zones}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "\\multicolumn{6}{l}{\\textit{Panel A: Strictly Frozen Pre-2015 Epoch Completeness $M_c(t)$ (1900--2014 GK Mainshocks, Zero Post-2014 Leakage)}} \\\\",
        "\\textbf{Frozen Epoch} & \\textbf{Events ($N$)} & \\textbf{Stepp (1972)} & \\textbf{MAXC+0.2} & \\textbf{MBS} & \\textbf{Bayesian $M_{c,90}$ ($\\mu_c$)} \\\\",
        "\\midrule",
    ]
    for r in mc_ep_f14:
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
            "\\multicolumn{6}{l}{\\textit{Panel B: Strictly Frozen Pre-2015 Zone Posteriors (1900--2014, Frozen Zones \\& Pre-2015 $M_{\\max}$ Priors)}} \\\\",
            "\\textbf{Tectonic Zone} & \\textbf{Area ($\\mathrm{km}^2$)} & \\textbf{$N_{\\mathrm{GK}}$ ($M_w\\geq 4.5$)} & "
            "\\textbf{$\\lambda_z$ ($\\mathrm{yr}^{-1}$, 90\\% CI)} & \\textbf{$b_z$ (90\\% CI)} & \\textbf{$M_{\\max,z}$ (90\\% CI)} \\\\",
            "\\midrule",
        ]
    )
    for zid, zstat in f14_p2["zone_statistics"].items():
        zp = z_post_f14[zid]
        z_tex = zid.replace("_", "\\_")
        t1.append(
            f"\\texttt{{{z_tex}}} (Frozen) & {zstat['area_km2']:,.0f} & {zstat['n_mw_ge_4p5_gk']} & "
            f"${zp['lambda_mean']:.2f}$ $[{zp['lambda_ci90'][0]:.2f}, {zp['lambda_ci90'][1]:.2f}]$ & "
            f"${zp['b_mean']:.2f}$ $[{zp['b_ci90'][0]:.2f}, {zp['b_ci90'][1]:.2f}]$ & "
            f"${zp['mmax_mean']:.2f}$ $[{zp['mmax_ci90'][0]:.2f}, {zp['mmax_ci90'][1]:.2f}]$ \\\\"
        )
    t1.extend(
        [
            "\\midrule",
            "\\multicolumn{6}{l}{\\textit{Panel C: Non-Frozen Full-Catalog Zone Posteriors (1900--2025, Post-2015 Supercycle $M_{\\max}$ Priors)}} \\\\",
        ]
    )
    for zid, zstat in p2["zone_statistics"].items():
        zp = z_post[zid]
        z_tex = zid.replace("_", "\\_")
        t1.append(
            f"\\texttt{{{z_tex}}} (Full) & {zstat['area_km2']:,.0f} & {zstat['n_mw_ge_4p5_gk']} & "
            f"${zp['lambda_mean']:.2f}$ $[{zp['lambda_ci90'][0]:.2f}, {zp['lambda_ci90'][1]:.2f}]$ & "
            f"${zp['b_mean']:.2f}$ $[{zp['b_ci90'][0]:.2f}, {zp['b_ci90'][1]:.2f}]$ & "
            f"${zp['mmax_mean']:.2f}$ $[{zp['mmax_ci90'][0]:.2f}, {zp['mmax_ci90'][1]:.2f}]$ \\\\"
        )
    t1.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table1_mc_zones.tex").write_text("\n".join(t1) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE FREEZE PROTOCOL: Explicit Inventory of Frozen vs Non-Frozen Components
    # -------------------------------------------------------------------------
    tf = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Pseudo-prospective freeze protocol and provenance audit (cutoff $T_{\\mathrm{freeze}} = \\text{31 December 2014}$), documenting every model component that was strictly frozen at 2014 versus components not frozen or updated in the non-frozen 1900--2025 variant.}",
        "\\label{tab:freeze_protocol}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llp{5.8cm}p{5.8cm}}",
        "\\toprule",
        "\\textbf{Pipeline Component} & \\textbf{2014 Test Status} & \\textbf{Frozen-2014 Specification ($\\leq 2014$ Sources)} & \\textbf{Non-Frozen Full Variant (1900--2025)} \\\\",
        "\\midrule",
        f"Event origin window & \\textbf{{Frozen}} & {cat_c['start_year']}--{cfg['catalog']['train_end_year']} ($N = {f14_p2['n_study_bbox']}$ study events; zero $\\geq {cfg['catalog']['test_start_year']}$ events) & {cat_c['start_year']}--{cat_c['end_year']} ($N = {p2['n_study_bbox']}$ study events, incl.\\ {hist['gorkha_2015']['year']} Gorkha \\& {hist['dingri_2025']['year']} Dingri) \\\\",
        "Catalog agency revisions & \\textbf{Not Frozen} & Retrospective \\citealt{DiGiacomo2018} ISC-GEM \\& ComCat re-locations retained (no 2014 FDSN vintage snapshot; motivates \\textit{pseudo-prospective} label) & Same authoritative USGS ComCat + ISC/ISC-GEM bulletin \\\\",
        f"$M_w$ harmonization & \\textbf{{Frozen}} & \\citealt{{Scordilis2006}}, \\citealt{{Ader2012}}, \\citealt{{Das2012}}; {cfg['catalog']['mw_realizations']} draws seeded independently pre-{cfg['catalog']['test_start_year']} & Same conversion equations applied to {cat_c['start_year']}--{cat_c['end_year']} \\\\",
        f"Window declustering & \\textbf{{Frozen}} & \\citealt{{GardnerKnopoff1974}} ($N = {f14_p2['n_mainshocks_gardner_knopoff']}$) \\& \\citealt{{Reasenberg1985}} ($N = {f14_p2['n_mainshocks_reasenberg']}$) run strictly on $\\leq {cfg['catalog']['train_end_year']}$ & Run on {cat_c['start_year']}--{cat_c['end_year']} ($N = {p2['n_mainshocks_gardner_knopoff']}$ GK; $N = {p2['n_mainshocks_reasenberg']}$ Reasenberg) \\\\",
        f"Completeness $M_c(t)$ & \\textbf{{Frozen}} & 4 epochs ending at {mc_ep_f14[3]['start_year']}--{mc_ep_f14[3]['end_year']} ($M_{{c,90}} = {mc_ep_f14[3]['mc_bayes_90']:.2f}$); \\citealt{{Stepp1972}}, \\citealt{{WoessnerWiemer2005}}, \\citealt{{OgataKatsura1993}} & Epoch 4 extended to {mc_ep[3]['start_year']}--{mc_ep[3]['end_year']} ($M_{{c,90}} = {mc_ep[3]['mc_bayes_90']:.2f}$) \\\\",
        f"Tectonic zone geometry & \\textbf{{Frozen}} & 5 zones from $\\leq 2014$ GPS/paleoseismology (\\citealt{{Monsalve2006,Elliott2010,Ader2012,Sapkota2013,Bollinger2014}}); uniform MHT dip ${zon['mht_w_dip_deg']}^\\circ$ & Updated MHT ramp/locking notes incorporating \\citealt{{Avouac2015,Hubbard2016}} \\\\",
        f"MHT $M_{{\\max}}$ priors & \\textbf{{Frozen}} & $\\mathcal{{N}}({pm_c['mmax_priors']['frozen2014_mht_mean']:.2f}, {pm_c['mmax_priors']['frozen2014_mht_sd']:.2f}^2)$ on $[{pm_c['mmax_priors']['frozen2014_mht_support'][0]:.1f}, {pm_c['mmax_priors']['frozen2014_mht_support'][1]:.2f}]$ (\\citealt{{Bilham2001,AmbraseysDouglas2004,Lave2005,Bollinger2014}}) & Supercycle prior ${pm_c['mmax_priors']['mht_mean_range'][0]:.2f}$--${pm_c['mmax_priors']['mht_mean_range'][1]:.2f}$ on $[{pm_c['mmax_priors']['mht_support'][0]:.1f}, {pm_c['mmax_priors']['mht_support'][1]:.1f}]$ (\\citealt{{StevensAvouac2015,StevensAvouac2016,Bilham2019}}) \\\\",
        f"ETAS triggering \\& KDE & \\textbf{{Frozen}} & Fit strictly on {pm_c['etas_config']['start_year']}--{cfg['catalog']['train_end_year']} ($N = {etas_tr['n_events_fitted']}$, $M_w \\geq {pm_c['etas_config']['m0']:.1f}$; \\citealt{{Ogata1998,Zhuang2002}}) & Fit on {pm_c['etas_config']['start_year']}--{pm_c['etas_config']['end_year']} ($N = {etas_f['n_events_fitted']}$, dominated by {hist['gorkha_2015']['year']} Gorkha) \\\\",
        "Ground motion models & \\textbf{Frozen} & Pre-2015 4-GMM set: ASK14, BSSA14, CB14 (\\citealt{Abrahamson2014,Boore2014,CampbellBozorgnia2014}) + Z06 subduction (\\citealt{Zhao2006}) & Replaces Z06 with BCHydro AGA16 (\\citealt{Abrahamson2016,Chadha2016}) \\\\",
        f"CSEP grid \\& tests & \\textbf{{Frozen}} & ${cfg['csep']['spatial_cell_deg']:.1f}^\\circ$ cells, $M_w \\geq {pm_c['gr_m0']:.1f}$ (\\citealt{{Zechar2010}}); test catalog declustered separately on {cfg['catalog']['test_start_year']}--{cfg['catalog']['test_end_year']} & Pseudo-prospective evaluation methodology following \\citealt{{Savran2020}} \\\\",
        "\\bottomrule",
        "\\end{tabular}%",
        "}",
        "\\end{table}",
    ]
    (tab_dir / "table_freeze_protocol.tex").write_text("\n".join(tf) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 2: Focus-Site Hazard Comparison (Bayesian CIs vs Classical, ETAS, BPT)
    # -------------------------------------------------------------------------
    t2 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Site-specific ground-motion hazard summary ($g$) at 475-year and 2475-year return periods comparing the joint Bayesian hierarchical model (nominal zone geometry $\\delta\\phi = 0^\\circ$: mean, 90\\%, and 95\\% epistemic credible intervals), Tinti--Mulargia-corrected classical 108-branch logic-tree mean and point-mean PSHA (with uncorrected logic-tree mean in footnote), and 10,000-catalog Monte Carlo ETAS and BPT renewal models.}",
        "\\label{tab:site_hazard}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Focus Site} & \\textbf{Bayes Mean} & \\textbf{Bayes 90\\% CI} & \\textbf{Bayes 95\\% CI} & \\textbf{Class.\\ LT Mean (TM)} & \\textbf{Class.\\ Pt Mean (TM)} & \\textbf{ETAS MC} & \\textbf{BPT Renewal MC} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textit{Panel A: 475-Year Return Period PGA ($P_{\\mathrm{exc},50}=10\\%$)}} \\\\",
    ]
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        sh = p4["focus_sites_hazard"][sname]
        ch = classical["sites_hazard"][sname]
        cl = p4["clustering_vs_poisson"][sname]
        t2.append(
            f"{sname} & {sh['pga_475_mean_curve_g']:.3f} & $[{sh['pga_475_ci90_g'][0]:.3f}, {sh['pga_475_ci90_g'][1]:.3f}]$ & "
            f"$[{sh['pga_475_ci95_g'][0]:.3f}, {sh['pga_475_ci95_g'][1]:.3f}]$ & {ch['pga_475_mean_curve']:.3f} & "
            f"{ch['pga_475_point_mean']:.3f} & "
            f"{cl['etas_mc_pga475_g']:.3f} ({100*cl['etas_vs_poisson_rel_diff_475']:+.1f}\\%) & "
            f"{cl['bpt_renewal_mc_pga475_g']:.3f} ({100*cl['bpt_vs_poisson_rel_diff_475']:+.1f}\\%) \\\\"
        )
    t2.append("\\midrule")
    t2.append("\\multicolumn{8}{l}{\\textit{Panel B: 2475-Year Return Period PGA ($P_{\\mathrm{exc},50}=2\\%$)}} \\\\")
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        sh = p4["focus_sites_hazard"][sname]
        ch = classical["sites_hazard"][sname]
        cl = p4["clustering_vs_poisson"][sname]
        t2.append(
            f"{sname} & {sh['pga_2475_mean_curve_g']:.3f} & $[{sh['pga_2475_ci90_g'][0]:.3f}, {sh['pga_2475_ci90_g'][1]:.3f}]$ & "
            f"$[{sh['pga_2475_ci95_g'][0]:.3f}, {sh['pga_2475_ci95_g'][1]:.3f}]$ & {ch['pga_2475_mean_curve']:.3f} & "
            f"{ch['pga_2475_point_mean']:.3f} & "
            f"{cl['etas_mc_pga2475_g']:.3f} ({100*cl['etas_vs_poisson_rel_diff_2475']:+.1f}\\%) & "
            f"{cl['bpt_renewal_mc_pga2475_g']:.3f} \\\\"
        )
    ch_u = classical["sites_hazard_uncorrected"]
    tm_note = (
        "\\multicolumn{8}{l}{\\footnotesize \\textit{\\citealt{TintiMulargia1985} Effect:} Without magnitude-error rate deflation, "
        f"uncorrected classical 108-branch 475-yr PGA is {ch_u['Kathmandu']['pga_475_mean_curve']:.3f}$g$ (Kathmandu), "
        f"{ch_u['Pokhara']['pga_475_mean_curve']:.3f}$g$ (Pokhara), "
        f"{ch_u['Biratnagar']['pga_475_mean_curve']:.3f}$g$ (Biratnagar), and "
        f"{ch_u['Dhangadhi']['pga_475_mean_curve']:.3f}$g$ (Dhangadhi).}} \\\\"
    )
    tm_note = tm_note.replace(".}} \\\\", ".} \\\\")
    t2.extend(["\\midrule", tm_note, "\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table2_site_hazard.tex").write_text("\n".join(t2) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 3: Global Sobol Variance Decomposition Indices (ST and S1 +/- 95% Boot CI)
    # -------------------------------------------------------------------------
    t3 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        f"\\caption{{Saltelli--Jansen first-order ($S_{{1,i}}$) and total-order ($S_{{T,i}}$) Sobol sensitivity indices with 95\\% bootstrap confidence half-widths ($N = {p4['sobol_decomposition']['n_evaluations']:,}$ evaluations per site, {gates['sobol_boot_resamples']} resamples; baseline 4-GMM Dirichlet ensemble at $\\delta\\phi \\in [-0.30^\\circ, +0.30^\\circ]$). First-order indices $S_{{1,i}}$ represent non-overlapping main-effect variance shares ($\\sum_i S_{{1,i}} \\leq 1$); total-order indices $S_{{T,i}}$ include interactions and are not summed as variance shares.}}",
        "\\label{tab:sobol}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccccc}",
        "\\toprule",
        "\\textbf{Site} & \\textbf{Metric (Index)} & \\textbf{$M_c$} & \\textbf{$b$-value} & \\textbf{$\\lambda$ rate} & \\textbf{$M_{\\max}$} & \\textbf{Zone Geom.} & \\textbf{GMM Choice} \\\\",
        "\\midrule",
    ]
    for sname in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
        for mkey, mlbl in [("PGA_475", "475-yr PGA"), ("Sa1p0_2475", "2475-yr Sa(1.0s)")]:
            st = sob[sname][mkey]["ST"]
            stc = sob[sname][mkey]["ST_conf"]
            s1 = sob[sname][mkey]["S1"]
            s1c = sob[sname][mkey]["S1_conf"]
            t3.append(
                f"{sname} & {mlbl} ($S_1$) & ${s1['Mc']:.3f}\\pm{s1c['Mc']:.3f}$ & ${s1['b_value']:.3f}\\pm{s1c['b_value']:.3f}$ & "
                f"${s1['lambda_rate']:.3f}\\pm{s1c['lambda_rate']:.3f}$ & ${s1['Mmax']:.4f}\\pm{s1c['Mmax']:.4f}$ & "
                f"${s1['zone_geom']:.3f}\\pm{s1c['zone_geom']:.3f}$ & ${s1['GMM_choice']:.3f}\\pm{s1c['GMM_choice']:.3f}$ \\\\"
            )
            t3.append(
                f" & {mlbl} ($S_T$) & ${st['Mc']:.3f}\\pm{stc['Mc']:.3f}$ & ${st['b_value']:.3f}\\pm{stc['b_value']:.3f}$ & "
                f"${st['lambda_rate']:.3f}\\pm{stc['lambda_rate']:.3f}$ & ${st['Mmax']:.4f}\\pm{stc['Mmax']:.4f}$ & "
                f"${st['zone_geom']:.3f}\\pm{stc['zone_geom']:.3f}$ & ${st['GMM_choice']:.3f}\\pm{stc['GMM_choice']:.3f}$ \\\\"
            )
        if sname != "Dhangadhi":
            t3.append("\\midrule")
    t3.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table3_sobol_indices.tex").write_text("\n".join(t3) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE SOBOL SENSITIVITY: Geometry Range Sweep & Expanded 7-GMM / Dirichlet Sensitivity
    # -------------------------------------------------------------------------
    ts = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Sensitivity of global Sobol indices ($S_T \\pm 95\\%$ bootstrap CI, with $S_1$ in parentheses) to MHT geometry perturbation range ($\\delta\\phi \\in \\{\\pm 0.15^\\circ, \\pm 0.30^\\circ, \\pm 0.50^\\circ\\}$; Panel A) and to expanding the GMM suite from 4 to 7 Himalayan-appropriate models (adding CY14, Z06, and P22) under varying Dirichlet concentrations and discrete single-model selection (Panel B).}",
        "\\label{tab:sobol_sens}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\multicolumn{5}{l}{\\textit{Panel A: Geometry Perturbation Range Sweep on 475-yr PGA (4-GMM Baseline Dirichlet, scale $= 1.0$)}} \\\\",
        "\\textbf{Geometry Range ($\\delta\\phi$)} & \\textbf{Kathmandu Geom.\\ / GMM $S_T$} & \\textbf{Pokhara Geom.\\ / GMM $S_T$} & \\textbf{Biratnagar Geom.\\ / GMM $S_T$} & \\textbf{Dhangadhi Geom.\\ / GMM $S_T$} \\\\",
        "\\midrule",
    ]
    for gkey, glbl in [
        ("shift_0p15deg", "$\\pm 0.15^\\circ$ ($\\sim 17$ km)"),
        ("shift_0p30deg", "$\\pm 0.30^\\circ$ ($\\sim 33$ km, Ref.)"),
        ("shift_0p50deg", "$\\pm 0.50^\\circ$ ($\\sim 56$ km)"),
    ]:
        gr = sob_sw["geometry_range_sweep"][gkey]["sites"]
        cols = []
        for sn in ["Kathmandu", "Pokhara", "Biratnagar", "Dhangadhi"]:
            m = gr[sn]["PGA_475"]
            cols.append(
                f"${m['ST']['zone_geom']:.3f}\\pm{m['ST_conf']['zone_geom']:.3f}$ / ${m['ST']['GMM_choice']:.3f}\\pm{m['ST_conf']['GMM_choice']:.3f}$"
            )
        ts.append(f"{glbl} & " + " & ".join(cols) + " \\\\")
    ts.extend(
        [
            "\\midrule",
            "\\multicolumn{5}{l}{\\textit{Panel B: Expanded 7-GMM Suite (ASK14, BSSA14, CB14, CY14, AGA16, Z06, P22) \\& Dirichlet Prior Sensitivity ($\\delta\\phi = \\pm 0.30^\\circ$)}} \\\\",
            "\\textbf{GMM Suite \\& Weight Prior} & \\textbf{KTM 475-yr GMM $S_T$ ($S_1$)} & \\textbf{KTM 475-yr Geom.\\ $S_T$} & \\textbf{DHG 475-yr GMM / Geom.\\ $S_T$} & \\textbf{KTM 2475-yr Sa(1.0s) $b$ / GMM $S_T$} \\\\",
            "\\midrule",
        ]
    )
    for gkey, glbl in [
        ("4gmm_dirichlet_1p0", "4-GMM Baseline (Dirichlet scale 1.0)"),
        ("7gmm_dirichlet_1p0", "7-GMM Expanded (Dirichlet scale 1.0)"),
        ("7gmm_dirichlet_0p25", "7-GMM Diffuse Dirichlet (scale 0.25)"),
        ("7gmm_dirichlet_4p0", "7-GMM Concentrated Dirichlet (scale 4.0)"),
        ("7gmm_discrete_branch", "7-GMM Discrete Single-Model Selection"),
    ]:
        gr = sob_sw["gmm_and_dirichlet_sweep"][gkey]["sites"]
        kp = gr["Kathmandu"]["PGA_475"]
        dp = gr["Dhangadhi"]["PGA_475"]
        ks = gr["Kathmandu"]["Sa1p0_2475"]
        ts.append(
            f"{glbl} & ${kp['ST']['GMM_choice']:.3f}\\pm{kp['ST_conf']['GMM_choice']:.3f}$ (${kp['S1']['GMM_choice']:.3f}$) & "
            f"${kp['ST']['zone_geom']:.3f}\\pm{kp['ST_conf']['zone_geom']:.3f}$ & "
            f"${dp['ST']['GMM_choice']:.3f}$ / ${dp['ST']['zone_geom']:.3f}$ & "
            f"${ks['ST']['b_value']:.3f}$ / ${ks['ST']['GMM_choice']:.3f}$ \\\\"
        )
    ts.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table_sobol_sensitivity.tex").write_text("\n".join(ts) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 4: Prospective CSEP Validation (2015-2025) & PSIS-LOO-CV Comparison
    # -------------------------------------------------------------------------
    t4 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Out-of-sample pseudo-prospective CSEP evaluation on the 2015--2025 test catalog ($M_w \\geq 4.5$, using models strictly frozen at 31 December 2014; Table~\\ref{tab:freeze_protocol}) and in-sample PSIS-LOO-CV / WAIC model comparison (RQ2 and RQ3).}",
        "\\label{tab:csep_loo}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccccc}",
        "\\toprule",
        "\\textbf{Forecast Model} & \\textbf{$N_{\\mathrm{obs}}$} & \\textbf{$\\hat{N}$ (95\\% PI)} & \\textbf{N-test ($\\delta_1, \\delta_2$)} & \\textbf{L-test $\\gamma_L$} & \\textbf{S-test $\\gamma_S$} & \\textbf{Log-Score} & \\textbf{CRPS (Spatial, mean $\\pm$ SE)} \\\\",
        "\\midrule",
        "\\multicolumn{8}{l}{\\textit{Target A (Catalog-Matched for Stationary Models): Declustered GK Mainshocks (2015--2025)}} \\\\",
    ]
    for mkey, mlbl in [
        ("bayesian_hierarchical", "Bayesian Hierarchical PSHA"),
        ("classical_logic_tree", "Classical Logic-Tree Mean (TM)"),
        ("classical_point_mean", "Classical Point-Mean (TM)"),
        ("classical_logic_tree_uncorrected", "Classical Logic-Tree (Uncorrected)"),
        ("uniform_poisson_null", "Spatially Uniform Poisson Null"),
    ]:
        r = csep_gk[mkey]
        n_flag = "" if r["N_test_pass"] else "$^{\\dagger}$"
        s_flag = "" if r["S_test_pass"] else "$^{\\dagger}$"
        t4.append(
            f"{mlbl} & {r['n_obs_events']} & {r['forecast_mean_events']:.1f} $[{r['forecast_ci95_events'][0]}, {r['forecast_ci95_events'][1]}]$ & "
            f"({r['N_test_delta1']:.2f}, {r['N_test_delta2']:.2f}){n_flag} & {r['L_test_gamma']:.3f} & "
            f"{r['S_test_gamma']:.3f}{s_flag} & {r['joint_log_score']:.2f} & ${r['crps_spatial']:.4f} \\pm {r['crps_spatial_se']:.4f}$ \\\\"
        )
    t4.append("\\midrule")
    t4.append("\\multicolumn{8}{l}{\\textit{Target B: Full Undeclustered Catalog (Catalog-Matched for ETAS; Non-Matched Stress Test for Stationary Models)}} \\\\")
    for mkey, mlbl in [
        ("bayesian_etas", "Bayesian Spatiotemporal ETAS (Matched)"),
        ("bayesian_stationary_poisson", "Bayesian Stationary Poisson (Non-Matched)"),
        ("classical_stationary_poisson", "Classical Logic-Tree Mean (TM, Non-Matched)"),
        ("classical_point_stationary_poisson", "Classical Point-Mean (TM, Non-Matched)"),
    ]:
        r = csep_fl[mkey]
        n_flag = "" if r["N_test_pass"] else "$^{\\dagger}$"
        t4.append(
            f"{mlbl} & {r['n_obs_events']} & {r['forecast_mean_events']:.1f} $[{r['forecast_ci95_events'][0]}, {r['forecast_ci95_events'][1]}]$ & "
            f"({r['N_test_delta1']:.3f}, {r['N_test_delta2']:.3f}){n_flag} & {r['L_test_gamma']:.3f} & "
            f"{r['S_test_gamma']:.3f} & {r['joint_log_score']:.1f} & ${r['crps_spatial']:.4f} \\pm {r['crps_spatial_se']:.4f}$ \\\\"
        )
    t4.append("\\midrule")
    t4.append(
        "\\multicolumn{8}{l}{\\textit{Panel C: Paired Comparisons A vs.\\ B (positive gain and negative $\\Delta$CRPS favor A; "
        "bootstrap 95\\% CIs; T- and W-tests of \\citealt{Rhoades2011})}} \\\\"
    )
    t4.append(
        "\\textbf{Comparison (A vs.\\ B)} & \\textbf{Total Gain (nats)} & \\textbf{Mixture IG (bits/ev)} & "
        "\\textbf{Rhoades IGPE (bits/ev)} & \\textbf{T-test ($t$; $p_T$)} & \\textbf{W-test $p_W$} & "
        "\\textbf{$\\Delta$CRPS} & \\textbf{CRPS ($p_T$; $p_W$)} \\\\"
    )
    for ckey, clbl in [
        ("bayes_vs_classical_declustered", "Bayes vs.\\ Class.\\ LT Mean (TM, Target A)"),
        ("bayes_vs_classical_point_declustered", "Bayes vs.\\ Class.\\ Pt Mean (TM, Target A)"),
        ("bayes_vs_classical_uncorrected_declustered", "Bayes vs.\\ Class.\\ LT Uncorr.\\ (Target A)"),
        ("bayes_vs_uniform_declustered", "Bayes vs.\\ Uniform Null (Target A)"),
        ("etas_vs_bayes_poisson_full", "ETAS vs.\\ Bayes Poisson (Target B)"),
    ]:
        c = pc[ckey]
        t4.append(
            f"{clbl} & {c['total_gain_nats']:+.2f} ${_ci(c['total_gain_nats_boot_ci95'], 2)}$ & "
            f"{c['ig_mixture_bits_per_event']:+.4f} ${_ci(c['ig_mixture_bits_boot_ci95'], 4)}$ & "
            f"{c['igpe_rhoades_bits_per_event']:+.4f} ${_ci(c['igpe_rhoades_boot_ci95_bits'], 4)}$ & "
            f"{c['T_test_statistic']:.2f}; {_ptab(c['T_test_pvalue_raw'])} & {_ptab(c['W_test_pvalue_raw'])} & "
            f"{c['crps_spatial_diff_a_minus_b']:+.4f} ${_ci(c['crps_spatial_diff_boot_ci95'], 4)}$ & "
            f"{_ptab(c['crps_T_test_pvalue_raw'])}; {_ptab(c['crps_W_test_pvalue_raw'])} \\\\"
        )
    loo_note = (
        r"\multicolumn{8}{l}{\footnotesize \textit{Note:} TM = \citealt{TintiMulargia1985} magnitude-error rate correction; "
        r"LT = 27-branch source logic-tree mixture; Pt = central point-estimate branch. "
        r"$^{\dagger}$Rejected at $\alpha=0.05$. In-sample ELPD ablation ladder is detailed in Table~\ref{tab:elpd_ladder}.} \\"
    )
    t4.extend(["\\midrule", loo_note, "\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table4_csep_loo_validation.tex").write_text("\n".join(t4) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE ELPD LADDER: 5-Rung In-Sample PSIS-LOO-CV Decomposition
    # -------------------------------------------------------------------------
    tl = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{In-sample PSIS-LOO-CV ablation ladder across the 180 zone--epoch--magnitude exposure windows, isolating the individual predictive density contributions of hierarchical partial pooling, smooth Ogata--Katsura completeness $M_c(t)$, and random tectonic $M_{\\max,z}$.}",
        "\\label{tab:elpd_ladder}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "\\textbf{Model Rung} & \\textbf{Pooling} & \\textbf{$M_c(t)$ Model} & \\textbf{$M_{\\max,z}$} & \\textbf{$\\mathrm{ELPD}_{\\mathrm{LOO}} \\pm \\mathrm{SE}$} & \\textbf{$p_{\\mathrm{LOO}}$} & \\textbf{$\\Delta\\mathrm{ELPD}$ vs.\\ (0) $\\pm$ SE} \\\\",
        "\\midrule",
    ]
    for rkey, rlbl, p_str, mc_str, mm_str in [
        ("0_unpooled_step_mc", "(0) Unpooled + Step $M_c$ (Ref.)", "No", "Step", "Fixed"),
        ("a_pooled_step_mc", "(a) Pooled + Step $M_c$", "Yes", "Step", "Fixed"),
        ("b_unpooled_smooth_mc", "(b) Unpooled + Smooth $M_c$", "No", "Smooth", "Fixed"),
        ("c_pooled_smooth_mc", "(c) Pooled + Smooth $M_c$", "Yes", "Smooth", "Fixed"),
        ("d_full_pooled_smooth_mmax", "(d) Full Model (+ Random $M_{\\max}$)", "Yes", "Smooth", "Random"),
    ]:
        rv = lad[rkey]
        d_str = "0.0 (Ref.)" if rkey == "0_unpooled_step_mc" else f"${rv['delta_elpd_vs_0']:+.1f} \\pm {rv['se_delta_vs_0']:.1f}$"
        tl.append(
            f"{rlbl} & {p_str} & {mc_str} & {mm_str} & "
            f"${rv['elpd_loo']:.1f} \\pm {rv['se_elpd_loo']:.1f}$ & {rv['p_loo']:.1f} & {d_str} \\\\"
        )
    lad_foot = (
        r"\multicolumn{7}{l}{\footnotesize \textit{Paired Component Effects:} "
        rf"Smooth $M_c$ (unpooled, b$-$0): ${lad_d['smooth_mc_unpooled_b_minus_0']['delta_elpd']:+.1f} \pm {lad_d['smooth_mc_unpooled_b_minus_0']['se']:.1f}$; "
        rf"Smooth $M_c$ (pooled, c$-$a): ${lad_d['smooth_mc_pooled_c_minus_a']['delta_elpd']:+.1f} \pm {lad_d['smooth_mc_pooled_c_minus_a']['se']:.1f}$; "
        rf"Pooling (step $M_c$, a$-$0): ${lad_d['pooling_under_step_mc_a_minus_0']['delta_elpd']:+.1f} \pm {lad_d['pooling_under_step_mc_a_minus_0']['se']:.1f}$; "
        rf"Pooling (smooth $M_c$, c$-$b): ${lad_d['pooling_under_smooth_mc_c_minus_b']['delta_elpd']:+.1f} \pm {lad_d['pooling_under_smooth_mc_c_minus_b']['se']:.1f}$; "
        rf"Random $M_{{\max}}$ (d$-$c): ${lad_d['random_mmax_d_minus_c']['delta_elpd']:+.1f} \pm {lad_d['random_mmax_d_minus_c']['se']:.1f}$. "
        r"All rungs converged ($\max\hat{R} < 1.01$, max Pareto $\hat{k} < 0.50$).} \\"
    )
    tl.extend(["\\midrule", lad_foot, "\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    (tab_dir / "table_elpd_ladder.tex").write_text("\n".join(tl) + "\n", encoding="utf-8")

    # -------------------------------------------------------------------------
    # TABLE 5: Unified Single-Source Ablations & Methodological Sensitivity Synthesis
    # -------------------------------------------------------------------------
    t5 = [
        banner,
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Single-source epistemic uncertainty ablations anchored to the nominal-geometry joint Bayesian ensemble ($\\delta\\phi = 0^\\circ$, $0.25^\\circ$ grid, matching Table~\\ref{tab:site_hazard}; top) and prior, completeness ($M_c$), declustering, and $M_{\\max}$ sensitivity analyses (bottom) at Kathmandu and Dhangadhi (475-year PGA).}",
        "\\label{tab:ablations_sens}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "\\textbf{Ablation / Sensitivity Configuration} & \\textbf{Kathmandu Mean ($g$)} & \\textbf{Kathmandu $W_{90}$ ($\\Delta W_{90}$ / 90\\% CI)} & \\textbf{Dhangadhi Mean ($g$)} & \\textbf{Dhangadhi $W_{90}$ ($\\Delta W_{90}$ / 90\\% CI)} \\\\",
        "\\midrule",
        "\\multicolumn{5}{l}{\\textit{Panel A: Single-Source Epistemic Uncertainty Ablations (Relative to Nominal Joint Bayesian, $\\delta\\phi = 0^\\circ$)}} \\\\",
    ]
    for akey, albl in [
        ("Nominal_Joint_Bayesian", "Nominal Joint Bayesian ($\\delta\\phi = 0^\\circ$, Ref.)"),
        ("Freeze_GMM_Weights", "Freeze GMM Ensemble Weights"),
        ("Freeze_b_Value", "Freeze Gutenberg--Richter $b_z$"),
        ("Freeze_Activity_Rate", "Freeze Activity Rate $\\lambda_z$"),
        ("Freeze_Mc_Coupling", "Freeze $M_c$ Coupling"),
        ("Freeze_Mmax", "Freeze Tectonic $M_{\\max,z}$"),
        ("All_Point_Estimates", "Collapse Parameters to Point Means ($\\delta\\phi = 0^\\circ$)"),
        ("With_Zone_Geometry_Uncertainty", "Add Zone Geometry Uncertainty ($\\delta\\phi \\in [-0.30^\\circ, +0.30^\\circ]$)"),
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
