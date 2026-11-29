# Reproducible Snakemake workflow for Bayesian Simulation for Earthquake Risk Under Uncertainty
# Usage:
#   Full production rebuild: snakemake --cores all
#   Fast smoke test:         snakemake --cores all --config mode=smoke

import os
import sys

MODE = config.get("mode", os.environ.get("BES_MODE", "prod"))
CFG_PATH = f"configs/{MODE}.yaml"
PYTHON = f'"{sys.executable}"'

rule all:
    input:
        f"results/{MODE}/phase2_summary.json",
        f"results/{MODE}/phase3_summary.json",
        f"results/{MODE}/phase4_summary.json",
        f"results/{MODE}/phase5_summary.json",
        f"results/{MODE}/results.json",
        "paper/metrics.tex",
        "paper/main.pdf"

rule acquire_and_preprocess_data:
    input:
        cfg=CFG_PATH,
        zones="data/processed/zones/himalayan_zones.geojson"
    output:
        meta="data/raw/metadata.json",
        summary=f"results/{MODE}/phase2_summary.json"
    shell:
        f"{PYTHON} -m bayesian_psha.pipeline --phase 2 --config {{input.cfg}}"

rule fit_bayesian_and_classical_models:
    input:
        cfg=CFG_PATH,
        p2=f"results/{MODE}/phase2_summary.json"
    output:
        summary=f"results/{MODE}/phase3_summary.json"
    shell:
        f"{PYTHON} -m bayesian_psha.pipeline --phase 3 --config {{input.cfg}}"

rule run_monte_carlo_and_sobol:
    input:
        cfg=CFG_PATH,
        p3=f"results/{MODE}/phase3_summary.json"
    output:
        summary=f"results/{MODE}/phase4_summary.json"
    shell:
        f"{PYTHON} -m bayesian_psha.pipeline --phase 4 --config {{input.cfg}}"

rule run_validation_and_ablations:
    input:
        cfg=CFG_PATH,
        p4=f"results/{MODE}/phase4_summary.json"
    output:
        summary=f"results/{MODE}/phase5_summary.json"
    shell:
        f"{PYTHON} -m bayesian_psha.pipeline --phase 5 --config {{input.cfg}}"

rule build_figures_tables_and_paper:
    input:
        cfg=CFG_PATH,
        p5=f"results/{MODE}/phase5_summary.json",
        tex="paper/main.tex",
        bib="paper/references.bib"
    output:
        results=f"results/{MODE}/results.json",
        metrics="paper/metrics.tex",
        pdf="paper/main.pdf"
    shell:
        f"{PYTHON} -m bayesian_psha.pipeline --phase 6 --config {{input.cfg}}"
