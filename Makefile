PYTHON ?= python
SNK ?= snakemake

.PHONY: all smoke test clean paper

all:
	$(SNK) --cores all --config mode=prod

smoke:
	$(SNK) --cores all --config mode=smoke

test:
	$(PYTHON) -m pytest tests/ -v

paper:
	$(PYTHON) -m bayesian_psha.pipeline --phase 6 --config configs/prod.yaml

clean:
	$(PYTHON) -c "import shutil, pathlib; [shutil.rmtree(p, ignore_errors=True) for p in ['results/smoke', '.pytest_cache', '.snakemake']]"
