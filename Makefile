# Convenience commands. Earth Engine exports are asynchronous; see README.md.
PYTHON ?= python
AOI ?= paphos
RES ?= 100
COUNTRY ?= cyprus
INPUT ?= dml_inputs/$(AOI)_$(RES)m_v2_all_seasons.csv
OUTPUT ?= dml_outputs_$(AOI)_$(RES)m_v2
LEARNER ?= stacking4h
REPS ?= 10
N_JOBS ?= -1

# v1 reproduction (the submitted manuscript)
LEGACY_INPUT ?= dml_inputs/paphos_100m_all_seasons.csv
LEGACY_OUTPUT ?= dml_outputs_paphos_100m

.PHONY: help test export v2 quick sensitivity revision legacy

help:
	@echo "make test         offline unit tests (synthetic data)"
	@echo "make export       Earth Engine v2 export, download and table for AOI=$(AOI)"
	@echo "make v2           revised estimation and diagnostics"
	@echo "make quick        fast check of the same (hgb, 2 partitions)"
	@echo "make sensitivity  proxy-threshold and specification sensitivity"
	@echo "make revision     v2 + sensitivity"
	@echo "make legacy       v1 estimation exactly as submitted (61-band input)"

test:
	$(PYTHON) -m unittest discover -s tests -v

export:
	$(PYTHON) run_pipeline.py --no-prompt --spec v2 --no-asset --aoi $(AOI) \
	  --resolution $(RES)
	$(PYTHON) prepare_dml_input.py --input downloads/agri_causal_$(AOI)/$(RES)m \
	  --output $(INPUT) --merge --version 2

v2:
	$(PYTHON) run_dml.py --input $(INPUT) --output-dir $(OUTPUT) \
	  --learner $(LEARNER) --reps $(REPS) --n-jobs $(N_JOBS) \
	  --scale-m $(RES) --country $(COUNTRY)

quick:
	$(PYTHON) run_dml.py --input $(INPUT) --output-dir $(OUTPUT)_quick --fast \
	  --scale-m $(RES) --country $(COUNTRY) --no-maps

sensitivity:
	$(PYTHON) run_proxy_sensitivity.py --input $(INPUT) --output-dir $(OUTPUT)/sensitivity

revision: v2 sensitivity

legacy:
	$(PYTHON) run_dml_legacy.py --input $(LEGACY_INPUT) --output-dir $(LEGACY_OUTPUT) \
	  --learner stacking4 --second-stage insample \
	  --grid-rows 4 --grid-cols 6 --scale-m 100 --n-jobs $(N_JOBS) \
	  --n-placebo 5 --n-subsets 5 --refute-learner rf --country cyprus
