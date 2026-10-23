# Convenience commands for an existing, prepared Paphos CSV.
# Google Earth Engine exports are asynchronous; see README.md.
PYTHON ?= python
INPUT ?= dml_inputs/paphos_100m_all_seasons.csv
OUTPUT ?= dml_outputs_paphos_100m
LEARNER ?= stacking4
SECOND_STAGE ?= insample
REFUTE_LEARNER ?= rf
N_JOBS ?= -1

.PHONY: help estimate sensitivity full

help:
	@echo "make estimate    ATE only (no refutation or maps)"
	@echo "make sensitivity ATE with identity second stage"
	@echo "make full        ATE, CATE, refutation and maps"
	@echo "Set INPUT=... OUTPUT=... N_JOBS=... as needed."

estimate:
	$(PYTHON) run_dml.py --input $(INPUT) --output-dir $(OUTPUT)_ate \
	  --learner $(LEARNER) --second-stage $(SECOND_STAGE) \
	  --grid-rows 4 --grid-cols 6 --scale-m 100 \
	  --no-cate --no-refute --no-maps

sensitivity:
	$(PYTHON) run_dml.py --input $(INPUT) --output-dir $(OUTPUT)_identity \
	  --learner $(LEARNER) --second-stage identity \
	  --grid-rows 4 --grid-cols 6 --scale-m 100 \
	  --no-cate --no-refute --no-maps

full:
	$(PYTHON) run_dml.py --input $(INPUT) --output-dir $(OUTPUT) \
	  --learner $(LEARNER) --second-stage $(SECOND_STAGE) \
	  --grid-rows 4 --grid-cols 6 --scale-m 100 --n-jobs $(N_JOBS) \
	  --n-placebo 50 --n-subsets 20 --refute-learner $(REFUTE_LEARNER) \
	  --country cyprus
