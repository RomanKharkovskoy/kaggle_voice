SHELL := /bin/bash
.DEFAULT_GOAL := help
.ONESHELL:

PYTHON ?= python3
UV ?= uv
VENV ?= .venv
PY := $(VENV)/bin/python
COMPETITION ?= asr-2026-spoken-numbers-recognition-challenge
DATA_RAW ?= data/raw
CFG ?=
RUN_ID ?=
DECODER ?= beam+lm
ALPHA ?= 0.5
BETA ?= 0.0

.PHONY: help
help:
	@awk 'BEGIN {FS = ":.*?## "}; /^[a-zA-Z0-9_-]+:.*?##/ {printf "  \033[1;36m%-22s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST)

.PHONY: venv
venv:
	$(UV) venv --python 3.12 $(VENV)

.PHONY: install
install: venv
	$(UV) pip install --python $(PY) -e .

.PHONY: data
data:
	@mkdir -p $(DATA_RAW)
	kaggle competitions download -c $(COMPETITION) -p $(DATA_RAW)
	cd $(DATA_RAW) && for z in *.zip; do [ -f "$$z" ] && unzip -o "$$z" && rm "$$z"; done || true
	@echo "Data landed in $(DATA_RAW)"

.PHONY: manifests
manifests:
	$(PY) -m kaggle_voice.data.manifest

.PHONY: precache
precache:
	$(PY) scripts/precache_mp3.py

.PHONY: pseudo-label
pseudo-label:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(PY) -m kaggle_voice.inference.pseudo_label \
		--run-id $(RUN_ID) \
		--out data/interim/train_plus_pseudo.jsonl \
		--alpha $(ALPHA) --beta $(BETA)

.PHONY: ensemble-vote
ensemble-vote: 
	@test -n "$(RUN_IDS)" || (echo "set RUN_IDS='<r1> <r2> ...'"; exit 1)
	$(PY) -m kaggle_voice.inference.ensemble_vote \
		--run-ids $(RUN_IDS) --split $(or $(SPLIT),test) \
		$(if $(OUT),--out $(OUT),)

.PHONY: train
train:
	@test -n "$(CFG)" || (echo "set CFG=<config-name>"; exit 1)
	$(PY) -m kaggle_voice.training.train --config $(CFG)

.PHONY: predict-val
predict-val:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(PY) -m kaggle_voice.inference.predict --run-id $(RUN_ID) \
		--manifest ./data/interim/val.jsonl \
		--out experiments/$(RUN_ID)/preds_val.jsonl \
		--decoder $(DECODER) --alpha $(ALPHA) --beta $(BETA)

.PHONY: predict-test
predict-test:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(PY) -m kaggle_voice.inference.predict --run-id $(RUN_ID) \
		--manifest ./data/interim/test.jsonl \
		--out experiments/$(RUN_ID)/preds_test.jsonl \
		--decoder $(DECODER) --alpha $(ALPHA) --beta $(BETA)

.PHONY: submit
submit:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(PY) -m kaggle_voice.inference.submit --run-id $(RUN_ID) --competition $(COMPETITION)

.PHONY: eval
eval:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(PY) -m kaggle_voice.evaluation.evaluate --run-id $(RUN_ID)

.PHONY: score
score:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(PY) -m kaggle_voice.evaluation.evaluate --run-id $(RUN_ID) \
		--preds experiments/$(RUN_ID)/preds_val.jsonl

.PHONY: full-pipeline
full-pipeline:
	@test -n "$(RUN_ID)" || (echo "set RUN_ID=<run-id>"; exit 1)
	$(MAKE) predict-val RUN_ID=$(RUN_ID) DECODER=$(DECODER)
	$(MAKE) score RUN_ID=$(RUN_ID)
	$(MAKE) predict-test RUN_ID=$(RUN_ID) DECODER=$(DECODER)
	cp experiments/$(RUN_ID)/preds_test.jsonl experiments/$(RUN_ID)/preds.jsonl
	$(MAKE) submit RUN_ID=$(RUN_ID)
