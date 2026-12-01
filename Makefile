PY ?= python3
CFG ?= configs/quick.yaml
export PYTHONPATH := $(CURDIR)/src

.PHONY: install test quick full demo clean
install:        ## pip install -r requirements.txt && pip install -e .
	$(PY) -m pip install -r requirements.txt && $(PY) -m pip install -e .
test:           ## unit tests (~20 s)
	$(PY) -m pytest -q
quick:          ## reduced-scale run (single CPU: a few hours)
	$(PY) -m uadrive.cli all --config configs/quick.yaml
full:           ## the protocol in docs/protocol.md; JOBS=<cores> parallelises training
	$(PY) -m uadrive.cli train --config configs/default.yaml --jobs $(or $(JOBS),1)
	for s in collect validity intervene reducible report; do $(PY) -m uadrive.cli $$s --config configs/default.yaml || exit 1; done
demo:           ## interactive demo at http://localhost:8501
	$(PY) -m streamlit run demo/app.py
clean:
	rm -rf results models
