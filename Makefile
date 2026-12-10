PYTHON ?= python3
MODEL := .artifacts/smollm2

.PHONY: test model demo validate simulation figure compiler-demo training

test:
	$(PYTHON) -m unittest discover -s tests

model:
	$(PYTHON) scripts/fetch_model.py

demo:
	$(PYTHON) -m atlas_compute generate --model $(MODEL) --prompt "The capital of France is" --new-tokens 8

validate:
	$(PYTHON) -m atlas_compute.validate $(MODEL)

simulation:
	$(PYTHON) -m atlas_compute placement examples/mixed_gpu_trace.json

figure:
	$(PYTHON) scripts/plot_cache.py

compiler-demo:
	$(PYTHON) -m atlas_compute.compiler_demo

training:
	$(PYTHON) -m atlas_compute.training
