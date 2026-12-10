PYTHON ?= python3
MODEL := .artifacts/smollm2
ATLAS_DIR ?= ../Atlas
ATLAS_REV := 0d677f424d771bfb28fbaa7a2814146ac217c840

.PHONY: test model demo validate simulation atlas-binaries atlas-demo atlas-docker-test figure

test:
	$(PYTHON) -m unittest discover -s tests

model:
	$(PYTHON) scripts/fetch_model.py

demo:
	$(PYTHON) -m atlas_compute generate --model $(MODEL) --prompt "The capital of France is"

validate:
	$(PYTHON) -m atlas_compute.validate $(MODEL)

simulation:
	$(PYTHON) -m atlas_compute placement examples/mixed_gpu_trace.json

atlas-binaries:
	test "$$(git -C "$(ATLAS_DIR)" rev-parse HEAD)" = "$(ATLAS_REV)"
	test -z "$$(git -C "$(ATLAS_DIR)" status --porcelain --untracked-files=no)"
	mkdir -p .artifacts
	cd "$(ATLAS_DIR)" && go build -o "$(CURDIR)/.artifacts/atlas" ./cmd/atlas-cli
	cd "$(ATLAS_DIR)" && go build -o "$(CURDIR)/.artifacts/" ./cmd/atlas-server ./cmd/atlas-worker

atlas-demo:
	$(PYTHON) scripts/atlas_demo.py

atlas-docker-test:
	$(PYTHON) scripts/atlas_demo.py --docker-image busybox:1.37

figure:
	$(PYTHON) scripts/plot_cache.py
