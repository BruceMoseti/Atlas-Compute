<div align="center">

# Atlas Compute

**A Llama inference runtime with a bounded KV cache, tested against Hugging Face and run as a real Atlas job.**

[Demo](#demo) · [Verified results](#verified-results) · [Architecture](#architecture) · [Run it](#run-it) · [Design notes](docs/DESIGN.md)

</div>

**The problem.** Short requests waste space when every request gets a cache sized for the maximum context. Atlas Compute reserves pages as the context grows, caps the pool, and checks its logits and greedy tokens against an independent implementation.

[Atlas](https://github.com/BruceMoseti/Atlas) queues and runs the inference job; the runtime runs the model. GPU placement is tested in a separate simulation, not in the live scheduler.

![On CPU the three test prefixes used 18.4 MB in reusable cache pages versus 70.8 MB in fixed 512-token slots.](results/kv-capacity.svg)

## Demo

After [building the Atlas binaries](#run-a-real-atlas-job) and downloading the checkpoint, the demo starts a scheduler and worker and submits a real inference job. Selected fields from the [captured output](results/atlas-inference.json):

```console
$ make -s atlas-demo
{
  "state": "SUCCEEDED",
  "executor": "process",
  "prompt": "The capital of France is",
  "inference": {
    "device": "cpu",
    "completion": " Paris. Paris is the largest city in",
    "kv_pages_in_use": 0
  }
}
```

`make demo` runs the same runtime directly, without Go, Docker, or a scheduler. The live Atlas integration runs the inference CLI in a process; the [Docker check](results/atlas-docker.json) is a separate job that exercises the container executor.

## Verified results

Apple M2 CPU, FP32, same SmolLM2-135M-Instruct weights and tokenizer. The Hugging Face implementation provides an independent reference; it does not run generation for Atlas Compute.

| Check | Result | Record |
| --- | --- | --- |
| Greedy decoding | All **36 tokens** matched across three prompts; largest absolute logit difference was **5.34 × 10⁻⁵**. | [Parity JSON](results/cpu-parity.json) |
| KV tensor storage | **18.4 MB paged vs. 70.8 MB fixed**, about **74% less** for live prefixes of 31, 94, and 257 tokens with a 512-token cap per request. | [Capacity JSON](results/cpu-parity.json) |
| Live Atlas process | Generated eight tokens; all KV pages returned to the pool when the request closed. | [Worker output](results/atlas-inference.json) |
| Live Atlas container | BusyBox job completed successfully through the Docker worker. | [Smoke test](results/atlas-docker.json) |

The baseline reserves the full context for every request. It is not Hugging Face's cache strategy or a comparison with vLLM. These numbers count **only KV tensor storage**, not weights, temporary attention tensors, or allocator overhead. Neither the token comparison nor the cache comparison is a speed benchmark.

## Architecture

```text
Live job:  Atlas scheduler -> worker -> inference CLI
           tokenizer -> Llama decoder <-> bounded KV page pool
                          |
                          +-> generated tokens -> job output

Lab:       job trace + assumed GPU profiles -> placement simulator
```

| Decision | Why it matters |
| --- | --- |
| **Reuse the prefix, not the whole forward pass.** | [`model.py`](atlas_compute/model.py) implements the Llama forward pass with PyTorch primitives. Prefill computes the prompt's keys and values. Decoding appends the new projections; attention still reads the prior positions. |
| **Reserve before writing.** | [`cache.py`](atlas_compute/cache.py) bounds the page count. A failed reservation leaves the prefix intact. Closing a request returns pages for reuse, but the pool retains the backing memory. |
| **Page allocation is not paged attention.** | The runtime gathers page slices for standard PyTorch attention. Reuse and smaller reservations reduce stored KV tensors here; gathering still costs memory bandwidth. |
| **Keep a reference for optional kernels.** | [`kernels.py`](atlas_compute/kernels.py) checks the first result for a tuned shape against PyTorch before reusing a [KernelForge](https://github.com/BruceMoseti/KernelO) configuration. The CPU fallback is tested; the CUDA path has not been verified on hardware. |

### GPU placement lab

The [simulator](atlas_compute/placement.py) compares two policies on the same trace. Both discard placements that do not fit in device memory and assign exclusive device slots. Round robin rotates through fitting devices. Earliest predicted finish chooses the smallest `max(arrival, device free time) + profiled duration`, so an idle slower device can beat a busy faster one.

In the [eight-job fixture](results/placement-simulation.json), both policies complete seven jobs and reject one that cannot fit. Mean simulated wait is **56.3 ms** for round robin vs. **22.4 ms** for earliest finish. The profile durations are **assumed**, not measured. This shows how the policy makes decisions, not what a cluster will achieve.

## Run it

Use Python 3.12 and `make`. The unit tests need no checkpoint download. `make model` fetches about 270 MB and checks the file hashes.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
```

For CPU-only Linux, install the CPU build of PyTorch first:

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
```

On macOS or after the Linux CPU install:

```sh
python -m pip install -r requirements.txt
make test
make model
make demo
make validate
make simulation
make -s figure | cmp - results/kv-capacity.svg
```

### Run a real Atlas job

Build from a separate Atlas checkout at the pinned commit. Use Go 1.22+.

```sh
git clone https://github.com/BruceMoseti/Atlas.git ../Atlas
git -C ../Atlas switch --detach 0d677f424d771bfb28fbaa7a2814146ac217c840
make atlas-binaries
make atlas-demo
make atlas-docker-test   # optional; needs a running Docker engine
```

`ATLAS_DIR` can point at another clean checkout of the same commit. The demo starts its own loopback-only scheduler and worker with a temporary database. The scheduler is not exposed to the public internet.

## What is not measured yet

Live jobs were verified on CPU. Atlas still schedules CPU and RAM, and the runtime does not implement continuous batching. The next useful comparison is to measure CUDA inference on identical weights, context lengths, and output lengths, then use those measured profiles for placement. See the [design notes](docs/DESIGN.md) for the cache formula and where the simulator diverges from live execution.

**Sources:** [SmolLM2 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) (Apache 2.0, model files not included); [PagedAttention paper](https://arxiv.org/abs/2309.06180).
