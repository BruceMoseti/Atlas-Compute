<div align="center">

# Atlas Compute

**A standalone Llama inference runtime that allocates attention cache in reusable pages.**

[Results](#cache-study) · [Demo](#demo) · [Architecture](#architecture) · [Run it](#run-it) · [Design notes](docs/DESIGN.md)

</div>

**Research question.** How much key/value (KV) cache space can a decoder save by allocating for tokens already seen, rather than reserving the whole context for every request? Does the new layout preserve the model's predictions across page boundaries?

Atlas Compute loads model weights and runs its own Llama forward pass with PyTorch primitives. It saves the attention keys and values of earlier tokens so it does not have to compute those projections again. Each sequence borrows pages from a bounded pool as it grows and returns them on close.

## Cache Study

Three sequences containing 31, 94, and 257 tokens stayed live in the same pool. The 16-token pages used **18.4 MB** of KV tensor storage. Reserving a fixed 512-token slot for each sequence would use **70.8 MB** at the same model dimensions and precision. That is **74% less KV storage** for this workload. The longest sequence saves less because it already uses more of its slot.

![KV tensor storage by prefix length: 31, 94, and 257 tokens use 1.5, 4.4, and 12.5 MB in pages versus 23.6 MB each in fixed slots.](results/kv-capacity.svg)

**Numerical check.** With the same SmolLM2-135M-Instruct weights and tokenizer in FP32 on an Apple M2 CPU, the runtime matched **36 of 36 greedy token IDs** across three prompts against the Transformers reference. The largest absolute logit difference was **5.34 × 10⁻⁵**. The [validation record](results/cpu-parity.json) contains the individual prompts, tokens, and byte counts.

The chart compares cache tensors only. It excludes weights, temporary attention tensors, and allocator overhead. It is not a memory-footprint or throughput benchmark.

## Demo

After [installing the dependencies and downloading the checkpoint](#run-it), run `make -s demo`. The model generates a continuation for `The capital of France is`. Selected fields from the [recorded output](results/demo.json):

```json
{
  "device": "cpu",
  "completion": " Paris. Paris is the largest city in",
  "kv_pool_resident_bytes": 737280,
  "kv_pages_in_use": 0
}
```

Zero live pages means the sequence has returned its pages. The pool retains that storage for reuse until the pool itself is destroyed.

## Architecture

```text
Prompt -> tokenizer -> Llama decoder -> text
                             |
                 read and append keys/values
                             |
                        KV page pool
```

| Decision | Why it matters |
| --- | --- |
| **Reuse the prefix, not the whole forward pass.** | [`model.py`](atlas_compute/model.py) implements the Llama forward pass with PyTorch primitives. Prefill computes the prompt's keys and values. Decoding appends the new projections; attention still reads the prior positions. |
| **Reserve before writing.** | [`cache.py`](atlas_compute/cache.py) bounds the page count. A failed reservation leaves the prefix intact. Closing a request returns pages for reuse, but the pool retains the backing memory. |
| **Page allocation is not paged attention.** | The runtime gathers page slices for standard PyTorch attention. Reuse and smaller reservations reduce stored KV tensors here; gathering still costs memory bandwidth. |
| **Check incremental output against a reference.** | [`validate.py`](atlas_compute/validate.py) compares last-token logits at prefill and at every decode step, not just the final text. |

### GPU placement lab

The [simulator](atlas_compute/placement.py) compares two policies on the same trace. Both discard placements that do not fit in device memory and assign exclusive device slots. Round robin rotates through fitting devices. Earliest predicted finish chooses the smallest `max(arrival, device free time) + profiled duration`, so an idle slower device can beat a busy faster one.

In the [eight-job fixture](results/placement-simulation.json), both policies complete seven jobs and reject one that cannot fit. Mean simulated wait is **56.3 ms** for round robin vs. **22.4 ms** for earliest finish. The profile durations are **assumed**, not measured. This shows how the policy makes decisions, not what a cluster will achieve.

## Run it

Use Python 3.12 and `make`. No separate scheduler or checkout is needed. The unit tests need no checkpoint download. `make model` fetches about 270 MB and checks the file hashes.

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

Use `python -m atlas_compute generate --help` for a custom prompt, token limit, or page budget. The placement experiment runs separately with `make simulation`; it does not dispatch inference jobs in the runtime.

## What is not measured yet

The cache is single-threaded and the demo decodes one sequence at a time. No continuous batching, physical GPU scheduling, or inference speedup is claimed. The next experiment would measure both memory and decode throughput across a range of context lengths. See the [design notes](docs/DESIGN.md) for the cache geometry and experimental limits.

**Sources:** [SmolLM2 checkpoint](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) (Apache 2.0, model files not included); [PagedAttention paper](https://arxiv.org/abs/2309.06180).
