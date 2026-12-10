# Atlas Compute design

## Execution boundary

Atlas knows about workers, leases, job completion and retry. It need not know how the tokenizer or cache works. The demo submits the local inference CLI to Atlas, waits for the real worker to report success, and reads its output. It uses the existing Atlas CPU and RAM fields, not fabricated GPU fields or a mock server. The Docker executor test is separate from this process job; it verifies that a worker can run a container, not that GPU inference runs in that container.

## Decoder and storage

The decoder reads SafeTensors and implements the Llama forward pass: token embedding, RMSNorm, grouped-query attention with RoPE, SwiGLU and the output projection. It uses PyTorch's linear algebra and attention primitives. The Hugging Face model is an independent reference in validation, not the execution engine.

The cache stores fixed-size pages across all decoder layers. A sequence reserves pages before a forward pass, keeps its own page table and gives the pages back when it closes. Capacity is bounded, pages are reusable, and failing to reserve more space leaves the existing prefix intact. The pool retains backing storage until it is destroyed, so `live pages = 0` does not imply resident bytes are zero. This is a single-threaded pool; it does not coordinate concurrent workers, shared prefixes or request cancellation from an external service.

For `L` layers, `H` KV heads, head width `D`, token capacity `T` and `B` bytes per element, the storage is `2 × L × H × D × T × B`. Paging rounds each active prefix up to a page boundary instead of allocating its full admission limit. The comparison uses identical model dimensions and a 512-token admission limit on all three prefixes. Temporary copies made when gathering pages for attention are not counted. `make validate` compares logits and greedy tokens and records the tensor capacity.

## Kernel selection

The optional `generate --device cuda --kernelforge-cache PATH` path reads the tuned RMSNorm configuration for the device, tensor shape and dtype via the published [KernelForge API](https://github.com/BruceMoseti/KernelO/tree/4b4dc768f2261f848aee76d1674fadd423fb230e). It uses PyTorch when there is no matching entry. The first result for a shape is compared to the PyTorch output before the tuned kernel is used on later calls. The tool does not launch tuning during inference. CPU fallback is tested; execution on CUDA is not yet verified.

## Placement lab

The simulator takes a sequence of timestamped jobs and per-device profiles. Both policies filter by memory first and reserve one exclusive slot per device in arrival order. Round robin ignores duration when choosing a device; the profiled policy minimizes queued time plus predicted duration. Both use the same service times when computing results. It will reject work that no listed device can run, rather than pretend it finished.

In the fixture, profiles are assumed, not measured. The simulator has no device sharing, failures, network transfer, cold model load, profile error or continuous batching. The next useful experiment is to replace assumed profiles with matched measured profiles and keep a held-out workload for evaluation. Only then compare tail latency and successful requests per second against a matched runtime such as vLLM.
