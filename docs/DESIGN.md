# Atlas Compute design

## Decoder and storage

The decoder reads SafeTensors and implements the Llama forward pass: token embedding, RMSNorm, grouped-query attention with RoPE, SwiGLU and the output projection. It uses PyTorch's linear algebra and attention primitives. The Hugging Face model is an independent reference in validation, not the execution engine.

The cache stores fixed-size pages across all decoder layers. A sequence reserves pages before a forward pass, keeps its own page table and gives the pages back when it closes. Capacity is bounded, pages are reusable, and failing to reserve more space leaves the existing prefix intact. The pool retains backing storage until it is destroyed, so `live pages = 0` does not imply resident bytes are zero. This is a single-threaded pool; it does not coordinate concurrent workers, shared prefixes or request cancellation from an external service.

For `L` layers, `H` KV heads, head width `D`, token capacity `T` and `B` bytes per element, the storage is `2 × L × H × D × T × B`. Paging rounds each active prefix up to a page boundary instead of allocating a full slot. The comparison keeps all three sequences open in one pool and records the increase in backing tensor bytes after each prefill. The fixed-slot baseline counts the size of a tensor with the same model dimensions and precision that reserves 512 tokens per sequence. Temporary copies made when gathering pages for attention are not counted.

## Validation

`make validate` loads the same local checkpoint into both the runtime and the Transformers reference. It checks all last-token logits within a tolerance and requires the greedy token ID to match at each of 12 generation steps per prompt. Fixed-length validation lets the comparison run across a page boundary even for a prompt that would normally stop earlier. The reference model is used only for validation; the CLI generates with the local decoder.

## Placement lab

The simulator takes a sequence of timestamped jobs and per-device profiles. Both policies filter by memory first and reserve one exclusive slot per device in arrival order. Round robin ignores duration when choosing a device; the profiled policy minimizes queued time plus predicted duration. Both use the same service times when computing results. It will reject work that no listed device can run, rather than pretend it finished.

In the fixture, profiles are assumed, not measured. The simulator has no device sharing, failures, network transfer, cold model load, profile error or continuous batching. It is independent of inference execution. A hardware study would replace those assumptions with measured profiles and use a separate workload for evaluation.
