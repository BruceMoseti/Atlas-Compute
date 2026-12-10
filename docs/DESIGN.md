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

## Static tensor compiler

FX supplies the input trace, not the lowering. Each SSA value has a producing
operation and a static float32 shape. The subset is rank 0-2 addition,
multiplication and ReLU with broadcasting, and rank-2 matrix multiplication.
Functions with parameters must pass their weights as explicit inputs. Dynamic
shapes, autograd, arbitrary strides and multiple outputs are outside the subset.

The optimizer rewrites aliases during constant folding and common-subexpression
elimination, then walks dependencies backwards from the output for liveness.
A single-use elementwise chain is emitted as one expression unless a matmul
needs the intermediate for random access. Each materialized intermediate has
a last-reader stage; equal-sized scratch allocations are reused strictly
after that stage, never during it.

The CPU backend compiles a shared library and calls it on contiguous PyTorch
storage. The CUDA source uses one 16-by-16 shared-memory tile per GEMM block;
edge threads load zero and still participate in both barriers. The elementwise
epilogue uses a flat index. The CUDA execution path is distinct from the
offline PTX check and requires CuPy and a CUDA-enabled PyTorch. Run the
offline check with an NVPTX-enabled Clang, without needing a GPU:

```sh
python -m atlas_compute.compiler_demo --emit-cuda > /tmp/atlas-example.cu
clang++ -x cuda --cuda-device-only --cuda-gpu-arch=sm_80 \
  -Xclang -target-feature -Xclang +ptx70 -nocudainc -nocudalib \
  -std=c++17 -O3 -ffp-contract=off -S /tmp/atlas-example.cu -o /tmp/atlas-example.ptx
```

The recorded offline check uses LLVM Clang 22.1.8. This is a compiler
validation exercise, not a GEMM performance comparison against cuBLAS.

## Checkpoint experiment

Every training step derives its global batch from its step index, and dropout
is disabled, so the checkpoint needs the model, AdamW state and completed
step rather than per-rank RNG state. Each local rank sees a disjoint slice of
the batch. The launcher compares a continuous run with a separate run that
interrupts one process after a step past the on-disk checkpoint. Both
experiments use the same rank count. Recovery restarts the whole process
group; it does not recover in place or claim durability through host failure.
