"""Optional bridge to the published KernelForge RMSNorm tuner cache."""

from pathlib import Path

import torch

from .model import rms_norm


class TunedNorm:
    def __init__(self, cache_path: Path) -> None:
        self.path = cache_path
        self.selections = {}
        self.selected_calls = 0
        self.fallback_calls = 0
        self._backend = None

    def _lookup(self, x: torch.Tensor):
        if self._backend is None:
            from kernelforge.kernels import get_operator
            from kernelforge.kernels.rmsnorm import rmsnorm
            from kernelforge.runtime.dispatch import select_config
            from kernelforge.tuning.cache import ConfigCache
            from kernelforge.tuning.config import Problem

            self._backend = (
                get_operator("rmsnorm"), rmsnorm, select_config, Problem, ConfigCache(self.path),
            )
        operator, rmsnorm, select, problem_type, cache = self._backend
        problem = problem_type.create("rmsnorm", x.dtype, rows=x.shape[0], cols=x.shape[1])
        selection = select(operator, problem, cache=cache, device=x.device)
        return (rmsnorm, selection.config) if selection.tuned else None

    def __call__(self, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        if x.device.type == "cuda" and x.dtype in (torch.float32, torch.float16, torch.bfloat16):
            key = (x.device, x.dtype, tuple(x.shape), eps)
            first = key not in self.selections
            try:
                chosen = self._lookup(x) if first else self.selections[key]
                if chosen is not None:
                    kernel, config = chosen
                    result = kernel(x.contiguous(), weight.contiguous(), eps=eps, config=config)
                    if not first or torch.allclose(
                        result, rms_norm(x, weight, eps),
                        rtol=1e-5 if x.dtype == torch.float32 else 1.5e-2,
                        atol=1e-5 if x.dtype == torch.float32 else 1.5e-2,
                    ):
                        self.selections[key] = chosen
                        self.selected_calls += 1
                        return result
                self.selections[key] = None
            except (ImportError, RuntimeError, ValueError):
                self.selections[key] = None
        self.fallback_calls += 1
        return rms_norm(x, weight, eps)
