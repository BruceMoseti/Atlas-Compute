"""Bounded, reusable storage for each sequence's attention keys and values."""

from contextlib import contextmanager
from typing import Self

import torch


class KVPool:
    def __init__(self, page_tokens: int, max_pages: int, model_shape: tuple[int, int, int],
                 *, device: torch.device, dtype: torch.dtype) -> None:
        if page_tokens < 1 or max_pages < 1:
            raise ValueError("page size and capacity must be positive")
        layers, heads, width = model_shape
        self.page_tokens = page_tokens
        self.max_pages = max_pages
        self.device, self.dtype = device, dtype
        self.shape = (layers, 2, heads, page_tokens, width)
        self._pages: list[torch.Tensor] = []
        self._free: list[int] = []

    @property
    def resident_bytes(self) -> int:
        return sum(page.numel() * page.element_size() for page in self._pages)

    @property
    def live_pages(self) -> int:
        return len(self._pages) - len(self._free)

    def acquire(self, count: int) -> list[int]:
        if self.live_pages + count > self.max_pages:
            raise MemoryError("KV cache page budget exceeded")
        new_pages = [
            torch.empty(self.shape, device=self.device, dtype=self.dtype)
            for _ in range(max(0, count - len(self._free)))
        ]
        start = len(self._pages)
        reused = [self._free.pop() for _ in range(count - len(new_pages))]
        self._pages.extend(new_pages)
        return reused + list(range(start, len(self._pages)))

    def sequence(self) -> "Sequence":
        return Sequence(self)


class Sequence:
    def __init__(self, pool: KVPool) -> None:
        self.pool = pool
        self._blocks: list[int] = []
        self.length = 0
        self.closed = False

    @contextmanager
    def reserve(self, tokens: int):
        if self.closed or tokens < 1:
            raise ValueError("cannot append to this sequence")
        size = self.pool.page_tokens
        needed = (self.length + tokens + size - 1) // size
        previous_blocks = len(self._blocks)
        self._blocks.extend(self.pool.acquire(needed - previous_blocks))
        try:
            yield self.length
        except BaseException:
            self.pool._free.extend(self._blocks[previous_blocks:])
            del self._blocks[previous_blocks:]
            raise
        self.length += tokens

    def put(self, layer: int, start: int, k: torch.Tensor, v: torch.Tensor):
        size = self.pool.page_tokens
        end = start + k.shape[-2]
        views = []
        for index, block in enumerate(self._blocks):
            offset = index * size
            used = min(end - offset, size)
            write_from = max(start - offset, 0)
            page = self.pool._pages[block][layer]
            if write_from < used:
                lo, hi = offset + write_from - start, offset + used - start
                page[0, :, write_from:used].copy_(k[:, lo:hi])
                page[1, :, write_from:used].copy_(v[:, lo:hi])
            views.append(page[:, :, :used])
        keys_and_values = views[0] if len(views) == 1 else torch.cat(views, dim=-2)
        return keys_and_values.unbind(0)

    def close(self) -> None:
        self.pool._free.extend(self._blocks)
        self._blocks.clear()
        self.length = 0
        self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_):
        self.close()
