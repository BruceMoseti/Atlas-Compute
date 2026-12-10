from collections.abc import Iterator

from .cache import Sequence
from .model import Llama


def greedy_tokens(
    model: Llama, cache: Sequence, prompt: list[int], new_tokens: int, stop: set[int]
) -> Iterator[int]:
    if new_tokens < 1 or len(prompt) + new_tokens - 1 > model.config.max_position_embeddings:
        raise ValueError("requested generation exceeds the model context or is empty")
    if len(prompt) + new_tokens - 1 > cache.pool.max_pages * cache.pool.page_tokens:
        raise MemoryError("prompt and output budget exceed the KV cache capacity")
    query = prompt
    for _ in range(new_tokens):
        logits = model.logits(query, cache, last_only=True)
        token = logits.argmax(dim=-1).item()
        if token in stop:
            break
        yield token
        query = [token]
