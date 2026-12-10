"""Numerical comparison on fixed prompts and a matched KV-capacity comparison."""

import argparse
import hashlib
import json
import platform
from contextlib import ExitStack
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import __version__ as transformers_version

from .model import Llama

PROMPTS = (
    "The capital of France is",
    "A triangle has",
    "Prior to writing code, we checked the requirements and found",
)
NEW_TOKENS = 12
PAGE_TOKENS = 16
CONTEXT_LIMIT = 512
LIVE_LENGTHS = (31, 94, 257)
ATOL, RTOL = 2e-4, 2e-5


@torch.inference_mode()
def validate(path: Path) -> dict:
    model = Llama.load(path)
    reference = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    parity = []
    for prompt in PROMPTS:
        query = tokenizer.encode(prompt, add_special_tokens=False)
        tokens = []
        max_error = 0.0
        past = None
        # Fixed-length output exercises decoding across page boundaries, even
        # when production generation would have stopped on an end token.
        with model.pool(PAGE_TOKENS, CONTEXT_LIMIT // PAGE_TOKENS).sequence() as seq:
            for _ in range(NEW_TOKENS):
                actual = model.logits(query, seq, last_only=True)
                output = reference(torch.tensor([query]), past_key_values=past, use_cache=True)
                expected, past = output.logits[:, -1], output.past_key_values
                max_error = max(max_error, (actual - expected).abs().max().item())
                torch.testing.assert_close(actual, expected, atol=ATOL, rtol=RTOL)
                token = actual.argmax().item()
                if token != expected.argmax().item():
                    raise AssertionError(f"Greedy token differs on prompt {prompt!r}")
                tokens.append(token)
                query = [token]
        parity.append({"prompt": prompt, "greedy_token_ids": tokens, "max_abs_logit_error": max_error})

    cfg = model.config
    pool = model.pool(PAGE_TOKENS, len(LIVE_LENGTHS) * CONTEXT_LIMIT // PAGE_TOKENS)
    token_stream = tokenizer.encode("The small book is on the table.", add_special_tokens=False)
    layers, heads, width = cfg.cache_shape
    contiguous = torch.empty((len(LIVE_LENGTHS), layers, 2, heads, CONTEXT_LIMIT, width), dtype=model.dtype)
    prefix_bytes = []
    with ExitStack() as stack:
        for i, length in enumerate(LIVE_LENGTHS):
            seq = stack.enter_context(pool.sequence())
            ids = (token_stream * ((length + len(token_stream) - 1) // len(token_stream)))[:length]
            before = pool.resident_bytes
            model.logits(ids, seq, last_only=True)
            slot = contiguous[i]
            prefix_bytes.append({
                "tokens": length,
                "paged_tensor_bytes": pool.resident_bytes - before,
                "static_tensor_bytes": slot.numel() * slot.element_size(),
            })
        paged_bytes = pool.resident_bytes
        live_pages = pool.live_pages
    with (path / "model.safetensors").open("rb") as weights:
        digest = hashlib.file_digest(weights, "sha256").hexdigest()
    return {
        "device": f"cpu ({platform.machine()})", "os": platform.platform(),
        "torch": torch.__version__, "transformers": transformers_version, "precision": "float32",
        "checkpoint_sha256": digest, "atol": ATOL, "rtol": RTOL, "greedy_parity": parity,
        "kv_capacity": {
            "simultaneous_prefix_lengths": LIVE_LENGTHS,
            "static_tokens_per_sequence": CONTEXT_LIMIT, "tokens_per_page": PAGE_TOKENS,
            "live_pages": live_pages, "paged_tensor_bytes": paged_bytes,
            "static_tensor_bytes": contiguous.numel() * contiguous.element_size(),
            "per_prefix": prefix_bytes,
            "pages_in_use_after_close": pool.live_pages,
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    torch.set_num_threads(2)
    print(json.dumps(validate(parser.parse_args().checkpoint), indent=2))
