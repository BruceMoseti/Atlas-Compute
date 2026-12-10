import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from .generate import greedy_tokens
from .kernels import TunedNorm
from .model import Llama
from .placement import GPU, Job, simulate


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Atlas Compute inference and placement demos")
    commands = parser.add_subparsers(dest="command", required=True)
    generate = commands.add_parser("generate", help="greedy generation from local safetensors")
    generate.add_argument("--model", type=Path, required=True)
    generate.add_argument("--prompt", required=True)
    generate.add_argument("--new-tokens", type=int, default=24)
    generate.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    generate.add_argument("--threads", type=int, default=2)
    generate.add_argument("--page-tokens", type=int, default=16)
    generate.add_argument("--max-pages", type=int, default=32)
    generate.add_argument("--kernelforge-cache", type=Path)
    placement = commands.add_parser("placement", help="run the explicitly simulated GPU placement comparison")
    placement.add_argument("trace", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "placement":
            trace = json.loads(args.trace.read_text())
            gpus = [GPU(**gpu) for gpu in trace["gpus"]]
            jobs = [Job(**job) for job in trace["jobs"]]
            result = {
                "mode": "simulation", "profile_source": trace["profile_source"],
                **{p: simulate(gpus, jobs, p) for p in ("round_robin", "profiled")},
            }
        else:
            if args.threads < 1:
                raise ValueError("threads must be positive")
            if args.device == "cuda" and not torch.cuda.is_available():
                raise ValueError("no CUDA device is available")
            torch.set_num_threads(args.threads)
            norm = TunedNorm(args.kernelforge_cache) if args.kernelforge_cache else None
            model = Llama.load(args.model, device=args.device, norm=norm)
            tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
            prompt = tokenizer.encode(args.prompt, add_special_tokens=False)
            pool = model.pool(args.page_tokens, args.max_pages)
            with pool.sequence() as seq:
                output = list(greedy_tokens(model, seq, prompt, args.new_tokens, {tokenizer.eos_token_id}))
            result = {
                "device": args.device, "precision": "float32", "prompt_tokens": len(prompt),
                "token_ids": output, "completion": tokenizer.decode(output, skip_special_tokens=True),
                "kv_pool_resident_bytes": pool.resident_bytes, "kv_pages_in_use": pool.live_pages,
                "kernelforge_calls": norm.selected_calls if norm else 0,
                "torch_norm_calls": norm.fallback_calls if norm else None,
            }
        print(json.dumps(result, indent=2))
    except (OSError, ValueError, TypeError, KeyError, MemoryError) as exc:
        parser.exit(2, f"atlas-compute: {exc}\n")


if __name__ == "__main__":
    main()
