"""Compare Atlas-generated native stages with eager PyTorch."""

import argparse
import json

import torch
from torch import nn

from .compiler import Program


class Projection(nn.Module):
    def forward(self, x, weight, bias):
        x * 5.0  # Deliberately unused to demonstrate dead-code elimination.
        return torch.relu(x @ weight + bias) * 0.5


SHAPES = tuple(((m, k), (k, n), (n,)) for m, k, n in ((1, 3, 1), (17, 19, 23), (32, 48, 33), (65, 7, 64)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--emit-cuda", action="store_true")
    args = parser.parse_args()
    model = Projection()
    if args.emit_cuda:
        print(Program(model, SHAPES[1]).source(cuda=True), end="")
        return

    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA validation requires a physical NVIDIA GPU")
    torch.set_num_threads(1)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("highest")
    rng = torch.Generator().manual_seed(104)
    results = []
    for shapes in SHAPES:
        program = Program(model, shapes)
        native = program.native() if args.device == "cpu" else program.cuda()
        inputs = [torch.randn(shape, generator=rng).to(args.device) for shape in shapes]
        got, expected = native(*inputs), model(*inputs)
        torch.testing.assert_close(got, expected, atol=2e-5, rtol=2e-5)
        results.append({
            "input_shapes": shapes, "original_ops": program.original_ops, "native_stages": len(program.stages),
            "scratch_bytes": 4 * sum(program.scratch.values()),
            "max_absolute_error": (got - expected).abs().max().item(),
        })
    print(json.dumps({"device": args.device, "dtype": "float32", "cases": results}, indent=2))


if __name__ == "__main__":
    main()
