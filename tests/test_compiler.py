import unittest

import torch
from torch import nn

from atlas_compute.compiler import Program, Value, optimize
from atlas_compute.compiler_demo import Projection


class CompilerTests(unittest.TestCase):
    def test_native_projection_with_tail_dimensions_and_broadcast(self):
        shapes = ((17, 19), (19, 23), (23,))
        generator = torch.Generator().manual_seed(19)
        args = [torch.randn(s, generator=generator) for s in shapes]
        model = Projection()
        program = Program(model, shapes)
        self.assertEqual(program.original_ops, 5)
        self.assertEqual(len(program.stages), 2)
        torch.testing.assert_close(program.native()(*args), model(*args))

    def test_scratch_reused_only_after_last_reader(self):
        class Chain(nn.Module):
            def forward(self, x, w):
                a = x @ w
                b = a @ w
                c = b @ w
                return c @ w

        model = Chain()
        program = Program(model, ((3, 3), (3, 3)))
        self.assertEqual(len(program.scratch), 2)
        x = torch.arange(9, dtype=torch.float32).reshape(3, 3)
        w = torch.tensor([[1., 0, 0], [0, 1, 1], [1, 0, 1]])
        torch.testing.assert_close(program.native()(x, w), model(x, w), rtol=0, atol=0)

    def test_rejects_broadcast_that_cannot_be_indexed_by_the_kernel(self):
        class Broadcast(nn.Module):
            def forward(self, x, y):
                return x + y

        with self.assertRaisesRegex(ValueError, "result exceeds"):
            Program(Broadcast(), ((50_000, 1), (1, 50_000)))

    def test_constant_folding_and_duplicate_elimination(self):
        graph = {
            "x": Value("x", "input", (), (2,)),
            "a": Value("a", "constant", (), (), 2.0),
            "b": Value("b", "constant", (), (), 3.0),
            "c": Value("c", "mul", ("a", "b"), ()),
            "d": Value("d", "add", ("x", "c"), (2,)),
            "e": Value("e", "add", ("x", "c"), (2,)),
            "f": Value("f", "mul", ("d", "e"), (2,)),
        }
        compiled, output = optimize(graph, "f")
        self.assertEqual(compiled["c"].literal, 6.0)
        self.assertEqual(set(compiled), {"x", "c", "d", "f"})
        self.assertEqual(compiled[output].args, ("d", "d"))

    def test_incompatible_inputs_fail_before_emitting_code(self):
        with self.assertRaisesRegex(ValueError, "compatible matrices"):
            Program(Projection(), ((2, 4), (3, 5), (5,)))

        program = Program(Projection(), ((2, 4), (4, 5), (5,))).native()
        args = (torch.zeros(4, 2).t(), torch.zeros(4, 5), torch.zeros(5))
        with self.assertRaisesRegex(ValueError, "contiguous"):
            program(*args)
