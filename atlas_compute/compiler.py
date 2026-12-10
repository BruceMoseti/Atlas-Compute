"""Static float32 FX subset, SSA passes, and native CPU/CUDA code generation."""

import ctypes
import math
import operator
import subprocess
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
from torch.fx import symbolic_trace

ELEMENTWISE = {"add", "mul", "relu"}
OPS = {operator.add: "add", operator.mul: "mul", operator.matmul: "matmul",
       torch.add: "add", torch.mul: "mul", torch.relu: "relu", torch.matmul: "matmul"}

CUDA_HEADER = """#ifdef __clang__
#define ATLAS_DEVICE __attribute__((device))
#define ATLAS_KERNEL __attribute__((global))
#define ATLAS_SHARED __attribute__((shared))
#define BLOCK (__nvvm_read_ptx_sreg_ctaid_x())
#define THREAD (__nvvm_read_ptx_sreg_tid_x())
#else
#define ATLAS_DEVICE __device__
#define ATLAS_KERNEL __global__
#define ATLAS_SHARED __shared__
#define BLOCK (blockIdx.x)
#define THREAD (threadIdx.x)
#endif
ATLAS_DEVICE static inline float atlas_relu(float x) { return x < 0 ? 0 : x; }

template <int M, int K, int N>
ATLAS_DEVICE void tiled(const float* a, const float* b, float* out) {
    ATLAS_SHARED float left[16][16], right[16][16];
    const int x = THREAD % 16, y = THREAD / 16;
    const int tiles = (N + 15) / 16;
    const int row = (BLOCK / tiles) * 16 + y, col = (BLOCK % tiles) * 16 + x;
    float sum = 0;
    for (int k = 0; k < K; k += 16) {
        left[y][x] = row < M && k+x < K ? a[row*K+k+x] : 0;
        right[y][x] = k+y < K && col < N ? b[(k+y)*N+col] : 0;
        __syncthreads();
        for (int p = 0; p < 16 && k+p < K; ++p) sum += left[y][p] * right[p][x];
        __syncthreads();
    }
    if (row < M && col < N) out[row*N+col] = sum;
}
"""


@dataclass(frozen=True)
class Value:
    name: str
    op: str
    args: tuple[str, ...]
    shape: tuple[int, ...]
    literal: float | None = None


def output_shape(op, shapes):
    if op == "matmul":
        a, b = shapes
        if len(a) != 2 or len(b) != 2 or a[1] != b[0]:
            raise ValueError("matmul requires compatible matrices")
        return (a[0], b[1])
    if op == "relu":
        return shapes[0]
    a, b = shapes
    result = []
    for x, y in zip((1,) * (2 - len(a)) + a, (1,) * (2 - len(b)) + b, strict=True):
        if x != y and min(x, y) != 1:
            raise ValueError("incompatible broadcast")
        result.append(max(x, y))
    rank = max(len(a), len(b))
    return tuple(result[2 - rank:])


def import_fx(module, shapes):
    values = {}
    inputs = []
    refs = {}

    def append(op, args, shape, literal=None):
        name = f"v{len(values)}"
        values[name] = Value(name, op, args, shape, literal)
        return name

    def operand(arg):
        if isinstance(arg, torch.fx.Node):
            return refs[arg]
        if type(arg) in (int, float):
            value = ctypes.c_float(arg).value
            if math.isfinite(value):
                return append("constant", (), (), value)
        raise ValueError("only finite numeric scalar literals are supported")

    for node in symbolic_trace(module).graph.nodes:
        if node.op == "placeholder":
            if len(inputs) == len(shapes):
                raise ValueError("missing input shape")
            shape = tuple(shapes[len(inputs)])
            if len(shape) > 2 or any(type(n) is not int or n < 1 for n in shape):
                raise ValueError("inputs need static positive shapes of rank at most two")
            if math.prod(shape) > (1 << 31) - 256:
                raise ValueError("input exceeds 32-bit kernel indexing")
            refs[node] = append("input", (), shape)
            inputs.append(refs[node])
        elif node.op == "output":
            if len(inputs) != len(shapes):
                raise ValueError("extra input shape")
            return values, tuple(inputs), operand(node.args[0])
        elif node.op == "call_function" and node.target in OPS and not node.kwargs:
            op = OPS[node.target]
            args = tuple(map(operand, node.args))
            if len(args) != (1 if op == "relu" else 2):
                raise ValueError(f"unsupported argument count for {op}")
            shape = output_shape(op, [values[a].shape for a in args])
            if math.prod(shape) > (1 << 31) - 256:
                raise ValueError("result exceeds 32-bit kernel indexing")
            refs[node] = append(op, args, shape)
        else:
            raise ValueError(f"unsupported FX operation: {node.op} {node.target}")
    raise ValueError("graph has no output")


def optimize(values, output):
    unique, refs, rewritten = {}, {}, {}
    for name, value in values.items():
        args = tuple(refs[arg] for arg in value.args)
        op, immediate = value.op, value.literal
        if op in ELEMENTWISE and all(rewritten[a].op == "constant" for a in args):
            operands = [rewritten[a].literal for a in args]
            calculate = {"add": operator.add, "mul": operator.mul, "relu": lambda x: max(x, 0.0)}[op]
            folded = ctypes.c_float(calculate(*operands)).value
            if math.isfinite(folded):
                op, args, immediate = "constant", (), folded
        # Preserve literal bit patterns, including signed zero.
        key = op, args, None if immediate is None else immediate.hex()
        if op != "input" and key in unique:
            refs[name] = unique[key]
        else:
            refs[name] = name
            rewritten[name] = Value(name, op, args, value.shape, immediate)
            unique[key] = name
    output = refs[output]
    live = {output}
    for value in reversed(rewritten.values()):
        if value.name in live:
            live.update(value.args)
    return {name: v for name, v in rewritten.items() if name in live or v.op == "input"}, output


@dataclass(frozen=True)
class Stage:
    name: str
    args: tuple[str, ...]
    size: int
    storage: str
    body: str


class Program:
    def __init__(self, module, shapes):
        original, self.inputs, self.output = import_fx(module, shapes)
        self.values, self.output = optimize(original, self.output)
        self.original_ops = sum(v.op not in ("input", "constant") for v in original.values())
        uses = Counter(arg for v in self.values.values() for arg in v.args)
        inline = {v.name for v in self.values.values()
                  if v.op in ELEMENTWISE and uses[v.name] == 1 and v.name != self.output}
        # A matmul needs random access, so its inputs must be materialized.
        inline.difference_update(a for v in self.values.values() if v.op == "matmul" for a in v.args)
        roots = [v for v in self.values.values() if v.op not in ("input", "constant") and v.name not in inline]
        if not roots or roots[-1].name != self.output:
            raise ValueError("output must be a computed tensor")
        self.stages, self.scratch = self._plan(roots, inline)

    def _plan(self, roots, inline):
        def index_for(shape, result):
            if shape == result:
                return "i"
            if not shape or math.prod(shape) == 1:
                return "0"
            if len(shape) == 2 and shape[1] == 1:
                return f"(i / {result[-1]})"
            return f"(i % {result[-1]})"

        def dependencies(name):
            value = self.values[name]
            if value.op == "constant":
                return
            if name not in inline:
                yield name
            else:
                for arg in value.args:
                    yield from dependencies(arg)

        stage_args = [tuple(dict.fromkeys(dep for a in v.args for dep in dependencies(a))) for v in roots]
        last_use = {name: j for j, args in enumerate(stage_args) for name in args}
        slots, plan = {}, []
        for j, (root, args) in enumerate(zip(roots, stage_args, strict=True)):
            def expression(name, root_value=False):
                value = self.values[name]
                if value.op == "constant":
                    return value.literal.hex() + "f"
                if name not in inline and not root_value:
                    return f"{name}[{index_for(value.shape, root.shape)}]"
                terms = [expression(a) for a in value.args]
                if value.op == "relu":
                    return f"atlas_relu({terms[0]})"
                symbol = "+" if value.op == "add" else "*"
                return f"({terms[0]} {symbol} {terms[1]})"

            if root.op == "matmul":
                a, b = root.args
                inner = self.values[a].shape[1]
                columns = root.shape[1]
                body = (f"float value = 0.0f; for (int k=0; k<{inner}; ++k) "
                        f"value += {a}[(i/{columns})*{inner}+k] * {b}[k*{columns}+i%{columns}]; "
                        "out[i] = value;")
            else:
                body = f"out[i] = {expression(root.name, True)};"
            size = math.prod(root.shape)
            if root.name == self.output:
                slot = "output"
            else:
                slot = next((s for s, (n, old) in slots.items()
                             if n == size and last_use[old] < j), f"tmp{len(slots)}")
                slots[slot] = size, root.name
            plan.append(Stage(root.name, args, size, slot, body))
        return plan, {s: n for s, (n, _) in slots.items()}

    def source(self, *, cuda=False):
        lines = [CUDA_HEADER if cuda else "static inline float atlas_relu(float x) { return x < 0 ? 0 : x; }"]
        for j, stage in enumerate(self.stages):
            args = ", ".join([*(f"const float* {a}" for a in stage.args), "float* out"])
            node = self.values[stage.name]
            if cuda and node.op == "matmul":
                rows, cols = node.shape
                a, b = node.args
                inner = self.values[a].shape[1]
                body = f"tiled<{rows}, {inner}, {cols}>({a}, {b}, out);"
            elif cuda:
                body = f"int i = BLOCK*128+THREAD; if (i < {stage.size}) {{ {stage.body} }}"
            else:
                body = f"for (int i=0; i<{stage.size}; ++i) {{ {stage.body} }}"
            entry = "ATLAS_KERNEL " if cuda else ""
            lines.append(f'extern "C" {entry}void stage_{j}({args}) {{ {body} }}')
        return "\n".join(lines) + "\n"

    def native(self, compiler="clang++"):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "atlas.cpp"
            lib = Path(tmp) / "atlas.so"
            src.write_text(self.source())
            subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-O3", "-ffp-contract=off",
                            str(src), "-o", str(lib)], check=True)
            module = ctypes.CDLL(str(lib))

        def launch(index, tensors, size):
            function = getattr(module, f"stage_{index}")
            function.argtypes = [ctypes.c_void_p] * len(tensors)
            function.restype = None
            function(*(t.data_ptr() for t in tensors))

        return lambda *inputs: self._run(inputs, "cpu", launch)

    def cuda(self):
        import cupy

        module = cupy.RawModule(code=self.source(cuda=True), options=("--std=c++17", "--fmad=false"))

        def run(*inputs):
            device = torch.cuda.current_device()
            with cupy.cuda.Device(device), cupy.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
                def launch(index, tensors, size):
                    node = self.values[self.stages[index].name]
                    if node.op == "matmul":
                        rows, cols = node.shape
                        blocks, threads = ((rows + 15) // 16) * ((cols + 15) // 16), 256
                    else:
                        blocks, threads = (size + 127) // 128, 128
                    arrays = tuple(cupy.from_dlpack(t.detach()) for t in tensors)
                    module.get_function(f"stage_{index}")((blocks,), (threads,), arrays)

                return self._run(inputs, "cuda", launch)

        return run

    def _run(self, inputs, kind, launch):
        if len(inputs) != len(self.inputs):
            raise ValueError("wrong input count")
        device = torch.device("cpu") if kind == "cpu" else torch.device("cuda", torch.cuda.current_device())
        for name, tensor in zip(self.inputs, inputs, strict=True):
            if (tensor.shape != self.values[name].shape or tensor.dtype != torch.float32
                    or tensor.device != device or not tensor.is_contiguous() or tensor.requires_grad
                    or tensor.is_neg()):
                raise ValueError("expected contiguous inference-only float32 tensors with compiled shapes and device")
        available = dict(zip(self.inputs, inputs, strict=True))
        storage = {name: torch.empty(n, dtype=torch.float32, device=device) for name, n in self.scratch.items()}
        output = torch.empty(self.values[self.output].shape, dtype=torch.float32, device=device)
        storage["output"] = output
        for j, stage in enumerate(self.stages):
            result = storage[stage.storage]
            launch(j, [*(available[a] for a in stage.args), result], stage.size)
            available[stage.name] = result
        return output
