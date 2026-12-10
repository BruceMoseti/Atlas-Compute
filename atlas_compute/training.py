"""Train a causal transformer, interrupt a rank, and check exact DDP recovery."""

import argparse
import json
import os
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
import torch.multiprocessing as mp
from torch import nn
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict
from torch.nn.parallel import DistributedDataParallel as DDP

VOCAB = 64
CONTEXT = 16
BATCH = 8
STEPS = 6
SAVE_STEP = 2
INTERRUPT = 75


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.tokens = nn.Embedding(VOCAB, 32)
        self.position = nn.Parameter(torch.zeros(CONTEXT, 32))
        block = nn.TransformerEncoderLayer(32, 4, 64, dropout=0, batch_first=True, norm_first=True)
        self.layers = nn.TransformerEncoder(block, 1, enable_nested_tensor=False)
        self.head = nn.Linear(32, VOCAB)

    def forward(self, tokens):
        x = self.tokens(tokens) + self.position
        mask = torch.ones(CONTEXT, CONTEXT, device=x.device, dtype=torch.bool).triu(1)
        return self.head(self.layers(x, mask=mask, is_causal=True))


def checkpoint(model, optimizer, step, path, *, resume):
    weights, moments = get_state_dict(model, optimizer)
    state = {"weights": weights, "moments": moments, "step": torch.tensor(step)}
    if resume:
        dcp.load(state, checkpoint_id=path)
        set_state_dict(model, optimizer, model_state_dict=state["weights"],
                       optim_state_dict=state["moments"])
    else:
        if path.exists():
            raise FileExistsError(path)
        dist.barrier()
        dcp.save(state, checkpoint_id=path)
    return state["step"].item()


def worker(rank, ranks, device_kind, directory, phase):
    torch.set_num_threads(1)
    torch.manual_seed(281)
    device = torch.device("cpu") if device_kind == "cpu" else torch.device("cuda", rank)
    if device_kind == "cuda":
        torch.cuda.set_device(device)
    root = Path(directory)
    dist.init_process_group(
        "gloo" if device_kind == "cpu" else "nccl", init_method=(root / f"store-{phase}").as_uri(),
        rank=rank, world_size=ranks, timeout=timedelta(seconds=60),
    )
    try:
        model = DDP(Decoder().to(device), device_ids=[rank] if device_kind == "cuda" else None)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=False)
        saved = root / "checkpoint"
        start = checkpoint(model, optimizer, 0, saved, resume=True) if phase == "resume" else 0
        losses = []
        for step in range(start, STEPS):
            # Each rank sees a disjoint slice of a fixed, step-indexed global batch.
            rng = torch.Generator().manual_seed(4000 + step)
            initial = torch.randint(VOCAB, (BATCH, 1), generator=rng)
            batch = (initial + torch.arange(CONTEXT + 1)) % VOCAB
            local = batch.chunk(ranks)[rank].to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(local[:, :-1])
            loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), local[:, 1:].reshape(-1))
            loss.backward()
            optimizer.step()
            reduced = loss.detach().clone()
            dist.all_reduce(reduced, op=dist.ReduceOp.SUM)
            losses.append(reduced.item() / ranks)
            if phase == "interrupt":
                if step + 1 == SAVE_STEP:
                    checkpoint(model, optimizer, SAVE_STEP, saved, resume=False)
                elif step + 1 == SAVE_STEP + 1:
                    dist.barrier()
                    if rank == 0:
                        os._exit(INTERRUPT)
                    return
        if rank == 0:
            torch.save({"weights": model.module.state_dict(), "optimizer": optimizer.state_dict(),
                        "loss": losses, "start": start}, root / f"{phase}.pt")
    finally:
        dist.destroy_process_group()


def experiment(ranks, device):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for phase in ("baseline", "interrupt", "resume"):
            try:
                mp.spawn(worker, (ranks, device, directory, phase), nprocs=ranks)
            except mp.ProcessExitedException as exc:
                if phase != "interrupt" or exc.exit_code != INTERRUPT or exc.error_index != 0:
                    raise
            else:
                if phase == "interrupt":
                    raise AssertionError("rank did not exit")
        baseline, resumed = (torch.load(root / f"{phase}.pt", weights_only=True, map_location="cpu")
                             for phase in ("baseline", "resume"))
    if resumed["start"] != SAVE_STEP or len(resumed["loss"]) != STEPS - SAVE_STEP:
        raise AssertionError("resumed at the wrong training step")
    tolerance = {"rtol": 0, "atol": 0} if device == "cpu" else {"rtol": 1e-5, "atol": 1e-6}
    for key in ("weights", "optimizer"):
        torch.testing.assert_close(resumed[key], baseline[key], **tolerance)
    expected = baseline["loss"][SAVE_STEP:]
    torch.testing.assert_close(torch.tensor(resumed["loss"]), torch.tensor(expected), **tolerance)
    return {
        "device": device, "backend": "gloo" if device == "cpu" else "nccl", "ranks": ranks,
        "global_batch": BATCH, "tokens_per_sequence": CONTEXT, "steps": STEPS,
        "checkpoint_step": SAVE_STEP, "rank_0_exited_after_step": SAVE_STEP + 1,
        "resumed_losses": resumed["loss"], "uninterrupted_losses_after_checkpoint": expected,
        "max_final_weight_error": max((resumed["weights"][name] - value).abs().max().item()
                                      for name, value in baseline["weights"].items()),
        "optimizer_state_matches": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--ranks", type=int, choices=(2, 4), default=2)
    args = parser.parse_args()
    if args.device == "cuda" and (not dist.is_nccl_available() or torch.cuda.device_count() < args.ranks):
        parser.error(f"NCCL and {args.ranks} physical CUDA devices are required")
    print(json.dumps(experiment(args.ranks, args.device), indent=2))


if __name__ == "__main__":
    main()
