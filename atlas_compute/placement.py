"""Compare exclusive-device policies in a virtual-clock simulation."""

from dataclasses import dataclass
from itertools import pairwise


@dataclass(frozen=True)
class GPU:
    name: str
    capacity_mib: int
    profile_ms: dict[str, int]


@dataclass(frozen=True)
class Job:
    arrival_ms: int
    workload: str
    memory_mib: int


def simulate(gpus: list[GPU], jobs: list[Job], policy: str) -> dict:
    if (
        policy not in ("round_robin", "profiled") or not gpus or not jobs
        or len({gpu.name for gpu in gpus}) != len(gpus)
        or any(gpu.capacity_mib <= 0 or min(gpu.profile_ms.values(), default=0) <= 0 for gpu in gpus)
        or any(a.arrival_ms > b.arrival_ms for a, b in pairwise(jobs))
        or any(job.arrival_ms < 0 or job.memory_mib <= 0 for job in jobs)
    ):
        raise ValueError("use unique devices, positive sizes and profiles, and a sorted nonempty trace")
    free_at = [0] * len(gpus)
    cursor = 0
    rejected = 0
    rows = []
    for index, job in enumerate(jobs):
        fitting = [
            i for i, gpu in enumerate(gpus)
            if gpu.capacity_mib >= job.memory_mib and job.workload in gpu.profile_ms
        ]
        if not fitting:
            rejected += 1
            continue
        # Both policies reserve work in arrival order, including queued slots.
        # Only the profiled policy uses the duration estimate in its decision.
        if policy == "profiled":
            chosen = min(fitting, key=lambda i: (
                max(job.arrival_ms, free_at[i]) + gpus[i].profile_ms[job.workload], i
            ))
        else:
            chosen = min(fitting, key=lambda i: (i - cursor) % len(gpus))
            cursor = (chosen + 1) % len(gpus)
        start = max(job.arrival_ms, free_at[chosen])
        finish = start + gpus[chosen].profile_ms[job.workload]
        free_at[chosen] = finish
        rows.append({
            "job": index, "workload": job.workload, "gpu": gpus[chosen].name,
            "arrival_ms": job.arrival_ms, "start_ms": start, "finish_ms": finish,
        })
    completion = sorted(row["finish_ms"] - row["arrival_ms"] for row in rows)
    return {
        "completed": len(rows), "rejected": rejected,
        "mean_wait_ms": (sum(row["start_ms"] - row["arrival_ms"] for row in rows) / len(rows)) if rows else None,
        "p99_completion_ms": completion[(99 * len(rows) + 99) // 100 - 1] if rows else None,
        "placements": rows,
    }
