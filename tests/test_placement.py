import unittest

from atlas_compute.placement import GPU, Job, simulate


class PlacementTests(unittest.TestCase):
    def test_fitting_jobs_use_exclusive_time_slots_and_oversize_is_rejected(self):
        gpus = [GPU("small", 8, {"decode": 100}), GPU("large", 16, {"decode": 20})]
        trace = [Job(0, "decode", 8), Job(1, "decode", 12), Job(2, "decode", 20)]
        baseline = simulate(gpus, trace, "round_robin")
        profiled = simulate(gpus, trace, "profiled")
        self.assertEqual(baseline["placements"][0]["gpu"], "small")
        self.assertEqual(profiled["placements"][0]["gpu"], "large")
        self.assertEqual(profiled["placements"][1]["start_ms"], 20)
        self.assertEqual(profiled["rejected"], 1)
        self.assertLess(profiled["p99_completion_ms"], baseline["p99_completion_ms"])

    def test_profiled_can_choose_a_slower_device_if_fast_one_is_queued(self):
        gpus = [GPU("fast", 8, {"decode": 20}), GPU("idle", 8, {"decode": 30})]
        result = simulate(gpus, [Job(0, "decode", 8), Job(2, "decode", 8)], "profiled")
        self.assertEqual(result["placements"][1]["gpu"], "idle")
