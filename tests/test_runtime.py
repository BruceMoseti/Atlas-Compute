import tempfile
import unittest
from pathlib import Path

import torch
from transformers import LlamaConfig as ReferenceConfig
from transformers import LlamaForCausalLM

from atlas_compute.generate import greedy_tokens
from atlas_compute.kernels import TunedNorm
from atlas_compute.model import Llama, rms_norm


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(13)
        cls.directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.directory.cleanup)
        config = ReferenceConfig(
            vocab_size=64, hidden_size=48, intermediate_size=72, num_attention_heads=4,
            num_key_value_heads=2, num_hidden_layers=2, max_position_embeddings=48,
            tie_word_embeddings=True,
        )
        config._attn_implementation = "eager"
        cls.reference = LlamaForCausalLM(config).eval()
        cls.reference.save_pretrained(cls.directory.name)
        cls.runtime = Llama.load(Path(cls.directory.name))

    @torch.inference_mode()
    def test_prefill_and_incremental_logits_match_reference_across_pages(self):
        tokens = [1, 10, 11, 17, 22, 18, 20]
        expected = self.reference(torch.tensor([tokens]), use_cache=False).logits.squeeze(0)
        with self.runtime.pool(2, 8).sequence() as seq:
            actual = torch.cat([
                self.runtime.logits(tokens[:3], seq),
                self.runtime.logits(tokens[3:5], seq),
                self.runtime.logits(tokens[5:], seq),
            ])
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)

    def test_release_reuses_pages_without_leaking_another_requests_keys(self):
        pool = self.runtime.pool(2, 4)
        with pool.sequence() as first, pool.sequence() as other:
            self.runtime.logits([1, 2, 3], first)
            reference = self.runtime.logits([1, 6, 4], other)[-1]
            self.assertEqual(pool.live_pages, 4)
        self.assertEqual(pool.live_pages, 0)
        high_water = pool.resident_bytes
        with pool.sequence() as reused:
            logits = self.runtime.logits([1, 6, 4], reused)[-1]
            torch.testing.assert_close(logits, reference)
        self.assertEqual(pool.resident_bytes, high_water)

    def test_capacity_failure_leaves_existing_sequence_usable(self):
        pool = self.runtime.pool(2, 1)
        with pool.sequence() as seq:
            self.runtime.logits([1], seq)
            with self.assertRaises(MemoryError):
                self.runtime.logits([5, 6], seq)
            self.assertEqual(seq.length, 1)
            self.runtime.logits([2], seq)
            self.assertEqual(seq.length, 2)

    def test_first_stop_token_is_not_emitted(self):
        prompt = [1, 9, 5]
        with self.runtime.pool(2, 8).sequence() as seq:
            stop = self.runtime.logits(prompt, seq, last_only=True).argmax().item()
        with self.runtime.pool(2, 8).sequence() as seq:
            self.assertEqual(list(greedy_tokens(self.runtime, seq, prompt, 3, {stop})), [])

    def test_kernelforge_option_falls_back_on_cpu_without_loading_cuda(self):
        adapter = TunedNorm(Path("not-needed-on-cpu.json"))
        values, weight = torch.randn(3, 48), torch.ones(48)
        torch.testing.assert_close(adapter(values, weight, 1e-5), rms_norm(values, weight, 1e-5))
        self.assertEqual((adapter.selected_calls, adapter.fallback_calls), (0, 1))
