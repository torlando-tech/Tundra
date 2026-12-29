"""CPU tests for `timings` translation in glimmer_serve.py. No model needed."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from glimmer_serve import Runner, timings_from_row


def row(**overrides):
    base = dict(tp="1", mode="graph", precision="a16", wire="stdio", prompt="IDS.json",
                n=100, cached_tokens=40, draft_tp=1, prefill=128, pp_s=0.25,
                setup_s=0.1, wall_s=2.35, seconds=2.0, tok_s=10.0, rounds=10,
                tau=2.0, ms=200.0)
    base.update(overrides)
    return base


class TimingsTest(unittest.TestCase):
    def test_runner_rate_and_old_keys(self):
        t = timings_from_row(row(), 100, 21)
        # Runner's tok_s: (generated - 1) / seconds, first token to last.
        self.assertEqual(t["predicted_per_second"], 10.0)
        self.assertEqual(t["predicted_per_token_ms"], 100.0)
        self.assertEqual(t["predicted_n"], 21)
        self.assertEqual(t["predicted_ms"], 2000.0)
        self.assertEqual(t["prompt_n"], 60)
        self.assertEqual(t["cache_n"], 40)
        self.assertEqual(t["prompt_per_second"], 240.0)
        self.assertEqual(t["draft_n_accepted"], 10)
        self.assertEqual(t["draft_rounds"], 10)
        self.assertNotIn("draft_n", t)
        # Old keys kept alongside the llama.cpp names.
        for key, value in (("pp_s", 0.25), ("seconds", 2.0), ("tok_s", 10.0),
                           ("cached_tokens", 40), ("rounds", 10), ("tau", 2.0),
                           ("ms", 200.0), ("prefill", 128), ("mode", "graph"),
                           ("prefill_ms", 250.0)):
            self.assertEqual(t[key], value)

    def test_one_token(self):
        t = timings_from_row(row(seconds=0.5, tok_s=0.0, rounds=1, tau=0.0), 100, 1)
        self.assertIsNone(t["predicted_per_second"])
        self.assertIsNone(t["predicted_per_token_ms"])
        self.assertEqual(t["predicted_n"], 1)
        self.assertNotIn("draft_n_accepted", t)
        self.assertEqual(t["tok_s"], 0.0)

    def test_full_cache_hit(self):
        t = timings_from_row(row(cached_tokens=100), 100, 5)
        self.assertEqual(t["prompt_n"], 0)
        self.assertEqual(t["cache_n"], 100)
        self.assertIsNone(t["prompt_per_second"])
        self.assertIsNone(t["prompt_per_token_ms"])
        self.assertEqual(t["prompt_ms"], 250.0)


class _Tok:
    def decode(self, ids, **kwargs):
        return ""


class _Format:
    tok = _Tok()

    def encode(self, messages, effort, policy=None, images=None):
        return [1, 2, 3, 4]


def stub_runner(final_row):
    runner = Runner.__new__(Runner)
    runner.args = SimpleNamespace(max_tokens=16, reasoning_effort="medium",
                                  capacity=8192, no_prompt_cache=False)
    runner.format = _Format()
    runner.vision = None
    runner.proc = SimpleNamespace(stdin=SimpleNamespace(write=lambda *a: None),
                                  poll=lambda: 1)
    runner.read = lambda: dict(final_row)
    return runner


class CompleteTest(unittest.TestCase):
    def test_non_stream(self):
        result = stub_runner(row(ids=[7, 8, 9])).complete(
            dict(messages=[dict(role="user", content="hi")]))
        self.assertEqual(result["timings"]["predicted_per_second"], 1.0)
        self.assertEqual(result["timings"]["tok_s"], 10.0)
        self.assertEqual(result["usage"]["prompt_tokens"], 4)
        self.assertEqual(result["usage"]["completion_tokens"], 3)

    def test_stream_without_include_usage(self):
        sent = []
        stub_runner(row(ids=[7, 8, 9])).complete(
            dict(messages=[dict(role="user", content="hi")], stream=True),
            send=sent.append)
        finish = [c for c in sent if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(len(finish), 1)
        self.assertIn("timings", finish[0])
        self.assertEqual(finish[0]["timings"]["predicted_per_second"], 1.0)
        self.assertFalse(any("usage" in c for c in sent))

    def test_stream_with_include_usage(self):
        sent = []
        stub_runner(row(ids=[7, 8, 9])).complete(
            dict(messages=[dict(role="user", content="hi")], stream=True,
                 stream_options=dict(include_usage=True)), send=sent.append)
        self.assertTrue(any("usage" in c and "timings" in c for c in sent))
        finish = [c for c in sent if c.get("choices") and c["choices"][0].get("finish_reason")]
        self.assertEqual(len(finish), 1)
        self.assertIn("timings", finish[0])


if __name__ == "__main__":
    unittest.main()
