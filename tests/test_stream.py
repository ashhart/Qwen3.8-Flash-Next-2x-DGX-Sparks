"""Local protocol tests for the timing client. No GPU or downloads required."""
import io
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import client as bench


class TestStreaming(unittest.TestCase):
    def measure(self, ids=(1, 2), finish="length", thinking=False, drafted=1, cached=0, prompt=10, require_cold=False):
        events = [{"choices": [{"delta": {"content": c}}]} for c in "ab"]
        events.append({"choices": [{"finish_reason": finish, "delta": {}}],
                       "tensorfold": {"token_ids": ids, "enable_thinking": thinking},
                       "speculative": {"drafted": drafted}})
        events.append({"choices": [], "usage": {"prompt_tokens": prompt, "completion_tokens": 2,
                                                "prompt_tokens_details": {"cached_tokens": cached}}})
        wire = "".join("data: " + json.dumps(e) + "\n\n" for e in events)
        with patch("urllib.request.OpenerDirector.open", return_value=io.BytesIO(wire.encode())) as request:
            with patch("time.perf_counter", side_effect=[1, 4, 4.5]):
                row = bench.run(SimpleNamespace(port=8888, model="fixture"), "prose", "prompt", 2, True,
                                require_cold=require_cold)
        body = json.loads(request.call_args.args[0].data)
        self.assertTrue(body["ignore_eos"])
        self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
        return row

    def test_separate_prompt_and_decode_clocks(self):
        row = self.measure()
        self.assertEqual((row["ttft"], row["tok_s"]), (3, 2))
        cached_row = self.measure(cached=6, prompt=10)
        self.assertEqual(cached_row["cached"], 6)

    def test_incomplete_reply_is_not_a_measurement(self):
        with self.assertRaises(RuntimeError):
            self.measure(finish="stop")
        with self.assertRaises(ValueError):
            self.measure(ids=[1])
        with self.assertRaises(ValueError):
            self.measure(thinking=True)
        with self.assertRaises(ValueError):
            self.measure(drafted=0)
        with self.assertRaises(ValueError):
            self.measure(cached=1, require_cold=True)
        with self.assertRaises(ValueError):
            self.measure(cached=-1)
        with self.assertRaises(ValueError):
            self.measure(cached=10, prompt=10)


if __name__ == "__main__":
    unittest.main()
