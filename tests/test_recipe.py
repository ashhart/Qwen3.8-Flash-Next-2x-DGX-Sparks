"""Offline checks. No SSH connection or GPUs needed."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "bench")]

import fetch
import node
import pair
import verify


class Recipe(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.args = argparse.Namespace(state=str(self.root), worker="user@192.0.2.2")
        self.pair = pair.Pair(self.args)

    def test_worker(self):
        for worker in ("-bad", "test host", "a/b", "user@node;echo"):
            with self.assertRaises(argparse.ArgumentTypeError):
                pair.worker_name(worker)
        self.assertEqual(pair.worker_name("worker-1"), "worker-1")

    def test_wrong_ports(self):
        for port in (0, 80, 65536, 29551):
            self.args.port = port
            with self.assertRaises(RuntimeError):
                pair.Pair(self.args)

    def test_rank_settings(self):
        for rank in (0, 1):
            opts = self.pair.nodes[rank]
            opts.update(link=dict(dev="test0", rails=["first", "second"]), root=str(self.root),
                        addr="192.0.2.1", profile=pair.PROFILE, identity="0" * 64)
            cmd = node.command(opts)
            for flag, value in [("--host", "127.0.0.1"), ("--context", "262144"), ("--tp", "2"),
                                ("--rank", str(rank)), ("--parallel", "1"), ("--prompt-cache-gib", "12"),
                                ("--drafter-bits", "0"), ("--port", "8888")]:
                self.assertEqual(cmd[cmd.index(flag) + 1], value)
            for key in ("TF_FLASHNEXT_BALANCED=1", "TF_FLASHNEXT_PACK=63", "TF_NVFP4_DECODE_WARPS=4",
                        "TF_FLASHNEXT_CHUNK=8192", "TF_FLASHNEXT_PROMPT_EXPERT_TILE=2", "NCCL_PROTO=Simple",
                        "TF_ROCE_HCA=first,second", "NCCL_IB_HCA==first:1,second:1"):
                self.assertIn(key, cmd)

    def test_partially_started_pair_stops(self):
        order = []

        def call(rank, action, **kw):
            order.append((rank, action))
            if rank == 0 and action == "start":
                raise RuntimeError("Start failed")

        with patch.object(self.pair, "call", side_effect=call), self.assertRaises(RuntimeError):
            self.pair.launch()
        self.assertEqual(order, [(1, "start"), (0, "start"), (0, "stop"), (1, "stop")])

    def test_preflight_precedes_setup(self):
        with patch.object(self.pair, "check", side_effect=RuntimeError), patch.object(self.pair, "install") as setup:
            with self.assertRaises(RuntimeError):
                self.pair.run("up")
            setup.assert_not_called()

    def test_cache_integrity(self):
        source = self.root / "payload"
        source.write_bytes(b"testing")
        file = self.root / "cache"
        with patch("subprocess.run") as run:
            def fake(args, **kwargs):
                Path(args[args.index("--output") + 1]).write_bytes(source.read_bytes())
                return subprocess.CompletedProcess(args, 0)
            run.side_effect = fake
            fetch.download("https://example.org/data", file, node.sha(source))
            fetch.download("https://example.org/data", file, node.sha(source))
            self.assertEqual(run.call_count, 1)
            with self.assertRaises(RuntimeError):
                fetch.download("https://example.org/data", file, "0" * 64)
            self.assertEqual(file.read_bytes(), b"testing")

    def test_resume(self):
        file = self.root / "cache"
        (self.root / "cache.part").write_bytes(b"abc")
        source = self.root / "payload"
        source.write_bytes(b"abcdef")

        def resume(args, **kw):
            self.assertEqual(args[args.index("-C") + 1], "-")
            with Path(args[args.index("--output") + 1]).open("ab") as f:
                f.write(b"def")
            return subprocess.CompletedProcess(args, 0)

        with patch("subprocess.run", side_effect=resume):
            fetch.download("https://example.org/data", file, node.sha(source), size=6)
        self.assertEqual(file.read_bytes(), source.read_bytes())

    def test_evidence(self):
        data = json.loads((ROOT / "bench/results.json").read_text())
        _, mean, extra = verify.rates(data)
        self.assertEqual([round(mean[k], 2) for k in ("prose", "code")], [97.4, 169.73])
        self.assertEqual([round(extra[k], 2) for k in ("prose", "code")], [97.46, 170.57])
        for key, changed in [("output_sha256", "0" * 64), ("cached", -1), ("cached", 39), ("count", 399),
                             ("draft", False), ("request_hash", "0" * 64)]:
            sample = data["launches"][1]["timed"][0]
            old, sample[key] = sample[key], changed
            with self.assertRaises(ValueError):
                verify.rates(data)
            sample[key] = old
        data["prefill"][0]["sample"]["cached"] = 1
        with self.assertRaises(ValueError):
            verify.rates(data)
        data["prefill"][0]["sample"]["cached"] = 0
        data["launches"].pop()
        with self.assertRaises(ValueError):
            verify.rates(data)


if __name__ == "__main__":
    unittest.main()
