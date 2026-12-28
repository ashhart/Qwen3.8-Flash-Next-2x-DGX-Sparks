#!/usr/bin/env python3
"""Replay one complete launch on a running pair. Logs only statistics and digests."""
import argparse
import json
from pathlib import Path
from statistics import median
import tempfile
import urllib.request

import client
from verify import same, need

SOURCE = ("https://raw.githubusercontent.com/MiaAI-Lab/sparkDash/"
          "6e2a394757f705ee56bff66f844345789bf60b1d/src/shared/llmPrompts.js")
ROOT = Path(__file__).resolve().parent


def benchmark(args, prompts):
    saved = json.loads((ROOT / "results.json").read_text())
    refs = {(r["name"], r["temperature"]): r for r in saved["plain"]}
    wire = {r["name"]: r["request_hash"] for r in saved["launches"][0]["timed"]}
    plain, rows = {}, []

    def measure(k, t, n, draft, phase):
        row = client.run(args, k, prompts[k], n, draft, t)
        ids = row["ids"]
        ref = refs[k, t]
        if phase == "warm":
            need(row["prompt"] == ref["prompt"], "wrong prompt count")
        else:
            same(row, ref)
            if not draft:
                plain[k, t] = ids
            else:
                need(plain[k, t] == ids, f"{k} tokens differ from current plain decode")
        if phase == "rate":
            need(row["request_hash"] == wire[k], "timing request differs")
        rows.append(dict(phase=phase, **{a: b for a, b in row.items() if a != "ids"}))
        print(f"{phase:8} {k:6} {row['tok_s']:7.2f} tok/s", flush=True)
        return row["tok_s"]

    for k in prompts:
        measure(k, 0., 32, True, "warm")
    for k in prompts:
        measure(k, 0., 400, False, "control")
        measure(k, 0.7, 48, False, "control")
    for k in prompts:
        measure(k, 0.7, 48, True, "sampled")
    speeds = {k: [] for k in prompts}
    for i in range(3):
        for k in (list(prompts) if i % 2 == 0 else list(prompts)[::-1]):
            speeds[k].append(measure(k, 0., 400, True, "rate"))
    for k, values in speeds.items():
        print(f"{k} median {median(values):.3f} tok/s, WeCodePixels published {client.TARGET[k]}")
    print("Plain and speculative token IDs agree, including seeded samples.")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--prompts", type=Path, help="local copy of the pinned llmPrompts.js")
    parser.add_argument("--out", type=Path, help="new JSON file to save timing records")
    args = parser.parse_args()
    args.model = "Qwen3.8-Flash-Next"
    if args.prompts:
        prompts = client.prompts(args.prompts)
    else:
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "llmPrompts.js"
            with urllib.request.urlopen(SOURCE, timeout=30) as res:
                f.write_bytes(res.read(1 << 20))
            prompts = client.prompts(f)
    rows = benchmark(args, prompts)
    if args.out:
        with args.out.open("x") as f:
            json.dump(rows, f, indent=2)
            f.write("\n")


if __name__ == "__main__":
    main()
