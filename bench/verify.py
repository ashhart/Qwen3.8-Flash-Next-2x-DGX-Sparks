"""Recalculate the published comparison and check response digests offline."""
import hashlib
import json
import math
import re
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parent
TARGETS = {"prose": 97, "code": 159}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def same(r, ref):
    for field in ("name", "count", "temperature", "seed", "prompt", "output_sha256"):
        need(r[field] == ref[field], f"{r['name']} differs in {field}")
    need(ref["cached"] == 0, "plain reference cached")
    need(type(r["cached"]) is int and 0 <= r["cached"] < r["prompt"], "invalid cached count")
    need(all(re.fullmatch("[a-f0-9]{64}", r[k]) for k in ("output_sha256", "request_hash")), "missing digest")
    need(math.isfinite(r["tok_s"]) and r["tok_s"] > 0, "invalid timing")
    if not r["draft"]:
        need(r["request_hash"] == ref["request_hash"], "plain request changed")


def rates(data):
    need(hashlib.sha256((ROOT.parent / "profile.json").read_bytes()).hexdigest() == data["profile_sha256"],
         "Profile differs from measured settings")
    refs = {(r["name"], r["temperature"]): r for r in data["plain"]}
    need(len(data["plain"]) == len(refs) == 4, "reference matrix")
    wire = {}
    for k in TARGETS:
        for t, n in ((0.0, 400), (0.7, 48)):
            r = refs[k, t]
            need(not r["draft"] and r["count"] == n and r["seed"] == 1234, "plain reference")

    def series(samples, count):
        need(len(samples) == count * 2, "incomplete timing series")
        order = [task for i in range(count) for task in (list(TARGETS) if i % 2 == 0 else list(TARGETS)[::-1])]
        need([r["name"] for r in samples] == order, "unexpected task order")
        result = {}
        for k in TARGETS:
            group = [r for r in samples if r["name"] == k]
            need(len(group) == count, "wrong repetition count")
            for r in group:
                same(r, refs[k, 0])
                need(r["draft"] and r["request_hash"] == wire.setdefault(k, r["request_hash"]),
                     "draft request changed")
            result[k] = median(r["tok_s"] for r in group)
        return result

    launches = []
    need(len(data["launches"]) == 2, "need two fresh launches")
    for launch in data["launches"]:
        need(launch["engine"] == data["engine"], "binary changed")
        need(len(launch["controls"]) == 6, "incomplete controls")
        for k in TARGETS:
            control = [r for r in launch["controls"] if r["name"] == k]
            need(sorted((r["temperature"], r["draft"]) for r in control) ==
                 [(0., False), (0.7, False), (0.7, True)], "control matrix")
            for r in control:
                same(r, refs[k, r["temperature"]])
        launches.append(series(launch["timed"], 3))
    extra = series(data["repeats"], 7)
    need(len(data["additional"]) == len({x["reference"]["name"] for x in data["additional"]}) == 12,
         "additional tasks")
    for group in data["additional"]:
        ref = group["reference"]
        need(not ref["draft"] and sorted(r["draft"] for r in group["samples"]) == [False, True], "draft pair")
        for r in group["samples"]:
            same(r, ref)
    need([x["sample"]["prompt"] for x in data["prefill"]] == [2048, 8192, 32768, 65536], "prefill lengths")
    for x in data["prefill"]:
        need(x["sample"]["cached"] == x["reference"]["cached"] == 0, "prefill cache")
        for k in ("prompt", "input_hash", "output_sha256"):
            need(x["sample"][k] == x["reference"][k], "prefill mismatch")
    return launches, {k: mean(a[k] for a in launches) for k in TARGETS}, extra


if __name__ == "__main__":
    launches, headline, extra = rates(json.loads((ROOT / "results.json").read_text()))
    for k, target in TARGETS.items():
        print(f"{k:6}  launches {launches[0][k]:.3f}, {launches[1][k]:.3f}  "
              f"mean {headline[k]:.3f} vs {target}  seven repeats {extra[k]:.3f} tok/s")
    print("Recorded output digests agree across plain, speculative, seeded and long-input checks.")
