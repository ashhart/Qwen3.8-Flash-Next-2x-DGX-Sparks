# Reproducing the single-client measurements

[Back to the recipe](README.md) · [Measurements](bench/results.json) · [Client](bench/run.py) · [Verifier](bench/verify.py)

Two Linux GB10 systems with 128 GB unified memory each used a direct ConnectX-7 link, TP2 and two RoCE rails. Both ranks ran the same native TensorFold binary. The build used Zig 0.17.0, CUDA 13.0.88 and NCCL 2.30.7. The head served one request at a time with a 262,144-token window and no retained prompt cache. The measured pair read the same checkpoint via local disk and a read-only mount. A default installation copies the weights to each host.

## Confirmation runs

The binary and [execution settings](profile.json) were fixed before two independent restarts of both ranks. The headline averages the two launch medians for each task. Values below are rounded after calculation.

| Launch | Prose trials, tok/s | Median | Python trials, tok/s | Median |
|---|---|---:|---|---:|
| 1 | 95.52, 97.14, 97.81 | 97.14 | 169.52, 170.62, 171.59 | 170.62 |
| 2 | 95.38, 97.20, 97.68 | 97.20 | 168.62, 169.04, 171.15 | 169.04 |
| **Mean of medians** | | **97.17** | | **169.83** |

The [WeCodePixels reference](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark/tree/d95d76871c91249c6cbbf7e24d46738547abcc54#8-against-16-sequences) is **97 prose and 159 Python tok/s**, using their capacity-16 configuration at one active request. Their [FP8 conversion](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark/blob/d95d76871c91249c6cbbf7e24d46738547abcc54/fp8dense/fp8dense-nvidia.py) changes dense target precision. Our exact-output checks compare against the original NVIDIA NVFP4 target decoded with speculation off. They do not compare the two implementations’ output tokens.

Both workloads informed the search. The search included 455 single prose trials and six settings repeated on both tasks. No search results enter the two-launch average. The prose margin is too small to establish a repeatable lead over a rounded result from other hardware. These figures do not measure multi-user throughput, prompt processing or end-to-end agent speed.

### Additional observations after warm-up

After the two confirmation launches, seven more requests per task ran on the second server. These observations are separate from the headline.

| Task | Seven measurements, tok/s | Median |
|---|---|---:|
| Prose | 98.06, 98.52, 97.63, 97.76, 98.21, 98.18, 98.33 | 98.18 |
| Python | 171.72, 171.69, 169.74, 170.35, 172.26, 170.85, 169.83 | 170.85 |

## Run the benchmark

Use the head with no competing traffic. The [prompt loader](bench/client.py) checks the SHA-256 of [MiaAI-Lab’s sparkDash definitions](https://github.com/MiaAI-Lab/sparkDash/blob/6e2a394757f705ee56bff66f844345789bf60b1d/src/shared/llmPrompts.js) and parses strings without running JavaScript. It uses the hash-map prose question and the first Python task.

```bash
./qwen bench
```

For the two-launch procedure, start with a fresh pair and save one file per launch. Change the SSH target, port or model path if needed.

```bash
./qwen up user@192.0.2.2
python3 -B bench/run.py --port 8888 --out bench-local-1.json
./qwen down
./qwen up user@192.0.2.2
python3 -B bench/run.py --port 8888 --out bench-local-2.json
```

The client runs two 32-token warm-ups and four plain controls. It compares two sampled drafts with their plain controls at temperature 0.7, seed 1234 and 48 tokens. It then collects three 400-token responses per task in alternating task order, using greedy decoding, thinking disabled and EOS ignored. It rejects incomplete streams, any prefix hit, reasoning tokens, wrong draft activity or a token mismatch. Each timed request must match the recorded request digest. The rate is 399 divided by elapsed seconds between the first and last nonempty text events. This excludes time to first token.

A different engine build or hardware may produce different tokens. Treat a mismatch as a failed replication and investigate before comparing speed. Do not replace the recorded reference to make a test pass.

## Check the records offline

```bash
python3 -B bench/verify.py
python3 -B -m unittest discover -s tests
```

The verifier recomputes the medians, checks the settings digest and matching executable digests, and compares token digests against plain decoding. The public records contain counts, timings and SHA-256 digests. Output digests use the UTF-8 bytes of Python’s default `json.dumps(token_ids)`. Request digests use the serialized HTTP request body. These records let readers check internal consistency. Repeating the live test is the way to independently measure throughput.

The selected build also matched plain output IDs with speculation on and off across 12 additional prompts, including two sampled prompts. Topics included storage, calibration, Python, Rust, travel, SQL, graphs, TypeScript, translation, Go and two code reviews. Those additional checks and the prefill tests used the selected binary before the two confirmation launches.

| Cold input tokens | Prefill tok/s | Time to first token |
|---:|---:|---:|
| 2,048 | 1,915 | 1.07 s |
| 8,192 | 1,968 | 4.16 s |
| 32,768 | 1,954 | 16.77 s |
| 65,536 | 1,918 | 34.16 s |

Each prefill observation used four greedy completion tokens and a fresh prefix. The prompt and output IDs matched the earlier control at each length. The advertised context limit is a server setting. These observations stop at 65,536 input tokens.

## Build provenance

- TensorFold base [d83e12cc](https://github.com/ashhart/TensorFold/tree/d83e12cc5f76c056a8fb2db1420e984fe11405d3), patched Git tree `81731f511c9d978cad3577854e3a2ff151200833`.
- The recorded executable and profile digests are in [results.json](bench/results.json). The measured engine was linked incrementally. The installer builds from clean source and checks the patched tree before compiling. A locally linked executable may have a different digest.
- [Model pins](models.json) list the exact file sizes and hashes. Both ranks verify every file before start. Target precision stays unchanged. The MXFP8 conversion and shortlist apply to the drafter.
- The recipe is experimental. It does not qualify longer contexts, general output identity, other accelerators or multi-request performance. With thinking disabled the automatic tool-call check passed 1/3 cases. Four follow-up checks with thinking enabled or required tool choice passed.
