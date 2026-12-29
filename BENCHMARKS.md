# Reproducing the single-client measurements

[Back to the recipe](README.md) · [Measurements](bench/results.json) · [Client](bench/run.py) · [Verifier](bench/verify.py)

Two Linux GB10 systems with 128 GB unified memory each used a direct ConnectX-7 link, TP2 and two RoCE rails. Both ranks ran the same native TensorFold binary. The build used Zig 0.17.0, CUDA 13.0.88 and NCCL 2.30.7. The head served one request at a time with a 262,144-token window and a 12 GiB prompt cache (`--prompt-cache-gib 12`). The measured pair read the same checkpoint via local disk and a read-only mount. A default installation copies the weights to each host.

## Confirmation runs

The binary and [execution settings](profile.json) were fixed before two independent restarts of both ranks. The headline averages the two launch medians for each task. Values below are rounded after calculation.

| Launch | Prose trials, tok/s | Median | Python trials, tok/s | Median |
|---|---|---:|---|---:|
| 1 | 97.68, 97.62, 97.21 | 97.62 | 170.70, 170.44, 169.57 | 170.44 |
| 2 | 95.92, 98.04, 97.18 | 97.18 | 167.85, 169.03, 170.30 | 169.03 |
| **Mean of medians** | | **97.40** | | **169.73** |

The [WeCodePixels reference](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark/tree/d95d76871c91249c6cbbf7e24d46738547abcc54#8-against-16-sequences) is **97 prose and 159 Python tok/s**, using their capacity-16 configuration at one active request. Their [FP8 conversion](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark/blob/d95d76871c91249c6cbbf7e24d46738547abcc54/fp8dense/fp8dense-nvidia.py) changes dense target precision. Our exact-output checks compare against the original NVIDIA NVFP4 target decoded with speculation off. They do not compare the two implementations’ output tokens.

Both workloads informed the search. The search included 455 single prose trials and six settings repeated on both tasks. No search results enter the two-launch average. The prose margin is too small to establish a repeatable lead over a rounded result from other hardware. These figures do not measure multi-user throughput, prompt processing or end-to-end agent speed.

### Additional observations after warm-up

After the two confirmation launches, seven more requests per task ran on the second server. These observations are separate from the headline.

| Task | Seven measurements, tok/s | Median |
|---|---|---:|
| Prose | 97.12, 97.38, 97.40, 97.49, 97.84, 97.46, 97.67 | 97.46 |
| Python | 170.57, 168.73, 170.09, 170.27, 170.96, 171.64, 170.95 | 170.57 |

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

The client runs two 32-token warm-ups and four plain controls. It compares two sampled drafts with their plain controls at temperature 0.7, seed 1234 and 48 tokens. It then collects three 400-token responses per task in alternating task order, using greedy decoding, thinking disabled and EOS ignored. It rejects incomplete streams, invalid cached counts, reasoning tokens, wrong draft activity or a token mismatch. Each timed request must match the recorded request digest. The rate is 399 divided by elapsed seconds between the first and last nonempty text events. This excludes time to first token.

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
| 2,048 | 2,883 | 0.71 s |
| 8,192 | 3,390 | 2.42 s |
| 32,768 | 3,248 | 10.09 s |
| 65,536 | 3,108 | 21.09 s |

Each prefill observation used four greedy completion tokens and a confirmed cold prefix (`cached=0`). The prompt and output IDs matched the earlier control at each length. With the 12 GiB prompt cache enabled, repeating the 32,768-token prompt hit `cached=32,767` with 0.11 s TTFT and identical output IDs; a two-turn ~45k-token sampled `reasoning_effort="xhigh"` check hit `cached=44,829/44,868` on turn 2 with 0.39 s TTFT (vs 14.47 s cold on turn 1) and 75.2–87.2 tok/s decode. The advertised context limit is a server setting. These cold prefill observations stop at 65,536 input tokens.

### v1.2 inter-turn caching and tool-calling checks

The two-launch confirmation and cold prefill records in [results.json](bench/results.json) were captured on the `v1.1.0` binary, which uses the same [profile](profile.json), target precision, and drafter math. On `v1.2.0` and `v1.2.1` (`--prompt-cache-gib 12`, same dual-Spark pair):

- In a 79k-token multi-turn coding loop, cold turn 1 (`prompt=78,666`) took 27.95 s TTFT. Keeping assistant reasoning in history (`prompt=78,924`, `cached=78,898`) dropped turn 2 TTFT to 0.190 s server-side (190.9 ms client-side). With assistant reasoning stripped and a 1.5 s tool pause, background turn warming warmed 78,828 tokens (resumed at 78,771), cutting the next turn (`prompt=78,841`, `cached=78,827`) to 0.169 s server-side (170.1 ms client-side). Short cached turns (~400 tokens) took 39 to 42 ms TTFT.
- At 79k tokens, cached `keep_reply` (`prompt=79,044`, `cached=78,919`) matched fresh cold prefill (`cached=0`) bit-for-bit across content, reasoning, and tool calls. At 80k tokens, DFlash2 speculative decoding matched plain non-speculative decoding bit-for-bit.
- Live streaming and non-streaming tool-calling responses matched with zero malformed-envelope warnings across no-arg, typed, parallel, escaped JSON, unicode, multiline code, `tool_choice="required"`, embedded `</parameter>` and nested `<tool_call>` markup (with thinking enabled and disabled), and multi-call prompts.
- In `v1.2.1`, live streaming and non-streaming checks with thinking on and off confirmed unambiguous resolution of shortened hashed-MCP names (preserving typed JSON array parameter schemas), `TF_PASS_UNOFFERED_TOOLS=1` passthrough returning `finish_reason="tool_calls"` with empty content, and zero `kept_tool_calls_unoffered_total` or `kept_tool_calls_malformed_total` counts.

## Build provenance

- TensorFold base [d83e12cc](https://github.com/ashhart/TensorFold/tree/d83e12cc5f76c056a8fb2db1420e984fe11405d3), `v1.2.1` patched Git tree `e0470fafc2b3492941449481df4f5b038d2d0a4c` (`v1.1.0` confirmation records in [results.json](bench/results.json) used patched tree `37737caec6bf7055b84ee98cada385b07f19fe89` with the same `profile.json` and target/drafter math).
- The recorded executable and profile digests are in [results.json](bench/results.json). The measured engine was linked incrementally. The installer builds from clean source and checks the patched tree before compiling. A locally linked executable may have a different digest.
- [Model pins](models.json) list the exact file sizes and hashes. Both ranks verify every file before start. Target precision stays unchanged. The MXFP8 conversion and shortlist apply to the drafter.
- The recipe is experimental. It does not qualify longer contexts, general output identity, other accelerators or multi-request performance. In `v1.2.0`, live streaming and non-streaming tool-calling checks passed with thinking enabled and disabled, including nested or literal Qwen XML tags inside tool arguments.
