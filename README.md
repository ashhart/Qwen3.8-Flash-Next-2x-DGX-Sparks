<a href="https://github.com/ashhart/Qwen3.8-Flash-Next-2x-DGX-Sparks/raw/refs/heads/main/media/flash-next.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="media/flash-next.jpg">
    <img src="media/flash-next.webp" width="100%" alt="TensorFold × Qwen3.8 Flash Next on two DGX Sparks. Single-stream decode reached 97.17 tokens/s on prose and 169.83 on Python. Download the MP4 with sound.">
  </picture>
</a>

<p align="center">
  <a href="#install-and-start">Install in one command</a> ·
  <a href="BENCHMARKS.md">Benchmark results</a> ·
  <a href="https://github.com/ashhart/Qwen3.8-Flash-Next-2x-DGX-Sparks/raw/refs/heads/main/media/flash-next.mp4">Download with sound (MP4, 8s)</a>
</p>

# Qwen3.8 Flash Next on two DGX Sparks

**97.40 tok/s on prose · 169.73 tok/s on Python · up to 3,390 tok/s cold prefill** with one active client, TensorFold, 12 GiB TP2+DFlash2 prompt caching and NVIDIA’s original NVFP4 checkpoint. This experimental recipe serves text over an OpenAI-compatible API with a 262,144-token window.

**Credit to [Mia’s AI Lab](https://github.com/MiaAI-Lab).** Their [dual-Spark TensorFold recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold/tree/dc05c912342ec19467b3b7b686888de763f2ada1) provided the starting point for the checkpoint, two-host setup and RoCE configuration. Their [sparkDash](https://github.com/MiaAI-Lab/sparkDash/tree/6e2a394757f705ee56bff66f844345789bf60b1d) defines the benchmark tasks.

## Install and start

On the **head Spark**, replace `user@192.0.2.2` with your worker’s SSH login and ConnectX-7 IPv4 address. Use a directory where you can create `qwen-sparks`. Check the [requirements](#requirements) and [download terms](#sources-and-terms) first.

```bash
curl -fsSL https://raw.githubusercontent.com/ashhart/Qwen3.8-Flash-Next-2x-DGX-Sparks/v1.2.1/install.sh | bash -s -- user@192.0.2.2
```

The [installer](install.sh) clones the tagged recipe, checks both machines, builds TensorFold once, fetches and checks the model files, then copies the runtime and weights to the worker over SSH. It starts the worker first and tests a chat request before printing **Ready**. A fresh install downloads about **125 GiB** of weights and copies another 125 GiB over the link. Leave the terminal open until startup finishes.

To inspect the code and run a preflight before starting, use this path instead.

```bash
git clone --depth 1 --branch v1.2.1 https://github.com/ashhart/Qwen3.8-Flash-Next-2x-DGX-Sparks.git qwen-sparks
cd qwen-sparks
./qwen check user@192.0.2.2
./qwen up user@192.0.2.2
```

## Try it

The head listens on `127.0.0.1:8888`. Use the following command there.

```bash
curl -fsS http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3.8-Flash-Next","messages":[{"role":"user","content":"Why does a hash table resize?"}],"max_tokens":256,"chat_template_kwargs":{"enable_thinking":false}}'
```

From a laptop, run `ssh -NT -L 127.0.0.1:8888:127.0.0.1:8888 user@head` and point your client to `http://127.0.0.1:8888/v1`. Set the model ID to `Qwen3.8-Flash-Next`. The loopback API has no authentication. Use a trusted host.

**Tool calling works with thinking on or off, streaming or non-streaming.** The Qwen XML parser handles literal or nested `</parameter>` and `</tool_call>` tags inside argument values, omitted `</function>` closers, and multiple `<function=...>` blocks in one `<tool_call>`. In `v1.2.1`, unambiguous shortened names for hashed MCP tools (`mcp__<server>_<hex>__<tool>`) resolve to the offered tool and its parameter schema, unoffered-tool warnings log the exact names, and setting `TF_PASS_UNOFFERED_TOOLS=1` passes well-formed unknown `<tool_call>` blocks through as `tool_calls` so agent clients can return a tool-not-found error instead of showing raw XML. Live streaming and non-streaming checks matched across no-arg, typed, parallel, escaped JSON, unicode, multiline code, embedded XML tags, hashed MCP aliases, unknown-tool passthrough, and required tool choice. Keep thinking enabled for more reliable automatic tool selection on open-ended prompts.

## Benchmarks

| One active request, decode tok/s | Prose | Python |
|---|---:|---:|
| [WeCodePixels, published vLLM result](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark/tree/d95d76871c91249c6cbbf7e24d46738547abcc54#8-against-16-sequences) | 97 | 159 |
| **TensorFold, mean of two fresh launch medians** | **97.40** | **169.73** |
| Difference from published figures | +0.41% | +6.75% |
| Seven additional runs on the first launch, median | 97.46 | 170.57 |

**Cold prefill** reached **2,883 tok/s** at 2k (0.71 s), **3,390 tok/s** at 8k (2.42 s), **3,248 tok/s** at 32k (10.09 s) and **3,108 tok/s** at 64k (21.09 s), matching plain cold output IDs at every length. With the 12 GiB prompt cache enabled, multi-turn prefix reuse dropped ~45k-token TTFT from 14.47 s cold to **0.39 s** cached (`75.2–87.2 tok/s` sampled `reasoning_effort="xhigh"` decode). In `v1.2.0`, pooled snapshot spares, parallel rank cache operations, parked TP lane reuse, and background turn warming cut 79k-token multi-turn cached TTFT to **190 ms** when assistant reasoning stays in history and **169 ms** after a 1.5 s tool pause when reasoning is stripped (vs 27.95 s cold), matching cold prefill and plain non-speculative decoding bit-for-bit.

**The prose result is effectively a tie.** Its 0.40 tok/s margin is smaller than run-to-run variation and the precision of the published baseline. Five of six prose samples and all six Python samples exceeded those published figures.

WeCodePixels measured their own hardware with a server configured for 16 sequences and [FP8 dense target projections](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark/blob/d95d76871c91249c6cbbf7e24d46738547abcc54/fp8dense/fp8dense-nvidia.py). Our measurements use a single-stream native server on a different pair. The comparison covers single-client decode only. Both prompts were used during tuning.

**What lossless means here** is that the target keeps its checkpoint precision, all ten routed experts per token and the full verification vocabulary. On the tested pair, output token IDs matched plain target decoding on the benchmark, seeded samples and 12 additional tasks. This is a comparison with the NVIDIA NVFP4 target. It makes no claim of equivalence to an unquantized model or identical results for every input.

See [all confirmation samples, cold prefill and methodology](BENCHMARKS.md), [recorded digests and timings](bench/results.json) and the [offline verifier](bench/verify.py).

## Manage the pair

Run these commands from `qwen-sparks` on the head.

| Command | Action |
|---|---|
| `./qwen status` | Check both ranks and the model endpoint |
| `./qwen logs` | Read recent service logs on both machines |
| `./qwen bench` | Compare plain and speculative token IDs, then measure both tasks |
| `./qwen down` | Stop this pair and keep the weights and engine |
| `./qwen up user@192.0.2.2` | Resume setup after an interrupted download or start again |

If SSH travels over another network, use `./qwen up user@worker --peer 192.0.2.2`. The optional `--port`, `--master-port` and `--prompt-cache-gib` (default `12`, `0` disables) switches configure the local API, private rank port and per-rank prompt cache. Stop the existing pair before changing ports. Both ranks run as transient systemd services and need a new `up` after reboot.

For **pre-staged weights**, use `./qwen up user@worker --models /srv/qwen` with the same absolute path on both hosts. Each needs `target/` and `drafter/` containing the exact files in [models.json](models.json). A shared read-only mount works. This mode verifies the files on both ranks and skips weight downloads and copying.

By default files live under `~/.local/share/qwen-sparks` on each host. To use a different disk, put `--state /absolute/head/path` before the command on every invocation and add `--worker-state /absolute/worker/path` to the first `up`. Use dedicated directories. The head saves the worker, model paths and ports for that installation. Keep runtime files private, including the generated rank key.

## Requirements

- Two Linux ARM64 GB10 systems with 128 GB unified memory, an NVIDIA driver, CUDA 13 runtime, RDMA support and an idle GPU each. The installer checks for at least 96 GiB available memory per host. It leaves other workloads running if the check fails.
- A directly cabled ConnectX-7 pair with IPv4 addresses, two active RoCE v2 rails per host and a private link for rank traffic. Default rendezvous port 29551. See [TensorFold’s rank guidance](https://github.com/ashhart/TensorFold/blob/d83e12cc5f76c056a8fb2db1420e984fe11405d3/SECURITY.md#ranks-on-more-than-one-host).
- At least 140 GiB free per host for a fresh installation. For pre-staged weights, reserve an additional 12 GiB on the head and 4 GiB on the worker.
- Python 3.10+, systemd, OpenSSH, rsync and iproute2 on both nodes. Confirm `ssh -o BatchMode=yes user@192.0.2.2 true` works from the head. For non-root users, enable the per-user systemd manager across logouts with `loginctl enable-linger` on each node.
- Git, curl, xz, tar and the CUDA 13 toolkit with `/usr/local/cuda/bin/nvcc` on the head. The installer uses Zig 0.17.0 or downloads its pinned Linux ARM64 archive, and extracts NCCL 2.30.7 from the pinned NVIDIA wheel. No Docker or system Python packages are required.

## How it works

Each Spark keeps all 512 NVFP4 routed experts and the full shared expert. During short decode passes, the ranks sort active routed expert IDs and balance them against rank 0's 12-bit packed shared expert, eliminating per-layer shared-expert RoCE gathers and `s.y` zeroing. During prefill (`TF_FLASHNEXT_CHUNK=8192`, `TF_FLASHNEXT_PROMPT_EXPERT_TILE=2`, `NCCL_PROTO=Simple`), each rank processes its row half independently across all 11 expert slots and gathers pre-rounded BF16 branch outputs (0-ULP identical to FP32 gather followed by writeback rounding) with 128-bit vectorized column copies.

DFlash2 proposes tokens using an MXFP8 copy of the drafter and a shortlist (with sampled adaptive survival pruning enabled alongside greedy adaptive pruning). The NVIDIA target verifies proposals using its original BF16 dense values, NVFP4 routed weights and full vocabulary. The [profile](profile.json) also enables compact, reversible BF16 storage, a 22-row verification window, up to eight proposals, and a 12 GiB TP2+DFlash2 prompt cache (saving and restoring DFlash2 KV rings alongside target state). Between turns, both ranks reuse 64 MiB-bucketed snapshot allocations, run snapshot save, drop, and lane setup in parallel, park idle TP lanes to keep CUDA graphs warm, warm stripped-reasoning turns in the background, and reuse prior BPE token prefixes across message boundaries. This path is experimental, text-only and serves one request at a time.

## Sources and terms

- [Qwen](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) and [NVIDIA’s pinned NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4/tree/fc694b54fb0174e0913e6adf86691ef85a4ead47)
- [IncoAI’s DFlash2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/tree/a22a1744e85c17364dcc54a6a420af7135d4c7f6)
- [TensorFold source](https://github.com/ashhart/TensorFold/tree/d83e12cc5f76c056a8fb2db1420e984fe11405d3) and [this recipe’s patch](patches/tensorfold.patch)
- [NVIDIA NCCL](https://pypi.org/project/nvidia-nccl-cu13/2.30.7/) and [Zig](https://ziglang.org/download/)
- Thanks to [MiaAI-Lab](https://github.com/MiaAI-Lab) for the deployment work and benchmark suite, and [WeCodePixels](https://github.com/WeCodePixels/qwen38-flash-next-dual-spark) for publishing their comparison and methods.

Review the upstream model cards and software terms before downloading. This repository contains the recipe, source changes and benchmark records. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for attribution and retained notices.
