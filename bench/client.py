#!/usr/bin/env python3
"""Measure a single client on the pinned sparkDash prose and code tasks. All requests go to loopback."""
import hashlib
import json
import time
import urllib.request

# Read data literals only. Never evaluate the external JavaScript.
PACK = "f930fcfa13a041fcfe1ff6cfbf882f2c946293dc1ac29aba9f3768fd1ad327aa"
TARGET = {"prose": 97, "code": 159}


def prompts(path):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PACK:
        raise ValueError("Expected sparkDash 6e2a394 src/shared/llmPrompts.js")
    text = data.decode()

    def joined(name):
        expr = text.split("const " + name + " =", 1)[1].split(";", 1)[0]
        return "".join(json.loads(part.strip()) for part in expr.split("+"))

    code = text.split("const DECODE_CODE_TASKS = [", 1)[1].split("codeTask(", 1)[1].split("),", 1)[0]
    name, spec = json.loads("[" + code + "]")
    return {"prose": joined("DECODE_PROSE_PROMPT"), "code": "\n".join((name, spec, joined("CODE_TASK_TAIL")))}


def run(args, name, text, count, draft, temperature=0.0, seed=1234, require_cold=False):
    body = dict(model=args.model, messages=[dict(role="user", content=text)], stream=True,
                stream_options={"include_usage": True}, max_tokens=count, ignore_eos=True,
                temperature=temperature, seed=seed, chat_template_kwargs={"enable_thinking": False},
                draft=draft, return_token_ids=True)
    data = json.dumps(body, separators=(",", ":")).encode()
    headers = {"Content-Type": "application/json"}
    req = urllib.request.Request(f"http://127.0.0.1:{args.port}/v1/chat/completions", data, headers)
    first = last = None
    tf, usage, spec = {}, {}, {}
    finish = None
    start = time.perf_counter()
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req, timeout=300) as stream:
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            event = json.loads(raw)
            if "error" in event:
                raise RuntimeError(event["error"])
            for c in event.get("choices", []):
                if c.get("delta", {}).get("content"):
                    last = time.perf_counter()
                    first = first or last
                finish = c.get("finish_reason") or finish
            tf.update(event.get("tensorfold") or {})
            usage.update(event.get("usage") or {})
            spec.update(event.get("speculative") or {})
    ids = tf.get("token_ids")
    if usage.get("completion_tokens") != count or finish != "length" or first is None or last <= first:
        raise RuntimeError(f"{name}: incomplete stream, {usage.get('completion_tokens')} tokens, {finish}")
    if not isinstance(ids, list) or len(ids) != count or not all(type(i) is int and i >= 0 for i in ids):
        raise ValueError(f"{name}: expected {count} returned token IDs. Use a native server with return_token_ids.")
    if tf.get("enable_thinking") or (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0):
        raise ValueError(f"{name}: thinking was enabled")
    stats = spec or tf.get("speculative") or tf.get("drafts")
    if not isinstance(stats, dict) or type(stats.get("drafted")) is not int:
        raise ValueError(f"{name}: missing proposal counters")
    if bool(stats["drafted"]) != draft:
        raise ValueError(f"{name}: unexpected proposal activity for draft={draft}")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    prompt = usage.get("prompt_tokens")
    if type(cached) is not int or cached < 0 or (type(prompt) is int and cached >= prompt):
        raise ValueError(f"{name}: invalid cached token count {cached}")
    if require_cold and cached != 0:
        raise ValueError(f"{name}: expected a confirmed cold prompt")
    return dict(name=name, draft=draft, temperature=temperature, seed=seed, count=count, ids=ids,
                request_hash=hashlib.sha256(data).hexdigest(), output_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                ttft=first-start, tok_s=(count-1)/(last-first), engine_tok_s=tf.get("tokens_per_second"),
                prompt=prompt, cached=cached,
                speculative=stats)
