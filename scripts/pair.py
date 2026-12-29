"""Head-side controller. Only the worker supplied on the command line is contacted."""
import argparse
import concurrent.futures
import fcntl
import json
import os
from pathlib import Path
import re
import secrets
import shlex
import subprocess as sp
import sys
import time
import tempfile
import urllib.request

import fetch
import node
from node import require, sha

REPO = Path(__file__).resolve().parents[1]
PINS = json.loads((REPO / "models.json").read_text())
PROFILE = json.loads((REPO / "profile.json").read_text())
SSH = ["ssh", "-oBatchMode=yes", "-oConnectTimeout=15", "-oServerAliveInterval=20", "-oServerAliveCountMax=5"]
MODEL = "Qwen3.8-Flash-Next"


def save(path, value):
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def worker_name(s):
    if not re.fullmatch(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9_.-]*", s):
        raise argparse.ArgumentTypeError("Use [user@]host, an IPv4 address or an SSH alias")
    return s


def api(port, path, body=None, timeout=8):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(f"http://127.0.0.1:{port}/v1/{path}", data,
                                     {"Content-Type": "application/json"})
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as res:
        return json.load(res)


def ready(port):
    try:
        return MODEL in [m["id"] for m in api(port, "models")["data"]]
    except (OSError, ValueError, KeyError):
        return False


class Pair:
    def __init__(self, args):
        self.root = node.fixed_root(args.state)
        self.file = self.root / "pair.json"
        prev = json.loads(self.file.read_text()) if self.file.is_file() else {}
        self.worker = worker_name(getattr(args, "worker", None) or prev.get("worker", ""))
        self.port = getattr(args, "port", None)
        if self.port is None:
            self.port = prev.get("port", 8888)
        self.master = getattr(args, "master_port", None)
        if self.master is None:
            self.master = prev.get("master", 29551)
        self.peer = getattr(args, "peer", None) or prev.get("peer")
        self.external = getattr(args, "models", None) or prev.get("models", "")
        self.worker_base = getattr(args, "worker_state", None) or prev.get("worker_base", "")
        self.prompt_cache_gib = getattr(args, "prompt_cache_gib", None)
        if self.prompt_cache_gib is None:
            self.prompt_cache_gib = prev.get("prompt_cache_gib", 12)
        require(0 <= self.prompt_cache_gib <= 32, "Use --prompt-cache-gib from 0 to 32")
        require(not self.external or Path(self.external).is_absolute(), "--models needs an absolute path")
        require(1024 <= self.port <= 65535 and 1024 <= self.master <= 65535
                and self.port != self.master, "Use two different ports from 1024 to 65535")
        self.ident = prev.get("id", secrets.token_hex(8))
        self.prev = prev
        self.nodes = [dict(rank=i, unit=f"qwen-sparks-{self.ident}-{i}",
                           root=str(self.root) if i == 0 else self.worker_base, port=self.port, master=self.master,
                           models=self.external, prompt_cache_gib=self.prompt_cache_gib) for i in range(2)]

    def call(self, rank, action, **extra):
        opts = dict(self.nodes[rank], **extra)
        if rank == 0:
            return node.dispatch(action, opts)
        remote = shlex.join(["python3", "-B", "-", action, json.dumps(opts, separators=(",", ":"))])
        data = (REPO / "scripts/node.py").read_bytes()
        proc = sp.run([*SSH, self.worker, remote], input=data, stdout=sp.PIPE)
        require(proc.returncode == 0, f"Worker {action} failed. Check key-based SSH and the error above")
        return json.loads(proc.stdout)

    def statuses(self):
        return [self.call(i, "status") for i in range(2)]

    def check(self):
        peer = self.peer or self.call(1, "endpoint")
        head = self.call(0, "link", peer=peer)
        worker = self.call(1, "link", peer=head["addr"])
        require(worker["addr"] == peer, "Worker route uses a different IP. Supply --peer with its CX7 address")
        issues = []
        for rank, network in enumerate((head, worker)):
            opts = self.nodes[rank]
            opts.update(link=network, addr=head["addr"])
            info = self.call(rank, "inspect", pins=PINS)
            require(tuple(info["python"]) >= (3, 10), "Python 3.10+ required")
            if rank:
                opts["root"] = str(Path(info["root"]) / ("worker-" + self.ident))
                info = self.call(rank, "inspect", pins=PINS)
            print(f"Rank {rank} | {network['dev']} | {', '.join(network['rails'])} | "
                  f"{info['memory']} GiB RAM available | {info['free']} GiB disk free | "
                  f"{info['need'] / node.GIB:.1f} GiB model files needed", flush=True)
            issues += [f"rank {rank}: {s}" for s in info["issues"]]
        require(not issues, "Preflight stopped. " + ". ".join(issues))

    def sync(self, folder, names):
        remote = Path(self.nodes[1]["root"]) / folder
        files = "".join(n + "\n" for n in names).encode()
        sp.run(["rsync", "-rtp", "--protect-args", "--partial", "--checksum", "--files-from=-",
                "-e", shlex.join(SSH), str(self.root / folder) + "/", f"{self.worker}:{remote}/"],
               input=files, check=True)

    def install(self):
        for i in range(2):
            self.call(i, "prepare")
        save(self.file, dict(worker=self.worker, port=self.port, master=self.master, id=self.ident,
                             models=self.external, peer=self.peer, worker_base=self.worker_base,
                             prompt_cache_gib=self.prompt_cache_gib))
        rt = self.root / "runtime"
        stamp = self.root / "engine.json"
        key = [sha(REPO / f) for f in ("patches/tensorfold.patch", "scripts/build.sh")]
        previous = json.loads(stamp.read_text()) if stamp.exists() else {}
        if not (previous.get("recipe") == key and (rt / "engine").is_file()
                and previous.get("binary") == sha(rt / "engine")):
            sp.run(["bash", str(REPO / "scripts/build.sh"), str(rt)], check=True)
            save(stamp, dict(recipe=key, binary=sha(rt / "engine")))
        fetch.nccl(self.root)
        if not self.external:
            fetch.weights(self.root / "weights", PINS)
            print("Copying verified model files to rank 1 over SSH", flush=True)
            self.sync("weights", [f"{sub}/{name}" for sub, item in PINS.items() for name in item["files"]])
        keyfile = rt / "rank.key"
        with tempfile.NamedTemporaryFile(mode="w", dir=rt, delete=False) as f:
            f.write(secrets.token_hex(32) + "\n")
        Path(f.name).replace(keyfile)
        self.sync("runtime", ["engine", "libnccl.so.2", "rank.key"])
        hashes = {name: sha(rt / name) for name in ("engine", "libnccl.so.2")}
        print("Checking all pinned files on both ranks", flush=True)
        with concurrent.futures.ThreadPoolExecutor(2) as pool:
            jobs = [pool.submit(self.call, i, "verify", pins=PINS, runtime=hashes) for i in range(2)]
            for job in jobs:
                job.result()
        print("Engine SHA-256", hashes["engine"])

    def down(self):
        errors = []
        for i in range(2):
            try:
                self.call(i, "stop")
            except Exception as exc:
                errors.append(str(exc))
        require(not errors, "Stop failed. " + " ".join(errors))

    def launch(self):
        print("Starting worker, then head. Loading the checkpoint can take several minutes.", flush=True)
        try:
            for i in (1, 0):
                self.call(i, "start", profile=PROFILE, identity=sha(REPO / "models.json"))
            until = time.monotonic() + 900
            while time.monotonic() < until:
                if ready(self.port):
                    require(self.statuses() == ["active", "active"], "A rank exited during startup")
                    reply = api(self.port, "chat/completions", dict(model=MODEL, max_tokens=16,
                                temperature=0, chat_template_kwargs={"enable_thinking": False},
                                messages=[dict(role="user", content="Reply only with OK.")]), timeout=120)
                    require(reply["choices"][0]["message"]["content"].strip(), "Empty smoke test response")
                    return
                time.sleep(5)
                require(all(s in ("activating", "active") for s in self.statuses()),
                        "Rank stopped. Use ./qwen logs to inspect the journal")
            raise RuntimeError("Readiness timeout. See ./qwen logs")
        except BaseException:
            self.down()
            raise

    def run(self, action):
        endpoint = f"http://127.0.0.1:{self.port}/v1"
        if action == "check":
            return self.check()
        if action == "up":
            if self.prev:
                require(self.worker_base == self.prev.get("worker_base", ""), "Use the configured worker state path")
                require(self.worker == self.prev["worker"], "Use the configured worker or a separate --state directory")
                status = self.statuses()
                if status == ["active", "active"] and ready(self.prev["port"]):
                    print(f"Already running at http://127.0.0.1:{self.prev['port']}/v1. Use down before changing settings.")
                    return
                require(all(s in ("inactive", "failed") for s in status), "Pair partially active. Use status, logs and down")
            self.check()
            self.install()
            self.launch()
            print(f"Ready | {MODEL} | {endpoint}\nTry ./qwen status or ./qwen bench")
        elif action == "down":
            self.down()
            print("Stopped both ranks. The cached weights and engine are ready for reuse.")
        elif action == "status":
            states = self.statuses()
            ok = ready(self.port) and states == ["active", "active"]
            print(f"Head {states[0]} | worker {states[1]} | {endpoint} | {'ready' if ok else 'unavailable'}")
            if not ok:
                raise SystemExit(1)
        elif action == "logs":
            for i in range(2):
                print(f"Rank {i}\n{self.call(i, 'logs')}")
        elif action == "bench":
            require(ready(self.port), "Start the pair first")
            sp.run([sys.executable, "-B", str(REPO / "bench/run.py"), "--port", str(self.port)], check=True)


def cli():
    os.umask(0o077)
    parser = argparse.ArgumentParser(prog="./qwen", description="Qwen3.8 Flash Next on two GB10 Sparks")
    parser.add_argument("--state", default="", help="dedicated head state directory (default ~/.local/share/qwen-sparks)")
    subs = parser.add_subparsers(dest="action", required=True)
    for name, help_text in [("check", "read-only hardware, link and capacity checks"),
                            ("up", "prepare and start both ranks")]:
        sub = subs.add_parser(name, help=help_text)
        sub.add_argument("worker", type=worker_name, help="SSH target, normally user@cx7-address")
        sub.add_argument("--peer", help="worker CX7 IPv4 if SSH uses another network")
        sub.add_argument("--models", help="existing absolute path to verified target/ and drafter/ on both hosts")
        sub.add_argument("--worker-state", help="absolute parent for private state on the worker")
        sub.add_argument("--port", type=int, help="loopback API port (default 8888)")
        sub.add_argument("--master-port", type=int, help="rank rendezvous port (default 29551)")
        sub.add_argument("--prompt-cache-gib", type=int, help="prompt cache size in GiB per rank (default 12; 0 disables)")
    for name, desc in [("status", "check both ranks and API"), ("logs", "recent journal entries"),
                       ("bench", "check exact responses and measure decode"), ("down", "stop just this pair")]:
        subs.add_parser(name, help=desc)
    args = parser.parse_args()
    try:
        require(sys.version_info >= (3, 10), "Python 3.10+ required")
        root = node.fixed_root(args.state)
        if args.action not in ("check", "up"):
            require((root / "pair.json").exists(), "No installed pair at this path. Run ./qwen up WORKER first")
        if args.action == "up":
            node.prepare(dict(root=str(root)))
        if args.action in ("up", "down"):
            with (root / "operation.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                Pair(args).run(args.action)
        else:
            Pair(args).run(args.action)
    except sp.CalledProcessError as exc:
        sys.exit(f"{exc.cmd[0]} exited with code {exc.returncode}. See the command output above")
    except (OSError, ValueError, KeyError, RuntimeError, argparse.ArgumentTypeError) as exc:
        sys.exit(f"qwen: {exc}")
