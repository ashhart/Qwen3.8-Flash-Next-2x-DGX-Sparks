"""Operations run on each Spark with the same Python standard library code."""
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess as sp
import sys

GIB = 1 << 30
SCOPE = [] if os.geteuid() == 0 else ["--user"]


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def output(*args):
    return sp.check_output(args, text=True).strip()


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for part in iter(lambda: src.read(4 << 20), b""):
            h.update(part)
    return h.hexdigest()


def link(peer):
    # Detect the two PCIe interfaces of one Spark CX7 port. Order the route's rail first.
    ip = ipaddress.IPv4Address(peer)
    route = json.loads(output("ip", "-4", "-j", "route", "get", str(ip)))[0]
    require("gateway" not in route and route["dev"] != "lo", "Use the directly connected CX7 address with --peer")
    dev, src = route["dev"], route["prefsrc"]
    tail = re.search(r"f[0-9]+np[0-9]+$", dev)
    net = Path("/sys/class/net")
    rails = []
    for interface in [net / dev, *sorted(net.iterdir())]:
        if interface.name != dev and (not tail or not interface.name.endswith(tail.group())):
            continue
        if (interface / "operstate").read_text().strip() != "up":
            continue
        for rdma in sorted((interface / "device/infiniband").glob("*")):
            if rdma.name in rails:
                continue
            port = Path("/sys/class/infiniband") / rdma.name / "ports/1"
            for f in sorted((port / "gids").glob("*")):
                addr = ipaddress.IPv6Address(f.read_text().strip()).ipv4_mapped
                if not addr or (interface.name == dev and str(addr) != src):
                    continue
                if "v2" in (port / "gid_attrs/types" / f.name).read_text():
                    rails.append(rdma.name)
                    break
        if interface.name == dev:
            require(rails, f"No IPv4 RoCE v2 GID on {dev}. Use --peer with the worker CX7 IPv4 address")
    require(len(rails) == 2, f"Expected two active RoCE rails on {dev}, found {len(rails)}")
    return dict(addr=src, dev=dev, rails=rails)


def fixed_root(dir_name):
    root = Path(dir_name) if dir_name else Path.home() / ".local/share/qwen-sparks"
    require(root.is_absolute() and root != Path("/") and not root.is_symlink(), "Choose an absolute data directory")
    return root


def free_bytes(path):
    while not path.exists():
        path = path.parent
    return shutil.disk_usage(path).free


def models(opts):
    return Path(opts["models"]) if opts["models"] else fixed_root(opts["root"]) / "weights"


def inspect_node(opts):
    require(platform.system() == "Linux" and platform.machine() == "aarch64", "Run on a Linux GB10 Spark")
    tools = ["nvidia-smi", "ip", "rsync", "systemctl", "systemd-run"]
    if opts["rank"] == 0:
        tools += ["git", "curl", "ssh", "xz", "tar", "sha256sum", "bash"]
        require(os.access("/usr/local/cuda/bin/nvcc", os.X_OK), "Install the CUDA 13 toolkit in /usr/local/cuda")
        require("release 13." in output("/usr/local/cuda/bin/nvcc", "--version"), "CUDA 13 toolkit required")
    missing = [t for t in tools if not shutil.which(t)]
    require(not missing, "Missing tools: " + ", ".join(missing))
    require("GB10" in output("nvidia-smi", "--query-gpu=name", "--format=csv,noheader"), "Expected a GB10")
    output("systemctl", *SCOPE, "show", "-p", "Version")
    if SCOPE:
        # Account for the user manager exiting as soon as the preparation SSH session ends.
        lingering = output("loginctl", "show-user", str(os.getuid()), "-p", "Linger", "--value")
        require(lingering == "yes", "Enable a persistent user manager on this Spark with loginctl enable-linger")
    mem = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text()).group(1)) * 1024
    root = fixed_root(opts["root"])
    missing_bytes = 0
    invalid = []
    for sub, obj in opts["pins"].items():
        for name, (size, _) in obj["files"].items():
            path = models(opts) / sub / name
            if not path.is_file() or path.stat().st_size != size:
                partial = path.with_name(path.name + ".part")
                reusable = 0
                if not opts["models"] and opts["rank"] == 0 and partial.is_file() and not partial.is_symlink():
                    reusable = partial.stat().st_size
                    if reusable >= size:
                        reusable = 0
                missing_bytes += size - reusable
                if opts["models"]:
                    invalid.append(name)
    require(not invalid, "Incomplete --models directory: " + ", ".join(invalid))
    # Reserve scratch space on the build host and breathing room on both.
    need = missing_bytes + (12 if opts["rank"] == 0 else 4) * GIB
    available = free_bytes(root)
    issues = []
    if mem < 96 * GIB:
        issues.append("need at least 96 GiB MemAvailable")
    if available < need:
        issues.append(f"need {need / GIB:.1f} GiB free on the data volume")
    if opts["rank"] == 0:
        for addr, port in [("127.0.0.1", opts["port"]), (opts["addr"], opts["master"])]:
            with socket.socket() as sock:
                try:
                    sock.bind((addr, port))
                except OSError as exc:
                    issues.append(f"Cannot bind {addr}:{port} ({exc})")
    return dict(root=str(root), memory=mem // GIB, free=available // GIB, need=missing_bytes,
                issues=issues, python=sys.version_info[:2])


def prepare(opts):
    root = fixed_root(opts["root"])
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    st = root.stat()
    require(st.st_uid == os.getuid() and not st.st_mode & 0o077, f"Use an owner-only directory for {root}")
    for d in ("runtime", "weights"):
        dest = root / d
        require(not dest.is_symlink(), "Unexpected state symlink")
        dest.mkdir(mode=0o700, exist_ok=True)
    return str(root)


def verify(opts):
    root = fixed_root(opts["root"])
    for sub, obj in opts["pins"].items():
        for name, (size, digest) in obj["files"].items():
            f = models(opts) / sub / name
            require(f.stat().st_size == size and sha(f) == digest, f"Checksum mismatch: {f}")
    for name, digest in opts["runtime"].items():
        require(sha(root / "runtime" / name) == digest, f"Runtime mismatch: {name}")
    key = root / "runtime/rank.key"
    require(not key.is_symlink() and key.stat().st_mode & 0o777 == 0o600 and key.stat().st_uid == os.getuid(),
            "Rank key must be owner-only")
    return True


def command(opts):
    root = fixed_root(opts["root"]) / "runtime"
    net = opts["link"]
    env = dict(opts["profile"])
    env.update(NCCL_SOCKET_IFNAME="=" + net["dev"],
               NCCL_IB_HCA="=" + ",".join(h + ":1" for h in net["rails"]),
               TF_ROCE_HCA=",".join(net["rails"]),
               LD_LIBRARY_PATH=str(root) + ":/usr/local/cuda/lib64",
               TENSORFOLD_CHECKPOINT_SHA256=opts["identity"])
    args = [str(root / "engine"), "serve", str(models(opts) / "target"),
            "--name", "Qwen3.8-Flash-Next", "--host", "127.0.0.1", "--port", str(opts["port"]),
            "--tp", "2", "--rank", str(opts["rank"]), "--master", opts["addr"],
            "--master-port", str(opts["master"]), "--rank-secret", str(root / "rank.key"),
            "--context", "262144", "--parallel", "1",
            "--prompt-cache-gib", str(opts.get("prompt_cache_gib", 12)),
            "--drafter", str(models(opts) / "drafter"), "--drafter-bits", "0"]
    return ["systemd-run", *SCOPE, "--collect", "--quiet", "--unit=" + opts["unit"],
            "--property=UMask=0077", "--property=LimitCORE=0", "--property=TimeoutStopSec=90",
            "--working-directory=" + str(root), "/usr/bin/env", "-i", "PATH=/usr/bin:/bin",
            "HOME=" + str(Path.home()), *[f"{k}={v}" for k, v in env.items()], *args]


def dispatch(action, opts):
    os.umask(0o077)
    if action == "endpoint":
        return os.environ["SSH_CONNECTION"].split()[2]
    if action == "link":
        return link(opts["peer"])
    if action == "inspect":
        return inspect_node(opts)
    if action == "prepare":
        return prepare(opts)
    if action == "verify":
        return verify(opts)
    name = opts["unit"]
    require(re.fullmatch(r"qwen-sparks-[0-9a-f]{16}-[01]", name), "Bad unit name")
    status = ["systemctl", *SCOPE, "show", "-p", "ActiveState", "--value", name]
    if action == "status":
        return output(*status)
    if action == "logs":
        return output("journalctl", *SCOPE, "-u", name, "-n", "35", "--no-pager")
    if action == "start":
        sp.run(command(opts), check=True)
    elif action == "stop":
        if output(*status) not in ("inactive", "failed"):
            sp.run(["systemctl", *SCOPE, "stop", name], check=True)
    else:
        raise ValueError(action)
    return True


if __name__ == "__main__":
    try:
        print(json.dumps(dispatch(sys.argv[1], json.loads(sys.argv[2]))))
    except (OSError, RuntimeError, KeyError, ValueError, sp.CalledProcessError) as exc:
        sys.exit(f"Spark operation failed: {exc}")
