"""Fetch immutable artifacts, with resumable model transfers and SHA-256 checks."""
from pathlib import Path
import shutil
import subprocess as sp
import sys
import zipfile

from node import require, sha

NCCL = ("https://files.pythonhosted.org/packages/d1/21/"
        "a73174c6157101bdf1ffc22b517f76ff0082613989dd9bc8f43e8034caac/"
        "nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_aarch64.whl")
WHEEL = "ca786ffa5a647c75d4d1f5cc72a6c4f537947e2ba8823d7c8aaf768e7a7b9f77"
LIB = "fc7ea66334edbc934aa25959b9907dbb2b91a1d2485beff18839afc45cbc08d0"


def download(url, dest, digest, size=None):
    partial = dest.with_name(dest.name + ".part")
    require(not partial.is_symlink() and not dest.is_symlink(), f"Refusing symlink in managed cache: {dest}")
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    if dest.is_file() and (size is None or dest.stat().st_size == size) and sha(dest) == digest:
        return
    print(f"Fetching {dest.name}", flush=True)
    args = ["curl", "--fail", "--location", "--proto", "=https", "--retry", "5",
            "--silent", "--show-error", "--connect-timeout", "25", "--output", str(partial)]
    if sys.stderr.isatty():
        args[args.index("--silent")] = "--progress-bar"
    if not (partial.is_file() and (size is None or partial.stat().st_size == size) and sha(partial) == digest):
        if partial.exists() and (not size or partial.stat().st_size >= size):
            partial.unlink()
        if partial.exists():
            result = sp.run([*args, "-C", "-", url])
            if result.returncode in (22, 33, 36):
                sp.run([*args, url], check=True)
            else:
                result.check_returncode()
        else:
            sp.run([*args, url], check=True)
    if sha(partial) != digest:
        partial.unlink()
        raise RuntimeError(f"Checksum mismatch for {dest.name}. Run up again to retry")
    partial.replace(dest)


def nccl(root):
    dest = root / "runtime/libnccl.so.2"
    if dest.is_file() and sha(dest) == LIB:
        return
    wheel = root / "nccl.whl"
    download(NCCL, wheel, WHEEL)
    tmp = dest.with_suffix(".new")
    with zipfile.ZipFile(wheel) as z:
        entries = [p for p in z.namelist() if p.endswith("/libnccl.so.2")]
        require(len(entries) == 1, "NCCL library missing")
        with z.open(entries[0]) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out, 4 << 20)
    require(sha(tmp) == LIB, "Unexpected NCCL library checksum")
    tmp.replace(dest)


def weights(root, pins):
    for folder, spec in pins.items():
        url = f"https://huggingface.co/{spec['repo']}/resolve/{spec['revision']}/"
        for name, (size, digest) in spec["files"].items():
            download(url + name, root / folder / name, digest, size)
