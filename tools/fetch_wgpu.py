#!/usr/bin/env python3
"""Puts the WebGPU library next to the program, where the GPU backend looks.

  tools/fetch_wgpu.py                         # this machine, into bin/
  tools/fetch_wgpu.py --platform windows-x86_64 --to dist

The library is wgpu-native 29.0.1.1 (MIT or Apache-2.0). It is taken from the
PyPI wheels of the wgpu-py project, which bundle it, and
checked against the SHA-256 below. Without it POORIA GPU runs on the CPU.
"""
import argparse
import hashlib
import io
import pathlib
import platform
import sys
import urllib.request
import zipfile

BASE = "https://files.pythonhosted.org/packages/"
WHEELS = {  # platform: (path, SHA-256 of the wheel, installed name)
    "linux-x86_64": (
        "2b/c6/67fcf94c78fd6006529887b43ca99e6ecbdbfb6df100cd4d85b4627402ac/wgpu-0.33.0-py3-none-manylinux_2_28_x86_64.whl",
        "5e13ce9f94350f7c70de9edb0fd2843dd38f474fac5aaaca01611ef6dc011c96", "libwgpu_native.so"),
    "linux-aarch64": (
        "a6/8a/d1d157f9d7a850c7490c70e7f750214f8725a171f766dc34470f7a616a22/wgpu-0.33.0-py3-none-manylinux_2_28_aarch64.whl",
        "2283de06150cb8a76d60e5dcbf4646fddc4d8b13dc38de3369fb04b8009ce787", "libwgpu_native.so"),
    "macos-x86_64": (
        "97/49/87ca16b45e79491803e19490566be4a56dd8667c389ee675ffe5a8de1273/wgpu-0.33.0-py3-none-macosx_10_9_x86_64.whl",
        "486896116cc2256b95614808b18052c81ab997f98dff5558446068a37f2404ea", "libwgpu_native.dylib"),
    "macos-aarch64": (
        "94/36/b5652fa7e44e33ac476b2a74a2236bbe69fd6d712056dc717db4ff28120a/wgpu-0.33.0-py3-none-macosx_11_0_arm64.whl",
        "ab0e1da941ca6b7a06f3ff28863045d4ca2122d0b176eb81b0ed4503f2b7a4c1", "libwgpu_native.dylib"),
    "windows-x86_64": (
        "c8/b0/92c91610b14158f53b2b4cb213ace4fd017fd87822c96c2ec46936709617/wgpu-0.33.0-py3-none-win_amd64.whl",
        "8f17bd24115d74657234eacd5410d7cc1e6b6366ef9ff515e99d7463e17e8895", "wgpu_native.dll"),
}


def this_platform():
    system = {"Linux": "linux", "Darwin": "macos"}.get(platform.system(), "windows")
    machine = platform.machine().lower()
    return f"{system}-{ {'amd64': 'x86_64', 'arm64': 'aarch64'}.get(machine, machine) }"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--platform", default=this_platform())
    parser.add_argument("--to", type=pathlib.Path, default=pathlib.Path(__file__).resolve().parent.parent / "bin")
    args = parser.parse_args()
    if args.platform not in WHEELS:
        sys.exit(f"no prebuilt library for {args.platform} (known: {', '.join(WHEELS)}); build wgpu-native 29 "
                 "yourself and name it with POORIA_GPU_LIBRARY")
    path, digest, name = WHEELS[args.platform]
    data = urllib.request.urlopen(BASE + path, timeout=120).read()
    if hashlib.sha256(data).hexdigest() != digest:
        sys.exit(f"{path}: the checksum is wrong; nothing was installed")
    wheel = zipfile.ZipFile(io.BytesIO(data))
    found = [n for n in wheel.namelist() if n.startswith("wgpu/resources/") and n.endswith((".so", ".dylib", ".dll")) and "wgpu_native" in n]
    if len(found) != 1:
        sys.exit(f"expected one library in the wheel, found {found}")
    args.to.mkdir(parents=True, exist_ok=True)
    target = args.to / name
    partial = target.with_name(name + ".part")
    partial.write_bytes(wheel.read(found[0]))
    partial.chmod(0o755)
    partial.replace(target)
    print(f"installed {target}")


if __name__ == "__main__":
    main()
