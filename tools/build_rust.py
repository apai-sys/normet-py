"""Build the Safe-Rust kernel (`rust/`) and install it atomically into normet.

    python tools/build_rust.py

Modeled on ``cume/tools/build_rust.py``:
- Compiles ``normet-python`` with ``--release --lib --crate-type cdylib`` and fat LTO.
- On macOS, runs ``rust/fix_macos_linkedit.py`` as a safety net (a no-op since
  ``strip = false`` in the workspace's release profile keeps ``ld``'s aligned
  ``__LINKEDIT``; LLVM objcopy's debuginfo strip was what misaligned it) and
  ad-hoc ``codesign --force --sign -``.
- Atomically stages and replaces ``src/normet/_normet_rs.abi3.so`` (and, if an
  existing ``normet_rust`` package is installed in the current environment, updates
  its ``normet_rust.abi3.so`` in lockstep so both import paths stay identical).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import sysconfig

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CRATE = os.path.join(ROOT, "rust")
PKG = os.path.join(ROOT, "src", "normet")


def _atomic_install(src: str, dst: str) -> None:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        shutil.copy2(src, tmp)
        if sys.platform == "darwin":
            fixer = os.path.join(CRATE, "fix_macos_linkedit.py")
            if os.path.exists(fixer):
                subprocess.run([sys.executable, fixer, tmp], check=True)
            subprocess.run(["codesign", "--force", "--sign", "-", tmp], check=True)
        os.replace(tmp, dst)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def main() -> int:
    if shutil.which("cargo") is None:
        print(
            "cargo is not on PATH: install Rust (https://rustup.rs) to build the kernel",
            file=sys.stderr,
        )
        return 1

    cmd = ["cargo", "rustc", "--offline", "-p", "normet-python", "--release", "--lib", "--crate-type", "cdylib"]
    if sys.platform == "darwin":
        cmd += ["--", "-C", "link-arg=-undefined", "-C", "link-arg=dynamic_lookup"]
    res = subprocess.run(cmd, cwd=CRATE)
    if res.returncode != 0:
        cmd_online = [c for c in cmd if c != "--offline"]
        subprocess.run(cmd_online, cwd=CRATE, check=True)

    if sys.platform == "win32":
        names, suffix = ["normet_rust.dll"], ".pyd"
    elif sys.platform == "darwin":
        names, suffix = ["libnormet_rust.dylib"], ".abi3.so"
    else:
        names, suffix = ["libnormet_rust.so"], ".abi3.so"

    built = os.path.join(CRATE, "target", "release")
    src = next((os.path.join(built, n) for n in names if os.path.exists(os.path.join(built, n))), None)
    if src is None:
        print(f"cargo wrote none of {names} in {built}", file=sys.stderr)
        return 1

    dst_pkg = os.path.join(PKG, "normet_rust" + suffix)
    _atomic_install(src, dst_pkg)
    print(f"{os.path.relpath(dst_pkg, ROOT)}  ({os.path.getsize(dst_pkg):,} bytes)")

    # Keep any installed site-packages `normet_rust` extension in sync as well.
    platlib = sysconfig.get_path("platlib")
    if platlib:
        sp_dir = os.path.join(platlib, "normet_rust")
        if os.path.isdir(sp_dir):
            dst_sp = os.path.join(sp_dir, "normet_rust" + suffix)
            _atomic_install(src, dst_sp)
            print(f"{dst_sp}  ({os.path.getsize(dst_sp):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
