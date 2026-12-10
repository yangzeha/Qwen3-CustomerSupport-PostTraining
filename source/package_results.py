"""Build a deterministic-ish project archive and SHA-256 manifest.

Usage (PowerShell):
  python source/package_results.py --root . --output ..\qwen3_customer_support_posttraining_v2_results.zip

The manifest intentionally does not hash itself or the archive containing it.
"""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import zipfile

EXCLUDED_NAMES = {".env", ".env.local", "id_rsa", "id_ed25519", "known_hosts"}
EXCLUDED_SUFFIXES = {".pyc", ".pid", ".p12", ".pfx", ".pem", ".key"}
EXCLUDED_DIRS = {"__pycache__", ".git", ".venv", "venv", "node_modules"}
MANIFEST_REL = Path("reports/SHA256SUMS_20261210.txt")


def excluded(path: Path) -> bool:
    if any(part in EXCLUDED_DIRS for part in path.parts):
        return True
    if path.name in EXCLUDED_NAMES or path.suffix.lower() in EXCLUDED_SUFFIXES:
        return True
    if path.name.startswith(".env."):
        return True
    # The 3.8 GB base model is referenced by its SHA-256 lock but is not copied
    # into the result archive. Adapters alone are not a runnable base model.
    if path.parts and path.parts[0].lower() == "models":
        return True
    return False


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    if not root.is_dir() or root == output or root in output.parents:
        raise ValueError("Output must be outside the project root")
    files = sorted(p for p in root.rglob("*") if p.is_file()
                   and not excluded(p.relative_to(root))
                   and p.relative_to(root) != MANIFEST_REL)
    manifest = root / MANIFEST_REL
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write("# SHA-256 for project files included in the results archive.\n")
        stream.write("# This manifest and the ZIP container are intentionally not self-hashed.\n")
        for path in files:
            stream.write(f"{sha256(path)}  {path.relative_to(root).as_posix()}\n")
    files.append(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=6, allowZip64=True) as archive:
        for path in files:
            archive.write(path, Path(root.name) / path.relative_to(root))
    print(f"root={root}")
    print(f"files={len(files)}")
    print(f"archive={output}")
    print(f"archive_bytes={output.stat().st_size}")
    print(f"manifest={manifest}")
    print(f"manifest_entries={len(files)-1}")


if __name__ == "__main__":
    main()
