"""Install the held-out encoder weights from the "Held-out encoders v1" release.

The release (tag ``heldout-encoders-v1`` of sogandstormesalehi/nevo-project) holds a
``manifest.json`` and, per encoder, a tar archive split into parts smaller than 2 GiB. This script joins the parts, checks every part
and every extracted file against the SHA-256 hashes in the manifest, and moves each encoder
directory into place only once it is complete. The result is the layout that
``encoders.load_heldout_encoder`` reads (``<root>/s3d/``, ``<root>/internvideo2/``); the default
root is ``heldout_encoders/`` at the top of this repository.

    # 1. download the release assets
    gh release download heldout-encoders-v1 --repo sogandstormesalehi/nevo-project --dir release
    # 2. install and verify
    python experiments/heldout_encoders/fetch_release.py install --manifest release/manifest.json \\
        --assets release

Instead of ``--assets``, ``install --url`` with
https://github.com/sogandstormesalehi/nevo-project/releases/download/heldout-encoders-v1
downloads the parts directly (public release only). NEvo's own V-JEPA 2 encoder comes from the Hugging Face Hub and is not
part of this release.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tarfile
import tempfile
from pathlib import Path, PurePosixPath
from urllib.request import urlopen

HELDOUT_MODELS = ("s3d", "internvideo2")
RELEASE_URL = "https://github.com/sogandstormesalehi/nevo-project/releases/download/heldout-encoders-v1"
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "heldout_encoders"
CHUNK = 8 * 1024**2


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            sha.update(chunk)
    return sha.hexdigest()


def safe_relative(value: str) -> Path:
    p = PurePosixPath(value)
    if not p.parts or p.is_absolute() or ".." in p.parts or "\\" in value or str(p) != value:
        raise ValueError(f"Unsafe path in release: {value!r}")
    return Path(value)


def check_manifest(manifest: dict, names: list[str]) -> None:
    if manifest.get("format") != 1:
        raise ValueError("Unsupported release manifest format")
    unknown = [n for n in names if n not in manifest["models"]]
    if unknown:
        raise ValueError(f"Release has no encoder(s) {unknown}; available: {sorted(manifest['models'])}")
    for n in names:
        if len(safe_relative(n).parts) != 1:
            raise ValueError(f"Encoder names must be single directory names: {n!r}")


def verify(root: Path, manifest: dict, names: list[str]) -> None:
    """Raise unless every file of ``names`` is present under ``root`` with the released hash."""
    check_manifest(manifest, names)
    for name in names:
        for rel, exp in manifest["models"][name]["files"].items():
            path = Path(root) / name / safe_relative(rel)
            if (not path.is_file() or path.is_symlink() or path.stat().st_size != exp["size"]
                    or digest(path) != exp["sha256"]):
                raise ValueError(f"Missing or corrupt encoder file: {path}")


def _claim_root(root: Path, manifest: dict) -> None:
    """Record the manifest in ``root``; refuse a root that already holds another release."""
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=root, delete=False) as out:
        json.dump(manifest, out, indent=2)
    os.chmod(out.name, 0o644)
    try:
        try:
            os.link(out.name, root / "manifest.json")
        except FileExistsError:
            if json.loads((root / "manifest.json").read_text()) != manifest:
                raise ValueError(f"{root} already holds a different release; use a fresh --root")
    finally:
        Path(out.name).unlink()


def install(manifest: dict, root: Path, names: list[str], assets: Path | None = None,
            url: str | None = None) -> None:
    if (assets is None) == (url is None):
        raise ValueError("Pass exactly one of assets or url")
    if url and not url.startswith("https://"):
        raise ValueError("Release downloads require HTTPS")
    check_manifest(manifest, names)
    root = Path(root)
    _claim_root(root, manifest)
    for name in names:
        entry, target = manifest["models"][name], root / name
        if target.exists():
            verify(root, manifest, [name])
            print(f"{name}: already installed and verified")
            continue
        # Build in a hidden temporary directory so that no partial encoder becomes visible.
        with tempfile.TemporaryDirectory(prefix=f".{name}-", dir=root) as tmp:
            tmp = Path(tmp)
            archive = tmp / "model.tar"
            with archive.open("xb") as joined:
                for part in entry["parts"]:
                    fname = safe_relative(part["name"])
                    if len(fname.parts) != 1:
                        raise ValueError(f"Release part must be a plain filename: {part['name']!r}")
                    print(f"{name}: {'downloading' if url else 'reading'} {fname}")
                    src = urlopen(f"{url.rstrip('/')}/{fname}", timeout=120) if url else (Path(assets) / fname).open("rb")
                    sha, size = hashlib.sha256(), 0
                    with src:
                        while chunk := src.read(CHUNK):
                            sha.update(chunk)
                            size += len(chunk)
                            if size > part["size"]:
                                raise ValueError(f"Oversized release part: {fname}")
                            joined.write(chunk)
                    if size != part["size"] or sha.hexdigest() != part["sha256"]:
                        raise ValueError(f"Corrupt or incomplete release part: {fname}")
            model_dir, seen = tmp / name, set()
            model_dir.mkdir()
            with tarfile.open(archive, "r:") as tar:
                for member in tar:
                    rel = safe_relative(member.name)
                    if (not member.isfile() or member.name not in entry["files"] or member.name in seen
                            or member.size != entry["files"][member.name]["size"]):
                        raise ValueError(f"Unexpected archive member: {member.name}")
                    dest = model_dir / rel
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as s, dest.open("xb") as d:
                        shutil.copyfileobj(s, d)
                    seen.add(member.name)
            archive.unlink()
            verify(tmp, manifest, [name])
            try:
                os.rename(model_dir, target)
            except OSError:                                   # a concurrent install won the race
                if not target.exists():
                    raise
                verify(root, manifest, [name])
        print(f"{name}: installed to {target}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for cmd in ("install", "verify"):
        s = sub.add_parser(cmd)
        s.add_argument("--manifest", type=Path, required=True, help="manifest.json from the release")
        s.add_argument("--root", type=Path, default=os.environ.get("NEVO_HELDOUT_ENCODERS", DEFAULT_ROOT),
                       help="install folder (default: $NEVO_HELDOUT_ENCODERS, else heldout_encoders/ in the repository root)")
        s.add_argument("--models", nargs="+", default=list(HELDOUT_MODELS))
        if cmd == "install":
            src = s.add_mutually_exclusive_group(required=True)
            src.add_argument("--assets", type=Path, help="folder with the downloaded .tar.part* files")
            src.add_argument("--url", help=f"release download URL, e.g. {RELEASE_URL}")
    a = p.parse_args()
    manifest = json.loads(a.manifest.read_text())
    if a.command == "install":
        install(manifest, a.root, a.models, assets=a.assets, url=a.url)
    verify(a.root, manifest, a.models)
    print(f"verified {', '.join(a.models)} under {a.root}")


if __name__ == "__main__":
    main()
