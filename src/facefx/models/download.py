"""Download catalog models into ``models/`` with size and SHA-256 checks.

    python -m facefx.models.download --list
    python -m facefx.models.download                      # permissive licences only
    python -m facefx.models.download --accept-restricted  # every benchmark candidate
    python -m facefx.models.download --models yunet,inswapper_128_fp16 --accept-restricted

Models whose licence is restricted or unclear are only fetched with
``--accept-restricted``: you confirm that your use is personal, non-commercial
and covered by the terms printed for each model.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

from .. import paths
from .catalog import CATALOG, ModelEntry, get

_CHUNK = 1 << 20
_USER_AGENT = "facefx-model-downloader"


def local_path(entry: ModelEntry, models_dir: Path | None = None) -> Path:
    """Path of the file that inference loads for ``entry``."""
    return (models_dir or paths.models_dir()) / entry.model_filename


def is_present(entry: ModelEntry, models_dir: Path | None = None) -> bool:
    return local_path(entry, models_dir).is_file()


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def verify(entry: ModelEntry, path: Path) -> None:
    """Raise ValueError when the downloaded file is not the catalogued one."""
    size = path.stat().st_size
    if size != entry.size_bytes:
        raise ValueError(f"{path.name}: size {size} bytes, expected {entry.size_bytes}")
    if entry.sha256:
        actual = sha256_of(path)
        if actual != entry.sha256:
            raise ValueError(f"{path.name}: SHA-256 {actual}, expected {entry.sha256}")


def _fetch(url: str, destination: Path, expected: int) -> None:
    partial = destination.with_name(destination.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=60) as response, open(partial, "wb") as out:
        done = 0
        last_shown = -1
        while chunk := response.read(_CHUNK):
            out.write(chunk)
            done += len(chunk)
            percent = int(100 * done / expected) if expected else 0
            if percent != last_shown and percent % 10 == 0:
                print(f"    {percent:3d}%  {done / 2**20:8.1f} MB", flush=True)
                last_shown = percent
    partial.replace(destination)


def ensure(entry: ModelEntry, models_dir: Path | None = None, *, force: bool = False) -> Path:
    """Download ``entry`` if needed and return the path inference should load."""
    models_dir = models_dir or paths.models_dir()
    models_dir.mkdir(parents=True, exist_ok=True)
    download_to = models_dir / entry.filename
    target = local_path(entry, models_dir)

    if force or not download_to.is_file():
        print(f"  downloading {entry.filename} ({entry.size_bytes / 2**20:.1f} MB)")
        _fetch(entry.url, download_to, entry.size_bytes)
    try:
        verify(entry, download_to)
    except ValueError:
        download_to.unlink(missing_ok=True)
        raise

    if entry.archive_member and (force or not target.is_file()):
        with zipfile.ZipFile(download_to) as archive:
            target.write_bytes(archive.read(entry.archive_member))
    return target


def _print_catalog() -> None:
    print(f"{'key':32} {'role':10} {'size MB':>8}  {'status':11} present  licence")
    for entry in CATALOG.values():
        print(
            f"{entry.key:32} {entry.role:10} {entry.size_bytes / 2**20:8.1f}  "
            f"{entry.license_status:11} {'yes' if is_present(entry) else 'no ':7}  {entry.license}"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download benchmark candidate models.")
    parser.add_argument("--list", action="store_true", help="show the catalog and exit")
    parser.add_argument("--models", default="", help="comma-separated keys (default: all)")
    parser.add_argument(
        "--accept-restricted",
        action="store_true",
        help="also fetch models with restricted or unclear licences (personal, non-commercial use)",
    )
    parser.add_argument("--force", action="store_true", help="download again even if present")
    args = parser.parse_args(argv)

    if args.list:
        _print_catalog()
        return 0

    try:
        entries = [get(key.strip()) for key in args.models.split(",") if key.strip()] or list(CATALOG.values())
    except KeyError as exc:
        print(exc.args[0], file=sys.stderr)
        return 2

    failures = 0
    skipped: list[ModelEntry] = []
    for entry in entries:
        if entry.needs_acceptance and not args.accept_restricted:
            skipped.append(entry)
            continue
        print(f"{entry.key}  [{entry.license_status}]  {entry.license}")
        try:
            ensure(entry, force=args.force)
            print("  ok")
        except Exception as exc:  # network, disk, checksum: report and continue
            failures += 1
            print(f"  FAILED: {type(exc).__name__}: {exc}", file=sys.stderr)

    if skipped:
        print("\nNot downloaded (licence restricted or unclear; add --accept-restricted):")
        for entry in skipped:
            print(f"  {entry.key}: {entry.license}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
