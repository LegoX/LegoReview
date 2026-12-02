#!/usr/bin/env python3
"""Fetch the pinned Trace-Crafter conversion dependency without redistributing it."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[2]
REVISION = "5e9575a63f59b704c98776399a9502443918e356"
URL = f"https://codeload.github.com/LegoX/LegoFlow-Trace-Crafter/tar.gz/{REVISION}"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    target = ROOT / "third_party/legoflow_trace_crafter"
    receipt = ROOT / "third_party/crafter_installation.json"
    if receipt.exists():
        previous = json.loads(receipt.read_text())
        if previous["revision"] != REVISION:
            raise SystemExit(
                "Existing dependency revision differs; use a fresh checkout."
            )
        for name, digest in previous["files"].items():
            p = target / name
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
                raise SystemExit(f"Existing dependency differs: {name}")
        print(f"Trace-Crafter {REVISION}: existing installation verified")
        return
    if target.exists() and any(p.suffix == ".py" for p in target.rglob("*")):
        raise SystemExit(
            "Unverified dependency exists; move it aside before bootstrap."
        )
    request = urllib.request.Request(
        URL, headers={"User-Agent": "LegoReview-bootstrap"}
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        payload = response.read()
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        prefix = f"LegoFlow-Trace-Crafter-{REVISION}/src/legoflow_trace_crafter/"
        for member in archive:
            if not member.name.startswith(prefix) or not member.isfile():
                continue
            relative = PurePosixPath(member.name[len(prefix) :])
            if ".." in relative.parts or relative.is_absolute():
                raise SystemExit("Unsafe archive path")
            data = archive.extractfile(member).read()
            dest = target.joinpath(*relative.parts)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            files[str(relative)] = hashlib.sha256(data).hexdigest()
    if not (target / "openhands/common.py").is_file():
        raise SystemExit("Pinned archive lacks the expected conversion module")
    receipt.write_text(
        json.dumps(
            {
                "repository": "LegoX/LegoFlow-Trace-Crafter",
                "revision": REVISION,
                "archive_sha256": hashlib.sha256(payload).hexdigest(),
                "files": files,
            },
            indent=2,
        )
        + "\n"
    )
    print(f"Trace-Crafter {REVISION}: {len(files)} files installed and hashed")


if __name__ == "__main__":
    main()
