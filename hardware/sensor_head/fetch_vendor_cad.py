"""Download the manufacturers' CAD files that the sensor head build reads, and check each against its recorded hash.

Usage: python fetch_vendor_cad.py
The manufacturers' terms forbid republishing these files, so .gitignore lists each target. The script writes each
file to its target path, refuses a file whose SHA-256 differs from the recorded one, and prints where a person gets
the files that have no stable download URL. Paths are relative to the repository root.
"""

from __future__ import annotations

import hashlib
import io
import os
import sys
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    target: str
    member: str | None = None


@dataclass(frozen=True)
class ByHand:
    directory: str
    sha256: str
    source: str


DOWNLOADS = (
    Download(
        url="https://terra-1-g.djicdn.com/65c028cd298f4669a7f0e40e50ba1131/Mid360/mid-360-asm.stp",
        sha256="b93e9b51282ed319b6aa755e76a132c0eb03306da5f3b9676bcabf2e2ae25f02",
        target="hardware/sensor_head/vendor_cad/livox_mid-360-asm.stp",
    ),
    Download(
        url="https://orbbec-debian-repos-aws.s3.amazonaws.com/product/Gemini336_CAD_Files_V2.0.zip",
        sha256="79ee563a2917d94a829e26d27ea72f8ca9a97e1be274763777b8ba3ab02b2051",
        target="hardware/sensor_head/vendor_cad/orbbec_gemini-336_asm_v2.0.stp",
        member="Gemini336_CAD_Files_V2.0/3D/[3D][STP]Gemini 336 Asm with FOV_V2.0_20241107.stp",
    ),
)

JETSON = ByHand(
    directory="hardware/sensor_head/robot_cad/jetson",
    sha256="ff6695c2bf00ffa602f0637f58979ef0dd7e8ece507ee052cdad1d8e06496ee4",
    source="Export the team's robot assembly as 'HEXAPOD MKII ASSY.step' (Onshape, 2026-11-22), then run "
    "hardware/urdf_update/step_inventory.py and hardware/sensor_head/extract_jetson.py into the directory. "
    "The model's original source and terms are unknown.",
)


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def directory_sha256(path: Path) -> str:
    """SHA-256 of the lines '<file sha256>  <relative path>' of each file under path, in order of relative path."""
    files = sorted((p.relative_to(path).as_posix(), p) for p in path.rglob("*") if p.is_file())
    lines = "".join(f"{sha256(p.read_bytes())}  {name}\n" for name, p in files)
    return sha256(lines.encode())


def fetch(item: Download, root: Path) -> Path:
    """Write the file to root/target and return its path; raise ValueError if its SHA-256 differs from item.sha256."""
    target = root / item.target
    if target.is_file() and sha256(target.read_bytes()) == item.sha256:
        return target
    with urllib.request.urlopen(item.url) as response:
        data = response.read()
    if item.member is not None:
        data = zipfile.ZipFile(io.BytesIO(data)).read(item.member)
    if sha256(data) != item.sha256:
        raise ValueError(
            f"{item.url}: SHA-256 {sha256(data)} differs from the recorded {item.sha256}"
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, target)
    return target


def main() -> int:
    for item in DOWNLOADS:
        print("ok", fetch(item, ROOT).relative_to(ROOT))
    jetson = ROOT / JETSON.directory
    state = (
        "missing"
        if not jetson.is_dir()
        else ("ok" if directory_sha256(jetson) == JETSON.sha256 else "differs")
    )
    print(f"{state} {JETSON.directory}: get it by hand. {JETSON.source}")
    print(f"  expected directory SHA-256 {JETSON.sha256} (see directory_sha256)")
    return 1 if state == "differs" else 0


if __name__ == "__main__":
    sys.exit(main())
