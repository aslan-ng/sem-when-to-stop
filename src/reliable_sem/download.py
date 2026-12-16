"""Fetch selected ZIP members, verify alignment, and prepare the challenge."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import openpyxl
from PIL import Image


class RangeUnavailable(RuntimeError):
    """Server refused a precise HTTP Range request; no full download is attempted."""


class HTTPRangeReader(io.RawIOBase):
    """Seekable HTTPS file backed by strict ranges (also supports ZIP64 via zipfile)."""

    def __init__(self, url: str):
        super().__init__()
        self.url, self.pos, self.size = url, 0, None
        self.bytes_received = 0
        self._last_request = 0.0
        self._cache_start, self._cache = 0, b""
        self._fetch(0, 0)

    def _fetch(self, start: int, end: int) -> bytes:
        time.sleep(max(0.0, 0.55 - (time.monotonic() - self._last_request)))
        self._last_request = time.monotonic()
        req = urllib.request.Request(
            self.url,
            headers={
                "Range": f"bytes={start}-{end}",
                "Accept-Encoding": "identity",
                "User-Agent": "michack3-reliable-sem/0.1",
            },
        )
        with urllib.request.urlopen(req, timeout=90) as response:
            # Check status BEFORE reading a potentially 4.3 GB body.
            if response.status != 206:
                raise RangeUnavailable(
                    f"HTTP {response.status}: server did not honor Range; use --archive or explicitly --allow-full-download"
                )
            match = re.fullmatch(
                r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", "")
            )
            if not match or (int(match[1]), int(match[2])) != (start, end):
                raise RangeUnavailable("Unexpected Content-Range")
            size = int(match[3])
            if self.size is not None and self.size != size:
                raise RuntimeError("Remote archive changed size during retrieval")
            self.size = size
            data = response.read(end - start + 2)
            if len(data) != end - start + 1:
                raise IOError("Truncated or excessive range response")
            self.bytes_received += len(data)
            return data

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        position = (
            offset
            if whence == 0
            else self.pos + offset
            if whence == 1
            else self.size + offset
        )
        if position < 0:
            raise ValueError("negative seek")
        self.pos = position
        return position

    def read(self, size=-1):
        count = (
            self.size - self.pos
            if size is None or size < 0
            else min(size, self.size - self.pos)
        )
        if count <= 0:
            return b""
        parts = []
        while count:
            offset = self.pos - self._cache_start
            if not 0 <= offset < len(self._cache):
                self._cache_start = self.pos
                self._cache = self._fetch(
                    self.pos, min(self.size - 1, self.pos + max(count, 2**20) - 1)
                )
                offset = 0
            part = self._cache[offset : offset + count]
            parts.append(part)
            self.pos += len(part)
            count -= len(part)
        return b"".join(parts)


def digest(path: Path, algorithm="md5"):
    h = hashlib.new(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def rows_from_manifest(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def verify_metadata(payload, rows):
    workbook = openpyxl.load_workbook(
        io.BytesIO(payload), read_only=True, data_only=True
    )
    values = iter(workbook.active.values)
    headers = next(values)
    id_column = list(headers).index("File Name")
    source = {
        int(r[id_column]): dict(zip(headers, r))
        for r in values
        if r[id_column] is not None
    }
    for row in rows:
        actual = source[int(row["file_id"])]
        expected = {
            "SEM": "Helios NanoLab",
            "Detector": row["detector"],
            "Sample": row["specimen"],
            "Dwell Time cat": row["dwell_category"],
        }
        for key, value in expected.items():
            if actual[key] != value:
                raise ValueError(f"Metadata mismatch: {row['file_id']} {key}")
        if not np.isclose(float(actual["Voltage"]), 10000):
            raise ValueError("Voltage mismatch")
        if not np.isclose(
            float(actual["Dwell Time"]), float(row["dwell_s"]), rtol=1e-5, atol=1e-12
        ):
            raise ValueError("Numeric dwell mismatch")
        roi = "_".join(str(actual[k]) for k in ("Sample", "Kind", "Etching"))
        if roi != row["roi"]:
            raise ValueError("ROI mismatch")
    workbook.close()


def prepare(raw: Path, output: Path, rows, crop=1024):
    """Verify all four masks and frames, then apply the identical centered crop."""
    from collections import defaultdict

    grouped = defaultdict(list)
    for row in rows:
        grouped[row["roi"]].append(row)
    if len(grouped) != 12 or len(rows) != 48:
        raise ValueError("Expected exactly 12 regions and 48 acquisitions")
    (output / "images").mkdir(parents=True, exist_ok=True)
    (output / "labels").mkdir(exist_ok=True)
    index = []
    for roi, group in sorted(grouped.items()):
        if {r["view"] for r in group} != {
            "bse_low",
            "bse_high",
            "se_low",
            "se_high",
        } or len(group) != 4:
            raise ValueError(f"Incomplete view set for {roi}")
        images, reference = {}, None
        for row in group:
            fid = row["file_id"]
            with Image.open(raw / f"Images/{fid}.png") as im:
                image = np.asarray(im.convert("RGB"))
            if not (
                np.array_equal(image[..., 0], image[..., 1])
                and np.array_equal(image[..., 1], image[..., 2])
            ):
                raise ValueError("Expected grayscale RGB source image")
            with Image.open(raw / f"Masks/{fid}_Mask.png") as im:
                rgb = np.asarray(im.convert("RGB"))
            if image.shape != rgb.shape:
                raise ValueError("Image/mask frame mismatch")
            if reference is not None and not np.array_equal(reference, rgb):
                raise ValueError(
                    f"Masks differ across views in {roi}; cannot claim aligned common labels"
                )
            palette = {
                (0, 0, 255),
                (0, 255, 255),
                (255, 0, 255),
                (135, 100, 65),
                (0, 255, 0),
                (255, 255, 0),
                (247, 148, 29),
            }
            packed = (
                (rgb[..., 0].astype(np.uint32) << 16)
                | (rgb[..., 1].astype(np.uint32) << 8)
                | rgb[..., 2]
            )
            allowed = {(r << 16) | (g << 8) | b for r, g, b in palette}
            if not set(np.unique(packed)) <= allowed:
                raise ValueError("Unknown annotation colors")
            reference = rgb
            images[row["view"]] = image[..., 0]
        h, w = reference.shape[:2]
        side_h, side_w = (h, w) if crop == 0 else (min(crop, h), min(crop, w))
        top, left = (h - side_h) // 2, (w - side_w) // 2
        sl = np.s_[top : top + side_h, left : left + side_w]
        mask = np.all(reference == (255, 0, 255), axis=-1)[sl]
        for view, image in images.items():
            np.save(output / "images" / f"{roi}__{view}.npy", image[sl])
        np.save(output / "labels" / f"{roi}.npy", mask)
        index.append(
            {
                "roi": roi,
                "specimen": group[0]["specimen"],
                "crop_yxhw": [top, left, side_h, side_w],
                "original_hw": [h, w],
                "views": {
                    r["view"]: {
                        "file_id": int(r["file_id"]),
                        "dwell_s": float(r["dwell_s"]),
                    }
                    for r in group
                },
            }
        )
    (output / "index.json").write_text(
        json.dumps({"synthetic": False, "regions": index}, indent=2) + "\n"
    )


def fetch_members(archive, raw, rows):
    members = ["Metadata_All_Samples.xlsx", "Classes.txt"]
    for row in rows:
        members += [f"Images/{row['file_id']}.png", f"Masks/{row['file_id']}_Mask.png"]
    checksums = {}
    with zipfile.ZipFile(archive) as z:
        for i, member in enumerate(members, 1):
            info = z.getinfo(member)
            if info.file_size > 100 * 2**20:
                raise ValueError(f"Unexpected oversized member: {member}")
            target = raw / member
            # Never extract arbitrary paths from a remote ZIP.
            payload = z.read(info)  # validates ZIP CRC before writing
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            checksums[member] = {
                "sha256": hashlib.sha256(payload).hexdigest(),
                "zip_crc32": f"{info.CRC:08x}",
            }
            print(f"[{i}/{len(members)}] {member}", flush=True)
    (raw / "checksums.json").write_text(json.dumps(checksums, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=Path("data/selection.csv"))
    p.add_argument("--source", type=Path, default=Path("data/source.json"))
    p.add_argument("--raw", type=Path, default=Path("data/raw"))
    p.add_argument("--output", type=Path, default=Path("data/processed"))
    p.add_argument(
        "--archive", type=Path, help="existing original ZIP; verifies published MD5"
    )
    p.add_argument(
        "--allow-full-download",
        action="store_true",
        help="explicitly allow a ~4.3 GB download if Range unavailable",
    )
    p.add_argument(
        "--prepare-only",
        action="store_true",
        help="prepare already fetched selected members",
    )
    p.add_argument(
        "--crop",
        type=int,
        default=1024,
        help="identical centered crop side; 0 means full frame",
    )
    args = p.parse_args()
    if args.crop < 0:
        p.error("--crop must be >= 0")
    source = json.loads(args.source.read_text())
    rows = rows_from_manifest(args.manifest)
    args.raw.mkdir(parents=True, exist_ok=True)
    if not args.prepare_only:
        if args.archive:
            if digest(args.archive) != source["archive_md5"]:
                raise ValueError("Archive MD5 mismatch")
            fetch_members(args.archive, args.raw, rows)
        else:
            try:
                remote = HTTPRangeReader(source["url"])
                if remote.size != source["archive_bytes"]:
                    raise ValueError("Unexpected archive size")
                with remote:
                    fetch_members(remote, args.raw, rows)
                print(
                    f"Transferred {remote.bytes_received / 2**20:.1f} MiB via HTTP Range"
                )
            except RangeUnavailable:
                if not args.allow_full_download:
                    raise
                full = args.raw / source["archive"]
                with (
                    urllib.request.urlopen(source["url"], timeout=90) as response,
                    full.open("wb") as dest,
                ):
                    shutil.copyfileobj(response, dest, 2**20)
                if digest(full) != source["archive_md5"]:
                    raise ValueError("Archive MD5 mismatch")
                fetch_members(full, args.raw, rows)
    verify_metadata((args.raw / "Metadata_All_Samples.xlsx").read_bytes(), rows)
    # The public palette defines the target; abort if a new version changes it.
    classes = (args.raw / "Classes.txt").read_text()
    if not re.search(
        r'"EutecticCarbides_all"\s*:\s*\(\s*255\s*,\s*0\s*,\s*255\s*\)', classes
    ):
        raise ValueError("Unexpected carbide palette")
    prepare(args.raw, args.output, rows, args.crop)
    print(f"Prepared 12 ROIs / 48 images at {args.output}")


if __name__ == "__main__":
    main()
