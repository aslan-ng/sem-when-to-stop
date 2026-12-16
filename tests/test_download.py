import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from reliable_sem.download import HTTPRangeReader, RangeUnavailable, prepare


def test_range_refusal_never_reads_full_response(monkeypatch):
    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, *args):
            raise AssertionError("Must not read full archive")

    monkeypatch.setattr("urllib.request.urlopen", lambda *a, **k: Response())
    with pytest.raises(RangeUnavailable):
        HTTPRangeReader("https://example.invalid/a.zip")


def test_seekable_range_reader_handles_zip_and_crc(monkeypatch):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr("safe.txt", b"hello" * 500)
    payload = buffer.getvalue()

    class Response:
        status = 206

        def __init__(self, start, end):
            self.start, self.end = start, end
            self.headers = {"Content-Range": f"bytes {start}-{end}/{len(payload)}"}

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def read(self, *args):
            return payload[self.start : self.end + 1]

    def open_(request, **kwargs):
        start, end = map(
            int, request.headers["Range"].removeprefix("bytes=").split("-")
        )
        return Response(start, end)

    monkeypatch.setattr("urllib.request.urlopen", open_)
    monkeypatch.setattr("time.sleep", lambda _: None)
    with (
        HTTPRangeReader("https://example.invalid/a.zip") as remote,
        zipfile.ZipFile(remote) as z,
    ):
        assert z.read("safe.txt") == b"hello" * 500


def make_raw(tmp_path):
    rows = []
    for region in range(12):
        mask = np.zeros((16, 18, 3), np.uint8)
        mask[:] = (0, 0, 255)
        mask[4:10, 5:11] = (255, 0, 255)
        for n, view in enumerate(("bse_low", "bse_high", "se_low", "se_high")):
            fid = 4 * region + n
            rows.append(
                dict(
                    roi=f"roi{region}",
                    specimen=f"specimen{region // 4}",
                    view=view,
                    file_id=str(fid),
                    dwell_s=str(1e-5 if view.endswith("high") else 3e-7),
                )
            )
            for sub, array, name in [
                ("Images", np.full((16, 18), fid, np.uint8), f"{fid}.png"),
                ("Masks", mask, f"{fid}_Mask.png"),
            ]:
                (tmp_path / sub).mkdir(exist_ok=True)
                Image.fromarray(array).save(tmp_path / sub / name)
    return rows


def test_common_crop_and_identical_labels(tmp_path):
    rows = make_raw(tmp_path)
    prepare(tmp_path, tmp_path / "prepared", rows, crop=8)
    for row in rows:
        image = np.load(
            tmp_path / "prepared/images" / f"{row['roi']}__{row['view']}.npy"
        )
        assert image.shape == (8, 8)
    assert np.load(tmp_path / "prepared/labels/roi0.npy").sum() == 36


def test_mismatched_masks_fail_loudly(tmp_path):
    rows = make_raw(tmp_path)
    p = tmp_path / "Masks/1_Mask.png"
    mask = np.array(Image.open(p))
    mask[0, 0] = (255, 0, 255)
    Image.fromarray(mask).save(p)
    with pytest.raises(ValueError, match="Masks differ"):
        prepare(tmp_path, tmp_path / "prepared", rows)


def test_unknown_annotation_color_not_silently_background(tmp_path):
    rows = make_raw(tmp_path)
    for fid in range(4):
        p = tmp_path / f"Masks/{fid}_Mask.png"
        mask = np.array(Image.open(p))
        mask[0, 0] = (1, 2, 3)
        Image.fromarray(mask).save(p)
    with pytest.raises(ValueError, match="Unknown annotation"):
        prepare(tmp_path, tmp_path / "prepared", rows)


def test_selection_is_complete_and_numeric_dwell_valid():
    with (Path(__file__).parents[1] / "data/selection.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert (
        len(rows) == 48
        and len({r["roi"] for r in rows}) == 12
        and len({r["specimen"] for r in rows}) == 3
    )
    assert {float(r["dwell_s"]) for r in rows if r["dwell_category"] == "low"} == {
        3e-7,
        5e-7,
    }
    assert {float(r["dwell_s"]) for r in rows if r["dwell_category"] == "high"} == {
        1e-5
    }
