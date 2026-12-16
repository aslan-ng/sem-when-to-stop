"""Generate procedural data for software checks; not experimental evidence."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter


def make_demo(path, side=96, seed=7):
    path = Path(path)
    for name in ("images", "labels"):
        (path / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    regions = []
    for specimen in range(3):
        for region in range(4):
            roi = f"synthetic_{specimen}_{region}"
            field = gaussian_filter(rng.normal(size=(side, side)), 3)
            mask = field > np.quantile(field, 0.68 + 0.02 * specimen)
            views = {}
            for detector in ("bse", "se"):
                for dwell in ("low", "high"):
                    view = f"{detector}_{dwell}"
                    contrast = 0.48 if detector == "bse" else -0.38
                    base = 0.45 + contrast * (mask.astype(float) - 0.3)
                    noise = 0.04 if dwell == "high" else 0.08 + 0.06 * region
                    image = np.clip(base + rng.normal(0, noise, base.shape), 0, 1)
                    np.save(
                        path / "images" / f"{roi}__{view}.npy", np.uint8(image * 255)
                    )
                    views[view] = {
                        "dwell_s": 1e-5
                        if dwell == "high"
                        else (3e-7 if region % 2 else 5e-7)
                    }
            np.save(path / "labels" / f"{roi}.npy", mask)
            regions.append(
                {
                    "roi": roi,
                    "specimen": f"synthetic_{specimen}",
                    "views": views,
                    "crop_yxhw": [0, 0, side, side],
                    "original_hw": [side, side],
                }
            )
    (path / "index.json").write_text(
        json.dumps({"synthetic": True, "regions": regions}, indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=Path("data/demo"))
    p.add_argument("--side", type=int, default=96)
    a = p.parse_args()
    make_demo(a.output, a.side)
    print(f"Synthetic software demo at {a.output}; not scientific evidence")


if __name__ == "__main__":
    main()
