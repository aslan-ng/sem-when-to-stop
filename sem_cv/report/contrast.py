"""How carbide and matrix differ per region: brightness and roughness in fast SE, brightness in fast BSE.

Run from the repository root: python sem_cv/report/contrast.py
A look at the reference masks after the experiments, to explain the failure in AsCast. No model
uses these numbers.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / ".cache/processed"
FIELDS = (
    "roi",
    "brightness_carbide",
    "brightness_matrix",
    "roughness_carbide",
    "roughness_matrix",
    "bse_brightness_carbide",
    "bse_brightness_matrix",
)


def measure(image: np.ndarray, carbide: np.ndarray) -> tuple[float, ...]:
    """Brightness runs from 0 to 1 after the models' own scaling. Roughness is the standard
    deviation of the slightly blurred image in 15 x 15 pixels, at least 12 pixels from an edge."""
    low, high = np.percentile(image, [1, 99])
    grey = np.clip((image - low) / (high - low), 0, 1)
    calm = nd.gaussian_filter(grey, 2)
    rough = np.sqrt(np.maximum(nd.uniform_filter(calm**2, 15) - nd.uniform_filter(calm, 15) ** 2, 0))
    inner = [nd.binary_erosion(phase, iterations=12) for phase in (carbide, ~carbide)]
    return (grey[carbide].mean(), grey[~carbide].mean(), *(rough[phase].mean() for phase in inner))


def main() -> None:
    images = sorted((DATA / "images").glob("*__se_low.npy"))
    if not images:
        raise SystemExit("Prepare the images first, see sem_cv/README.md")
    rows = []
    for path in images:
        roi = path.name.removesuffix("__se_low.npy")
        carbide = np.load(DATA / "labels" / f"{roi}.npy").astype(bool)
        bse = np.load(path.with_name(f"{roi}__bse_low.npy")).astype(float)
        rows.append((roi, *measure(np.load(path).astype(float), carbide), *measure(bse, carbide)[:2]))
    with (HERE / "contrast.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows((roi, *(round(float(v), 6) for v in values)) for roi, *values in rows)
    for roi, carbide, matrix, smooth, rough, bse_carbide, bse_matrix in rows:
        print(
            f"{roi:28s} SE: matrix {matrix - carbide:+.2f} brighter and {rough / smooth:.2f} times as rough as"
            f" the carbide. BSE: carbide {bse_carbide:.2f}, matrix {bse_matrix:.2f}"
        )


if __name__ == "__main__":
    main()
