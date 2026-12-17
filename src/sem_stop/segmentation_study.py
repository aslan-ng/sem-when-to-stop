"""Grouped tuning helpers for the HCCI fixed-view segmentation study."""

from collections import defaultdict
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from openpyxl import load_workbook
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_laplace
from sklearn.ensemble import RandomForestClassifier

from reliable_sem.core import iou
from .supervised import pixel_features


def center_crop(image: Image.Image, side: int = 1024) -> np.ndarray:
    if min(image.size) < side:
        raise ValueError(f"Image {image.size} is smaller than the benchmark crop")
    x, y = (image.width - side) // 2, (image.height - side) // 2
    return np.asarray(image.crop((x, y, x + side, y + side)))


def extra_views(
    archive: Path, workbook: Path, view: str, excluded_instruments: tuple = ()
) -> dict:
    """One deterministic low-dwell image per other instrument and training ROI."""
    detector, dwell = view.split("_")
    groups = defaultdict(list)
    with workbook.open("rb") as f:
        book = load_workbook(f, read_only=True, data_only=True)
        rows = iter(book.active.values)
        keys = next(rows)
        for row in rows:
            r = dict(zip(keys, row))
            if (
                r["SEM"] not in ("Helios NanoLab", *excluded_instruments)
                and r["Detector"] == detector.upper()
                and r["Dwell Time cat"] == dwell
            ):
                key = (r["Sample"], r["Kind"], r["Etching"], r["SEM"])
                groups[key].append((abs(r["Voltage"] - 10000), r["File Name"]))
        book.close()

    result = defaultdict(list)
    with ZipFile(archive) as z:
        names = set(z.namelist())
        for (specimen, *_), candidates in sorted(groups.items()):
            for _, fid in sorted(candidates):
                image_path, mask_path = f"Images/{fid}.png", f"Masks/{fid}_Mask.png"
                if {image_path, mask_path} <= names:
                    with Image.open(BytesIO(z.read(image_path))) as im, Image.open(
                        BytesIO(z.read(mask_path))
                    ) as label:
                        if im.size != label.size or min(im.size) < 1024:
                            continue
                        x = center_crop(im.convert("L"))
                        rgb = center_crop(label.convert("RGB"))
                        mask = np.all(rgb == (255, 0, 255), axis=-1)
                    result[specimen].append((f"archive:{fid}", x, mask))
                    break
    return dict(result)


def forest_features(image: np.ndarray, recipe: dict) -> np.ndarray:
    base = pixel_features(image, recipe["scales"])
    if not (recipe.get("texture") or recipe.get("local_contrast")):
        return base
    x = base[:, 0].reshape(image.shape)
    extra = []
    if recipe.get("texture"):
        for scale in (2, 8):
            extra.append(gaussian_laplace(x, scale) * scale**2)
            dxx = gaussian_filter(x, scale, order=(0, 2)) * scale**2
            dyy = gaussian_filter(x, scale, order=(2, 0)) * scale**2
            dxy = gaussian_filter(x, scale, order=(1, 1)) * scale**2
            discriminant = np.hypot(dxx - dyy, 2 * dxy)
            extra.extend(((dxx + dyy + discriminant) / 2, (dxx + dyy - discriminant) / 2))
    if recipe.get("local_contrast"):
        mean = gaussian_filter(x, 12)
        sd = np.sqrt(np.maximum(gaussian_filter(x * x, 12) - mean**2, 1e-4))
        extra.append(np.clip((x - mean) / sd, -4, 4))
    return np.column_stack([base, *(v.ravel() for v in extra)])


def feature_key(recipe: dict) -> tuple:
    return (tuple(recipe["scales"]), bool(recipe.get("texture")), bool(recipe.get("local_contrast")))


def forest_fit(samples, recipe, seed, threads, feature_cache):
    rng = np.random.default_rng(seed)
    features, targets = [], []
    for name, image, mask in samples:
        key = name, feature_key(recipe)
        if key not in feature_cache:
            feature_cache[key] = forest_features(image, recipe)
        pixels = recipe["pixels"] // 2 if name.startswith("archive:") else recipe["pixels"]
        idx = rng.choice(mask.size, min(pixels, mask.size), replace=False)
        features.append(feature_cache[key][idx])
        targets.append(mask.ravel()[idx])
        # Archive views are used by only two recipes. Retain the canonical maps only.
        if name.startswith("archive:"):
            del feature_cache[key]
    return RandomForestClassifier(
        n_estimators=recipe["trees"], max_depth=recipe["depth"],
        min_samples_leaf=recipe["min_leaf"], max_features=recipe["max_features"],
        class_weight=recipe.get("class_weight"), n_jobs=threads, random_state=seed,
    ).fit(np.concatenate(features), np.concatenate(targets))


def forest_probability(model, name, image, recipe, feature_cache, stride=1):
    key = name, feature_key(recipe)
    if key not in feature_cache:
        feature_cache[key] = forest_features(image, recipe)
    x = feature_cache[key].reshape(*image.shape, -1)[::stride, ::stride]
    flat = x.reshape(-1, x.shape[-1])
    p = np.empty(len(flat), dtype=np.float32)
    weights = model.classes_.astype(np.float32)
    for start in range(0, len(flat), 131072):
        p[start:start + 131072] = model.predict_proba(flat[start:start + 131072]) @ weights
    return p.reshape(x.shape[:2])


def measurements(probability, target, threshold):
    mask = probability >= threshold
    return 100 * abs(float(mask.mean()) - float(target.mean())), iou(mask, target)


def ranking(rows, tolerance, objective):
    mae = float(np.mean([r[0] for r in rows]))
    hit = int(sum(r[0] <= tolerance for r in rows))
    overlap = float(np.mean([r[1] for r in rows]))
    return (-hit, mae, -overlap) if objective == "hits" else (mae, -hit, -overlap)
