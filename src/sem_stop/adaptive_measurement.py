"""Fixed SEM estimators and the evidence available before and after SE."""

from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import yaml

from reliable_sem.core import normalize
from .segmentation_study import extra_views, forest_fit, forest_probability, measurements

BSE, SE = "bse_low", "se_low"
FAMILIES = ("forest", "micronet")


@dataclass(frozen=True)
class MicronetPredictor:
    model: object
    recipe: dict
    threshold: float

    def __call__(self, roi, image):
        from .micronet import predict_probability
        return predict_probability(self.model, image, self.recipe) - self.threshold


@dataclass(frozen=True)
class Endpoint:
    """An acquisition-specific report; reference masks are scored separately."""

    margin: np.ndarray
    disagreement_pp: float

    @property
    def fraction(self):
        return float((self.margin >= 0).mean())

    @property
    def risk_features(self):
        return [self.disagreement_pp, float((abs(self.margin) < 0.10).mean())]


def endpoints(maps, baseline=None):
    f_bse, n_bse = (maps[f, BSE] for f in FAMILIES)
    f_se, n_se = (maps[f, SE] for f in FAMILIES)
    gap_bse = 100 * abs(float((f_bse >= 0).mean()) - float((n_bse >= 0).mean()))
    gap_se = 100 * abs(float((f_se >= 0).mean()) - float((n_se >= 0).mean()))
    dual = 0.25 * ((f_bse + n_bse) / 2) + 0.75 * ((f_se + n_se) / 2)
    result = {"bse": Endpoint(n_bse, gap_bse), "dual": Endpoint(dual, gap_se)}
    if baseline is not None:
        result["forest_se"] = Endpoint(baseline, 0)
    return result


def bse_features(endpoint, image):
    """Three pre-acquisition predictors of signed SE benefit."""
    x = normalize(image)
    return [
        endpoint.disagreement_pp,
        float(x.std()),
        float((x - gaussian_filter(x, 1)).std()),
    ]


def record(roi, specimen, held, trained, images, costs, estimate, truth):
    estimates = {}
    for key, endpoint in estimate.items():
        error, overlap = measurements(endpoint.margin, truth, 0)
        estimates[key] = dict(
            fraction=endpoint.fraction, error_pp=error, iou=overlap,
            risk_features=endpoint.risk_features,
        )
    return dict(
        roi=roi, specimen=specimen, held=held, trained=list(trained), bse_cost=costs[BSE],
        se_extra_cost=costs[SE], reference_fraction=float(truth.mean()),
        bse_features=bse_features(estimate["bse"], images[BSE]), estimates=estimates,
    )


class FixedEstimators:
    def __init__(
        self, dataset, results: Path, archive: Path, weights_path: Path, threads,
        excluded_instruments: tuple = (),
    ):
        import torch
        self.torch = torch
        torch.set_num_threads(threads)
        self.training = yaml.safe_load(Path("configs/micronet.yaml").read_text())
        study = yaml.safe_load(Path("configs/segmentation-study.yaml").read_text())
        with weights_path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != self.training["weights_sha256"]:
                raise ValueError("Unexpected MicroNet weights")
        self.weights = torch.load(weights_path, map_location="cpu", weights_only=True)
        self.study = study
        self.threads = threads
        self.results = results
        self.dataset = dataset
        self.folds = {
            held: (train, test) for held, train, test in dataset.folds()
        }
        self.canonical = {
            (r["roi"], view): dataset.image(r["roi"], view)
            for r in dataset.regions for view in (BSE, SE)
        }
        self.labels = {r["roi"]: dataset.label(r["roi"]) for r in dataset.regions}
        self.selection = {}
        for family in FAMILIES:
            for view in (BSE, SE):
                p = results / f"segmentation-study-{family}" / f"{view}_selection.json"
                self.selection[family, view] = json.loads(p.read_text())
        self.expanded = {
            view: extra_views(
                archive, dataset.path.parent / "raw/Metadata_All_Samples.xlsx",
                view, excluded_instruments,
            )
            for view in (BSE, SE)
        }
        self.forest_cache = {BSE: {}, SE: {}}

    def fit(self, held, train, seed, include_baseline=False):
        from .micronet import fit
        members = tuple(sorted({r["specimen"] for r in train}))
        if held in members:
            raise ValueError("Holdout specimen cannot enter model training")
        functions = {}
        for view in (BSE, SE):
            standard = [(r["roi"], self.canonical[r["roi"], view], self.labels[r["roi"]])
                        for r in train]
            extra = [row for group in members for row in self.expanded[view].get(group, ())]
            cache = self.forest_cache[view]
            for family in FAMILIES:
                name, threshold = self.selection[family, view][held]["selected"]["mae"]
                overrides = self.study[family][name]
                more = extra if overrides.get("extra_views") else []
                if family == "forest":
                    recipe = self.study["forest_defaults"] | overrides
                    model = forest_fit(standard + more, recipe, seed, self.threads, cache)
                    def forest(roi, image, model=model, recipe=recipe, cache=cache, cut=threshold):
                        return forest_probability(model, roi, image, recipe, cache) - cut
                    functions[family, view] = forest
                else:
                    recipe = self.training | overrides | {"seed": seed}
                    model = fit([s[1:] for s in standard], self.weights, recipe,
                                self.torch.device("cpu"), [s[1:] for s in more])
                    functions[family, view] = MicronetPredictor(model, recipe, threshold)
            if view == SE and include_baseline:
                recipe = self.study["forest_defaults"]
                model = forest_fit(standard, recipe, seed, self.threads, cache)
                def baseline(roi, image, model=model, recipe=recipe, cache=cache):
                    return forest_probability(model, roi, image, recipe, cache) - 0.5
                functions["reference", SE] = baseline
        return functions, members

    def costs(self, region):
        pixels = np.prod(region["crop_yxhw"][-2:])
        return {v: float(region["views"][v]["dwell_s"] * 1e6 * pixels) for v in (BSE, SE)}

    def predict(self, held, trained, funcs, test):
        rows = []
        for r in test:
            roi = r["roi"]
            images = {v: self.canonical[roi, v] for v in (BSE, SE)}
            maps = {key: predict(roi, images[key[1]]) for key, predict in funcs.items()}
            rows.append(record(roi, r["specimen"], held, trained, images, self.costs(r),
                               endpoints(maps, maps.get(("reference", SE))), self.labels[roi]))
        return rows

    def cached(self):
        rows = []
        with ExitStack() as stack:
            maps = {(f, v): stack.enter_context(np.load(
                self.results / f"segmentation-study-{f}" / f"{v}_probabilities.npz"
            )) for f in FAMILIES for v in (BSE, SE)}
            for held, (train, test) in self.folds.items():
                members = tuple(sorted({r["specimen"] for r in train}))
                for r in test:
                    roi = r["roi"]
                    scores = {}
                    for key, values in maps.items():
                        _, threshold = self.selection[key][held]["selected"]["mae"]
                        scores[key] = values[f"mae/{roi}"] - threshold
                    images = {v: self.canonical[roi, v] for v in (BSE, SE)}
                    rows.append(record(roi, held, held, members, images, self.costs(r),
                                       endpoints(scores), self.labels[roi]))
        return rows
