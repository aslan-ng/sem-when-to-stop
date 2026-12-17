"""Track A, experiment 4: fixed ensembles of the two MicroNet networks and the classical models.

Every method, readout and rule was fixed before any network was scored. All predictions are
finished before a held-out label is opened. Trains no network: the score maps come from
`micronet.py` and `micronet_frozen.py`, and the classical models are rebuilt once and kept.
"""

from __future__ import annotations

import argparse
import json
import platform
import tempfile
from collections import Counter
from pathlib import Path

import micronet as c  # first: it sets the threads
import micronet_frozen as frozen
import numpy as np
import torch
import torchvision
from detector_models import E_S, F_S
from micronet import BSE, E_B, F_B, SE, TRACK, Dataset, Replay, base, dm

CLASSICAL_MAPS = c.MICRONET / "classical-maps"
RESULTS = TRACK / "results"
COMPONENTS = (E_B, F_B, E_S, F_S)
NETWORKS = ("micronet", "resnet18")  # the locked primary network, and the frozen one

N = "network"  # stands for the map of either network
PIXEL = {  # ensemble -> weight of each score map. Weights sum to 1.
    "mixed_se": {E_S: 0.25, F_S: 0.25, N: 0.5},
    "mixed_fusion": {E_B: 0.125, F_B: 0.125, E_S: 0.1875, F_S: 0.1875, N: 0.375},
    "forest_half": {F_S: 0.5, N: 0.5},
}
AREA = {  # ensemble -> classical arm whose soft area is averaged with the network's
    "area_extratrees": "se_extratrees",
    "area_se_ensemble": "se_ensemble",
    "area_late_fusion": "late_fusion",
}
CLASSICAL_ARMS = (
    "se_extratrees", "se_forest", "se_ensemble", "equal_detectors", "bse_ensemble", "late_fusion",
)  # fmt: skip
CLASSICAL_ROWS = ("early_fusion", *CLASSICAL_ARMS, "training_mean", "bse_low")
FUSION_HARD, FUSION_SOFT = "late_fusion/hard", "late_fusion/soft"
ONE_PIXEL = 1 / 2**20  # of a region. Maps are kept in 32 bits, which may flip a pixel at 0.5


def component_name(component: tuple) -> str:
    return f"{component[0]} {'+'.join(component[1])}"


# ---------------------------------------------------------------------------
# Score maps
# ---------------------------------------------------------------------------
def rebuild_classical(dataset: Dataset, saved: dict, store: Path) -> dict[str, dict]:
    """Four classical score maps of every region while its specimen was held out, fitted once.

    Stops unless every forest and every component area equals the value
    that `detector_models.py` saved.
    """
    store.mkdir(parents=True, exist_ok=True)
    code = base.sha256(TRACK / "detector_models.py", TRACK / "run.py")
    paths = {r["roi"]: store / f"{r['roi']}.npz" for r in dataset.regions}
    if not all(p.is_file() for p in paths.values()):
        areas, pixels = {a["roi"]: a for a in saved["component_areas"]}, dm.Pixels(dataset)
        for _, train, test in dataset.folds():
            models = {k: pixels.fit(k, train) for k in COMPONENTS}
            for region in test:
                replay = Replay(region, dataset.image)
                images = {v: replay.request(v).image for v in (BSE, SE)}  # pay first
                maps = {k: pixels.score_map(models[k], k, images) for k in COMPONENTS}
                for k, p in maps.items():
                    own = {"soft": float(p.mean()), "hard": float((p >= 0.5).mean())}
                    same = own == areas[region["roi"]][component_name(k)]
                    base.check(same, f"{component_name(k)} differs in {region['roi']}")
                entry = {
                    "code_sha256": code,
                    "requested": ";".join(replay.requested),
                    "cost_proxy": float(replay.cost),
                    "cost_us_per_px": float(replay.cost / images[SE].size),
                }
                small = {component_name(k): p.astype(np.float32) for k, p in maps.items()}
                part = paths[region["roi"]].with_suffix(".part.npz")
                np.savez_compressed(part, entry=np.array(json.dumps(entry)), **small)
                part.replace(paths[region["roi"]])
            pixels.retire(test)
        same = all(saved["model_fingerprints"][k] == v for k, v in pixels.models.items())
        same = same and len(pixels.models) == 12
        base.check(same, "a rebuilt model differs from detector_models.py")
    result = {}
    for roi, path in paths.items():
        with np.load(path) as kept:
            entry = json.loads(str(kept["entry"]))
            base.check(entry.pop("code_sha256") == code, f"{path.name} is outdated")
            result[roi] = {k: kept[component_name(k)].astype(float) for k in COMPONENTS}
            result[roi]["paid"] = entry
    return result


def network_maps(dataset: Dataset, main: Path, added: Path) -> tuple[dict, dict]:
    """Kept maps of both networks by region, and their training logs. Never trains."""
    maps, logs = {name: {} for name in NETWORKS}, {name: [] for name in NETWORKS}
    for fold, (held_out, train, test) in enumerate(dataset.folds()):
        others, rois = "+".join(sorted({r["specimen"] for r in train})), [r["roi"] for r in test]
        files = [main / f"micronet__{others}__seed{seed}.npz" for seed in c.SEEDS]
        files.append(added / f"resnet18__held_out_{held_out}.npz")
        missing = [p.name for p in files if not p.is_file()]
        base.check(not missing, f"run micronet.py and micronet_frozen.py first: {missing}")
        wanted = dict.fromkeys(rois)
        singles = [
            c.network_maps(dataset, train, wanted, "micronet", None, seed, main) for seed in c.SEEDS
        ]
        for roi in rois:  # the same sum as in the main run
            maps["micronet"][roi] = sum(m[roi] for _, m in singles) / len(singles)
        logs["micronet"] += [entry for entry, _ in singles]
        entry, part = frozen.measure_fold(dataset, fold, held_out, train, test, None, added)
        maps["resnet18"] |= {roi: part[roi].astype(float) for roi in rois}
        logs["resnet18"].append(entry)
    return maps, logs


# ---------------------------------------------------------------------------
# Predictions, finished before any held-out label is opened
# ---------------------------------------------------------------------------
def predict(
    dataset: Dataset, classical: dict, networks: dict, saved_classical: list[dict]
) -> list[dict]:
    classical_soft = {(r["policy"], r["roi"]): r["prediction"] for r in saved_classical}
    records = []
    for region in dataset.regions:
        roi = region["roi"]
        known = {"specimen": region["specimen"], "roi": roi}
        paid = classical[roi]["paid"]

        def add(policy: str, area: float, mask: np.ndarray | None = None) -> None:
            records.append({**known, "policy": policy, **paid, "prediction": area, "mask": mask})

        def add_map(name: str, maps: dict, weights: dict) -> None:
            score, mask = dm.fuse(maps, weights)
            hard, soft = float(mask.mean()), float(np.clip(score.mean(), 0, 1))
            add(f"{name}/hard", hard, mask)
            add(f"{name}/soft", soft)
            add(f"{name}/half", 0.5 * hard + 0.5 * soft)

        for arm in CLASSICAL_ARMS:
            add_map(f"rebuilt {arm}", classical[roi], dm.ARMS[arm])
        for name in NETWORKS:
            maps = {**classical[roi], N: networks[name][roi]}
            add_map(name, maps, {N: 1.0})
            for ensemble, weights in PIXEL.items():
                add_map(f"{ensemble}.{name}", maps, weights)
            for ensemble, arm in AREA.items():
                own = float(networks[name][roi].mean())
                add(f"{ensemble}.{name}/soft", 0.5 * own + 0.5 * classical_soft[f"{arm}/soft", roi])
        maps = {**classical[roi], c.NET: networks["micronet"][roi]}
        add_map("rebuilt micronet_fused", maps, c.ARMS["micronet_fused"])  # as in micronet.py
    return records


def score(dataset: Dataset, records: list[dict]) -> tuple[list[dict], dict]:
    """Open the held-out labels. Adds the two wrong areas of every mask, and who shares them."""
    rows = base.score(dataset, records)
    labels = {r["roi"]: dataset.label(r["roi"]) for r in dataset.regions}
    wrong = {}
    for row, record in zip(rows, records, strict=True):
        mask, label = record["mask"], labels[row["roi"]]
        row["false_positive_pp"] = row["false_negative_pp"] = None
        if mask is not None:
            row["false_positive_pp"] = 100 * float((mask & ~label).mean())
            row["false_negative_pp"] = 100 * float((~mask & label).mean())
            gap = row["false_positive_pp"] - row["false_negative_pp"] - row["signed_error_pp"]
            base.check(abs(gap) < 1e-9, "signed error is not false positives - false negatives")
            wrong[row["policy"], row["roi"]] = mask != label

    def shares(name: str, region: dict) -> dict:
        """Wrong pixels of both classical SE models and of one network, in % of the region."""
        a, b = (wrong[p, region["roi"]] for p in ("rebuilt se_ensemble/hard", f"{name}/hard"))
        parts = {"both": a & b, "only_classical": a & ~b, "only_network": ~a & b}
        part = {k: 100 * float(v.mean()) for k, v in parts.items()}
        return {"specimen": region["specimen"], **part}

    shared = {}
    for name in NETWORKS:
        parts = [shares(name, r) for r in dataset.regions]
        keys = ("both", "only_classical", "only_network")
        shared[name] = {k: base.macro_mean(parts, k) for k in keys}
    return rows, shared


def join_saved(
    rows: list[dict], saved_classical: list[dict], saved_main: list[dict]
) -> tuple[list[dict], dict]:
    """Put the saved rows in front, after checking the rebuilt ones against them."""
    ours = {(r["policy"], r["roi"]): r for r in rows}
    result, gaps = [], {"classical": 0.0, "micronet": 0.0, "micronet_fused": 0.0}
    for row in [*saved_classical, *saved_main]:
        name = row["policy"]
        twin = ours.get((name, row["roi"])) or ours.get((f"rebuilt {name}", row["roi"]))
        wrong_areas = dict.fromkeys(("false_positive_pp", "false_negative_pp"))
        if twin:
            kind = "classical" if name.split("/")[0] in CLASSICAL_ROWS else "micronet"
            kind += "_fused" if name.startswith("micronet_fused") else ""
            gaps[kind] = max(gaps[kind], abs(twin["prediction"] - row["prediction"]))
            base.check(twin["reference"] == row["reference"], f"references differ in {row['roi']}")
            base.check(twin["requested"] == row["requested"] or name.startswith("bse_"), "requests")
            wrong_areas = {k: twin[k] for k in wrong_areas}
        result.append({**row, **wrong_areas})
    base.check(gaps["micronet"] == 0, "the kept maps do not give the saved micronet.py results")
    base.check(max(gaps.values()) <= ONE_PIXEL, f"rebuilt and saved methods differ: {gaps}")
    known = {r["policy"] for r in result}
    new = [r for r in rows if not r["policy"].startswith("rebuilt") and r["policy"] not in known]
    return result + [{**r, "source": "ensembles.py"} for r in new], gaps


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
def describe(rows: list[dict]) -> dict:
    """The usual metrics, plus wrong and cancelled area: MAE = wrong area - cancelled area."""
    entry = dm.describe_policy(rows)
    if all(r["false_positive_pp"] is not None for r in rows):
        pairs = [(r, r["false_positive_pp"], r["false_negative_pp"]) for r in rows]
        split = [
            {"specimen": r["specimen"], "fp": a, "fn": b, "wrong": a + b, "cancelled": 2 * min(a, b)}
            for r, a, b in pairs
        ]
        entry |= {
            "false_positive_pp": base.macro_mean(split, "fp"),
            "false_negative_pp": base.macro_mean(split, "fn"),
            "wrong_area_pp": base.macro_mean(split, "wrong"),
            "cancelled_pp": base.macro_mean(split, "cancelled"),
        }
        gap = entry["wrong_area_pp"] - entry["cancelled_pp"] - entry["mae_pp"]
        base.check(abs(gap) < 100 * ONE_PIXEL, "wrong - cancelled area is not the area error")
    return entry


def questions() -> dict[str, tuple[str, str, tuple[str, ...]]]:
    """question -> (new method, old method, readouts)."""
    result, masks, all_three = {}, ("hard", "soft"), ("hard", "soft", "half")
    for n in NETWORKS:
        result |= {
            f"{n} instead of both classical SE models": (n, "se_ensemble", masks),
            f"{n} instead of SE ExtraTrees": (n, "se_extratrees", masks),
            f"{n} instead of the classical fusion": (n, "late_fusion", all_three),
            f"mixed_se.{n} instead of both classical SE models": (f"mixed_se.{n}", "se_ensemble", masks),
            f"mixed_se.{n} instead of {n} alone": (f"mixed_se.{n}", n, masks),
            f"mixed_fusion.{n} instead of the classical fusion": (f"mixed_fusion.{n}", "late_fusion", all_three),
            f"forest_half.{n} instead of the SE forest": (f"forest_half.{n}", "se_forest", masks),
            **{
                f"{e}.{n} instead of {arm}": (f"{e}.{n}", arm, ("soft",)) for e, arm in AREA.items()
            },
        }
    result["micronet instead of resnet18"] = (*NETWORKS, masks)
    return result


def by_region(rows: list[dict], policy: str) -> dict[str, dict]:
    return {r["roi"]: r for r in rows if r["policy"] == policy}


def complementarity(rows: list[dict], name: str, metrics: dict) -> dict:
    """Do the errors of both classical SE models and of one network make up for each other?"""
    result = {}
    for readout, ensemble in (("soft", f"area_se_ensemble.{name}"), ("hard", f"mixed_se.{name}")):
        a, b, both = (
            by_region(rows, f"{p}/{readout}") for p in ("se_ensemble", name, ensemble)
        )
        signs = [(a[roi]["signed_error_pp"], b[roi]["signed_error_pp"]) for roi in a]
        errors = [(a[roi]["error_pp"], b[roi]["error_pp"], both[roi]["error_pp"]) for roi in a]
        better = min(("se_ensemble", name), key=lambda p: metrics[f"{p}/{readout}"]["mae_pp"])
        change = dm.compare(rows, f"{ensemble}/{readout}", f"{better}/{readout}")
        lowest = change["mae_change_pp"] < 0
        result[readout] = {
            "ensemble": f"{ensemble}/{readout}",
            "opposite_directions": sum(x * y < 0 for x, y in signs),
            "correlation_of_signed_errors": float(np.corrcoef(np.array(signs).T)[0, 1]),
            "network_better": sum(y < x for x, y, _ in errors),
            "network_worse": sum(y > x for x, y, _ in errors),
            "ensemble_beats_both": sum(z < min(x, y) for x, y, z in errors),
            "ensemble_worse_than_both": sum(z > max(x, y) for x, y, z in errors),
            "better_part": better,
            "ensemble_against_better_part": change,
            "verdict": "useful" if change["verdict"] == "helped" else "weak" if lowest else "none",
        }
    return result


def area_and_overlap(rows: list[dict], new: str, old: str) -> dict[str, int]:
    """In how many regions did area error and mask overlap move together?"""
    a, b, counts = by_region(rows, new), by_region(rows, old), Counter()
    for roi in a:
        area = "better" if a[roi]["error_pp"] < b[roi]["error_pp"] else "not better"
        overlap = "better" if a[roi]["iou"] > b[roi]["iou"] else "not better"
        counts[f"area {area}, overlap {overlap}"] += 1
    return dict(sorted(counts.items()))


def against_fusion(m: dict, hard: dict, soft: dict) -> dict:
    """Does a method improve on both readouts of the classical fusion?"""
    lower = {"hard": m["mae_pp"] < hard["mae_pp"], "soft": m["mae_pp"] < soft["mae_pp"]}
    return {
        "lower_mae_than_hard_without_more_wrong_stops": lower["hard"]
        and m["wrong_stops"] <= hard["wrong_stops"],
        "lower_mae_than_soft": lower["soft"],
        "more_within_5pp_than_soft": m["within_tolerance"] > soft["within_tolerance"],
        "improves_both_over_hard": lower["hard"] and m["within_tolerance"] > hard["within_tolerance"],
        "improves_both_over_soft": lower["soft"] and m["within_tolerance"] > soft["within_tolerance"],
    }


def best(metrics: dict, policies: list[str]) -> dict:
    """The luckiest entries of a list of readouts. Not a result."""
    mae = min(policies, key=lambda p: metrics[p]["mae_pp"])
    most = max(metrics[p]["within_tolerance"] for p in policies)
    return {
        "readouts": len(policies),
        "lowest_mae": {"method": mae, "mae_pp": metrics[mae]["mae_pp"],
                       "within_tolerance": metrics[mae]["within_tolerance"]},
        "most_within_tolerance": {
            "within_tolerance": most,
            "methods": {p: metrics[p]["mae_pp"] for p in policies
                        if metrics[p]["within_tolerance"] == most},
        },
    }  # fmt: skip


def build_summary(rows: list[dict]) -> dict:
    """Everything that follows from the joined region rows alone."""
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    metrics = {p: describe([r for r in rows if r["policy"] == p]) for p in policies}
    # Single networks and a random-weight control are members or controls, not methods.
    left_out = (*CLASSICAL_ROWS, "random_start")
    new = [p for p in policies if p.split("/")[0] not in left_out and "_seed" not in p]
    pairs = [(f"{a}/hard", f"{b}/hard") for a, b, readouts in questions().values()
             if "hard" in readouts]  # fmt: skip
    masks = [p for p in policies if "wrong_area_pp" in metrics[p]]
    return {
        "metrics": metrics,
        "comparisons": {
            question: {r: dm.compare(rows, f"{a}/{r}", f"{b}/{r}") for r in readouts}
            for question, (a, b, readouts) in questions().items()
        },
        "against_fusion": {
            p: against_fusion(metrics[p], metrics[FUSION_HARD], metrics[FUSION_SOFT]) for p in new
        },
        "best_observed": best(metrics, new),
        "complementarity": {name: complementarity(rows, name, metrics) for name in NETWORKS},
        "area_and_overlap": {f"{a} against {b}": area_and_overlap(rows, a, b) for a, b in pairs},
        "by_etchant": {p: c.by_etchant(rows, p) for p in masks},
    }


def seconds(saved: dict, logs: dict) -> dict[str, float]:
    """Wall-clock training and prediction time of all three folds, by method."""
    own = {
        "micronet": sum(e["seconds"] for e in logs["micronet"]),
        "resnet18": sum(e["training_s"] + e["inference_s"] for e in logs["resnet18"]),
    }
    classical_time, result = saved["compute_s"], {**saved["compute_s"], **own}
    parts = {"mixed_se": "se_ensemble", "mixed_fusion": "late_fusion", "forest_half": "se_forest"}
    for name in NETWORKS:
        for ensemble, arm in {**AREA, **parts}.items():
            result[f"{ensemble}.{name}"] = own[name] + classical_time[arm]
    result["micronet_fused"] = own["micronet"] + classical_time["bse_ensemble"]
    return {k: round(v, 1) for k, v in result.items()}


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------
def keep_predictions(folder: Path, dataset: Dataset, networks: dict, logs: dict, rows) -> None:
    """One small file per region: both maps rounded to 16 bits, exact masks, areas, origin."""
    folder.mkdir(parents=True, exist_ok=True)
    areas = {(r["policy"], r["roi"]): r["prediction"] for r in rows}
    for region in dataset.regions:
        roi, about, arrays = region["roi"], {}, {}
        for name in NETWORKS:
            score = networks[name][roi]
            fits = [e for e in logs[name] if region["specimen"] not in str(e["trained_on"])]
            about[name] = {
                "hard": areas[f"{name}/hard", roi],
                "soft": areas[f"{name}/soft", roi],
                "settings": "micronet.py" if name == "micronet" else "micronet_frozen.py",
                "fits": [
                    {k: e[k] for k in ("seed", "trained_on", "steps", "fingerprint")} for e in fits
                ],
                "seconds": sum(e.get("seconds", e.get("training_s", 0)) for e in fits),
            }
            arrays[name] = score.astype(np.float16)
            arrays[f"{name}_mask"] = np.packbits(score >= 0.5)
        np.savez_compressed(folder / f"{roi}.npz", about=np.array(json.dumps(about)), **arrays)


def write(rows: list[dict], extra: dict, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    path = out / "roi_results.csv"
    dm.write_rows(rows, path)
    base.check(dm.read_rows(path) == rows, "the CSV lost information")
    summary = {
        "track": "sem_cv",
        "experiment": "ensembles of networks and classical models, secondary analyses",
        "status": "EXPERIMENTAL",
        "data": rows[0]["data"],
        **build_summary(dm.read_rows(path)),
        **extra,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "scipy": dm.scipy.__version__,
            "scikit-learn": dm.sklearn.__version__,
        },
    }
    text = json.dumps(summary, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    return summary


def settings() -> dict:
    def named(weights: dict) -> dict:
        return {k if k == N else component_name(k): w for k, w in weights.items()}

    return {
        "readouts": {"hard": "mean(P >= 0.5)", "soft": "mean(P)", "half": "mean of both"},
        "pixel_ensembles": {name: named(weights) for name, weights in PIXEL.items()},
        "area_ensembles": {name: f"0.5 network soft + 0.5 {arm} soft" for name, arm in AREA.items()},
        "resnet18": {
            "encoder": "ResNet-18, ImageNet then MicroNet, frozen with its BatchNorm statistics",
            "decoder_channels": [128, 64, 32, 16, 16],
            "steps": frozen.STEPS,
            "batch": "one crop from each of the 8 training regions",
            "crop_px": frozen.CROP,
            "optimizer": "AdamW",
            "learning_rate": frozen.LEARNING_RATE,
            "weight_decay": frozen.WEIGHT_DECAY,
            "loss": "binary cross-entropy + Dice",
            "seed": frozen.SEED,
            "tile_px": frozen.TILE,
            "context_px": frozen.CONTEXT,
            "weights_url": frozen.WEIGHTS_URL,
            "weights_sha256": frozen.WEIGHTS_SHA256,
        },
    }


def run(
    dataset: Dataset, saved: dict, saved_classical: list, saved_main: list, stores: dict,
    out: Path, origin: dict,
) -> dict:  # fmt: skip
    classical = rebuild_classical(dataset, saved, stores["classical"])
    networks, logs = network_maps(dataset, stores["main"], stores["added"])
    for entry in logs["resnet18"]:
        for roi, r in entry["regions"].items():
            same = all(r[k] == classical[roi]["paid"][k] for k in ("requested", "cost_us_per_px"))
            base.check(same, "both ledgers must charge the same")
    records = predict(dataset, classical, networks, saved_classical)
    rows, shared = score(dataset, records)  # opens held-out labels, predictions are frozen
    rows, gaps = join_saved(rows, saved_classical, saved_main)
    keep_predictions(stores["predictions"], dataset, networks, logs, rows)
    extra = {
        "wrong_pixels_shared_pp": shared,
        "settings": settings(),
        "networks": logs,
        "compute_s": seconds(saved, logs),
        "checks": {"largest_area_gap_to_saved": gaps, "classical_models_equal": 12},
        "provenance": origin,
    }
    return write(rows, extra, out)


def provenance(data: Path, saved: Path) -> dict:
    origin = c.provenance(data, saved)
    code = (TRACK / n for n in ("ensembles.py", "micronet_frozen.py"))
    rows = base.sha256(RESULTS / "micronet" / "roi_results.csv")
    return {**origin, "ensembles_code_sha256": base.sha256(*code), "micronet_rows_sha256": rows}


# ---------------------------------------------------------------------------
# Self-test on synthetic images
# ---------------------------------------------------------------------------
def self_test() -> None:
    check, rng = base.check, np.random.default_rng(0)
    check(all(sum(w.values()) == 1 for w in PIXEL.values()), "weights must sum to 1")
    maps = {k: rng.random((64, 64)) for k in (*COMPONENTS, N)}
    s, b = (maps[E_S] + maps[F_S]) / 2, (maps[E_B] + maps[F_B]) / 2
    mixed_se = 0.5 * s + 0.5 * maps[N]
    direct = {"mixed_se": mixed_se, "mixed_fusion": 0.25 * b + 0.75 * mixed_se,
              "forest_half": 0.5 * maps[F_S] + 0.5 * maps[N]}  # fmt: skip
    for name, expected in direct.items():
        p, mask = dm.fuse(maps, PIXEL[name])
        check(np.allclose(p, expected, rtol=0, atol=1e-12), f"wrong map: {name}")
        check((mask == (expected >= 0.5))[np.abs(expected - 0.5) > 1e-12].all(), f"mask: {name}")
    print("ok  ensemble maps and masks against the formulas of the plan")

    etchants = ("_Nital", "_Vilella")

    class Named(base.Synthetic):  # region names end with an etchant, as in the real data
        def __init__(self, **options):
            super().__init__(**options)
            new = {r["roi"]: r["roi"] + etchants[int(r["roi"][-1]) % 2] for r in self.regions}
            self.images = {(new[roi], view): a for (roi, view), a in self.images.items()}
            self.labels = {new[roi]: a for roi, a in self.labels.items()}
            self.regions = [{**r, "roi": new[r["roi"]]} for r in self.regions]

    classical_rows, areas, pixels = dm.run(Named())
    saved = {"component_areas": areas, "model_fingerprints": pixels.models,
             "compute_s": dict.fromkeys(dm.ARMS, 1.0)}  # fmt: skip
    blank = {"policy": "training_mean", "iou": None}
    source = {"source": "detector_models.py, saved"}
    saved_classical = [
        {**r, **source} for r in classical_rows if r["policy"].split("/")[0] in CLASSICAL_ROWS
    ]
    saved_classical += [{**r, **blank} for r in saved_classical if r["policy"] == "late_fusion/soft"]
    with tempfile.TemporaryDirectory() as folder:
        stores = {k: Path(folder) / k for k in ("main", "added", "classical", "predictions")}
        stores["main"].mkdir()
        quick = {"steps": 2, "crop": 64}
        main_rows, _, _ = c.run(Named(), "micronet", c.load_weights(), stores["main"], **quick)
        main_rows = [{**r, "source": "micronet.py"} for r in main_rows]
        frozen.run(Named(), frozen.load_weights(), stores["added"], **quick)
        summary = run(Named(), saved, saved_classical, main_rows, stores, Path(folder) / "out", {})
        data = Named()
        classical = rebuild_classical(data, saved, stores["classical"])
        networks, _ = network_maps(data, stores["main"], stores["added"])
        predict(data, classical, networks, saved_classical)
        check(not data.reads, "kept maps and predictions must not read an image or a label")
        rows = dm.read_rows(Path(folder) / "out" / "roi_results.csv")
        roi = data.regions[0]["roi"]
        with np.load(stores["predictions"] / f"{roi}.npz") as kept:
            mask = np.unpackbits(kept["micronet_mask"]).astype(bool).reshape(96, 96)
    value = {(r["policy"], r["roi"]): r for r in rows}
    check(mask.mean() == value["micronet/hard", roi]["prediction"], "kept mask differs")
    for name in NETWORKS:
        own = value[f"{name}/soft", roi]["prediction"]
        for ensemble, arm in AREA.items():
            mean = (own + value[f"{arm}/soft", roi]["prediction"]) / 2
            row = value[f"{ensemble}.{name}/soft", roi]
            check(np.isclose(row["prediction"], mean, rtol=0, atol=1e-12), "wrong equal mean")
            check(row["iou"] is None and row["false_positive_pp"] is None, "no mask, no overlap")
        hard, soft = (value[f"mixed_fusion.{name}/{k}", roi]["prediction"] for k in ("hard", "soft"))
        half = value[f"mixed_fusion.{name}/half", roi]["prediction"]
        check(np.isclose(half, (hard + soft) / 2, rtol=0, atol=1e-12), "wrong hybrid")
    counts = Counter(r["policy"] for r in rows)
    check(set(counts.values()) == {12}, "every method needs all twelve regions")
    expected = 2 * (3 + 3 * len(PIXEL) + len(AREA)) + 2  # with micronet_fused
    check(summary["best_observed"]["readouts"] == expected, "unexpected number of readouts")
    new = [r for r in rows if r["source"] != source["source"]]
    check(all(r["requested"] == f"{BSE};{SE}" for r in new), "both views must be paid for")
    print("ok  full path: labels opened last, saved rows reproduced, equal regions and references")
    print("SELF-TEST PASSED (synthetic images; says nothing about real accuracy)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=c.TRACK / ".cache" / "processed")
    saved = RESULTS / "detector_models"
    parser.add_argument("--saved", type=Path, default=saved, help="classical results")
    parser.add_argument("--out", type=Path, default=RESULTS / "ensembles")
    parser.add_argument("--rebuild-only", action="store_true", help="only keep the classical maps")
    parser.add_argument("--self-test", action="store_true", help="synthetic check only")
    args = parser.parse_args()
    if args.self_test:
        return self_test()
    dataset = Dataset(args.data)
    base.require_standard_input(dataset)
    base.check(not dataset.synthetic, "the real run needs the real HCCI subset")
    saved = json.loads((args.saved / "summary.json").read_text(encoding="utf-8"))
    if args.rebuild_only:
        rebuild_classical(dataset, saved, CLASSICAL_MAPS)
        return print("All 12 models and 48 component areas equal the saved ones. Maps are kept.")
    saved_classical = [
        {**r, "source": "detector_models.py, saved"}
        for r in dm.read_rows(args.saved / "roi_results.csv")
        if r["policy"].split("/")[0] in CLASSICAL_ROWS
    ]
    main_rows = dm.read_rows(RESULTS / "micronet" / "roi_results.csv")
    main_rows = [r for r in main_rows if r["source"] == "micronet.py"]
    stores = {"main": c.STORE, "added": frozen.STORE, "classical": CLASSICAL_MAPS,
              "predictions": c.MICRONET / "predictions"}  # fmt: skip
    origin = provenance(args.data, args.saved)
    summary = run(dataset, saved, saved_classical, main_rows, stores, args.out, origin)
    for policy, m in summary["metrics"].items():
        overlap = "" if m["iou"] is None else f"  IoU {m['iou']:.2f}"
        print(f"{policy:<32}{m['mae_pp']:6.2f} pp  {m['within_tolerance']:2d}/12{overlap}")


if __name__ == "__main__":
    main()
