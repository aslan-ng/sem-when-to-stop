"""Separate native requests, executed tools, JSON choices and gate outcomes."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


def legacy(events: list, counts: Counter) -> None:
    """The first BSE acquisition is performed by the environment."""
    for index, event in enumerate(events):
        if "calls" in event:
            counts["model_requests"] += 1
            for call in event["calls"]:
                counts["requested." + call["function"]["name"]] += 1
        if "tool" in event:
            if index == 0 and event["tool"] == "acquire_view":
                counts["automatic_bse"] += 1
            elif event.get("fallback"):
                counts["fallback"] += 1
            else:
                counts["executed." + event["tool"]] += 1
        if "error" in event:
            counts["errors"] += 1


def audit(path: Path) -> dict:
    """Check each modern decision trace against its scored acquisition path."""
    summary = json.loads((path / "summary.json").read_text())
    logs = [
        json.loads(line) for line in (path / "traces.jsonl").read_text().splitlines()
    ]
    counts = defaultdict(Counter)
    if "events" in logs[0]:
        for log in logs:
            legacy(log["events"], counts["legacy"])
        return dict(counts)
    with (path / "roi_results.csv").open() as f:
        rows = {(r["roi"], r["policy"]): r for r in csv.DictReader(f)}
    seen = set()
    for fold in logs:
        for e in fold["episodes"]:
            policy = e["policy"]
            key = e["roi"], policy
            if key in seen:
                raise ValueError("Duplicate episode")
            seen.add(key)
            row = rows[key]
            steps = e["steps"]
            views = [step["report"]["view"] for step in steps]
            if views != row["requested"].split(";") or (
                steps[-1]["action"] == "accept"
            ) != (row["accepted"] == "True"):
                raise ValueError("Scoring path differs from recorded decisions")
            c = counts[policy]
            c["automatic_bse"] += 1
            c["measurements"] += len(views)
            c["se_purchases"] += len(views) - 1
            if policy.startswith("hybrid_"):
                executed = [
                    event["executed"]
                    for step in steps
                    for event in step["events"]
                    if event.get("executed")
                ]
                end = steps[-1]["actor"]
                if end == "fallback":
                    executed.append("fallback")
                if executed:
                    c["sequence." + ">".join(executed)] += 1
            for index, step in enumerate(steps):
                actor = step.get(
                    "actor", "model_json" if "inference_s" in step else "rule"
                )
                if step.get("invalid"):
                    actor = "fallback"
                c[actor + "." + step["action"]] += 1
                if (
                    step["action"] == "abstain"
                    and "accepting current fraction" in step["reason"].lower()
                ):
                    c["review.abstain_mentions_accepting_current"] += 1
                if step.get("mismatch"):
                    c["code_mismatch"] += 1
                for event in step.get(
                    "events", [step] if "inference_s" in step else []
                ):
                    c["model_requests"] += 1
                    c["inference_s"] += event["inference_s"]
                    if event["images"] != (
                        index + 1 if policy.endswith("vision") else 0
                    ):
                        raise ValueError("Unexpected image count")
                    calls = event.get("calls", [])
                    if isinstance(calls, list):
                        for call in calls:
                            fn = (
                                call.get("function") if isinstance(call, dict) else None
                            )
                            name = fn.get("name") if isinstance(fn, dict) else None
                            c["requested." + str(name or "unknown")] += 1
                    name = event.get("executed")
                    if name:
                        if (
                            name not in event["offered"]
                            or len(calls) != 1
                            or calls[0]["function"]["name"] != name
                        ):
                            raise ValueError("Unmatched execution")
                        if name == "acquire_se" and views != ["bse_low", "se_low"]:
                            raise ValueError("Unconfirmed purchase")
                        reason = calls[0]["function"]["arguments"]["reason"].lower()
                        if name == "acquire_se" and "stop imaging" in reason:
                            c["review.acquire_mentions_stop"] += 1
                        c["executed." + name] += 1
    for name, c in counts.items():
        if (
            c["automatic_bse"] != summary[name]["n_rois"]
            or c["se_purchases"] != summary[name]["upgrades"]
        ):
            raise ValueError("Incomplete trace")
        if name.startswith("hybrid_") and c["executed.acquire_se"] != c["se_purchases"]:
            raise ValueError("Acquisition without corresponding tool")
    return dict(counts)
