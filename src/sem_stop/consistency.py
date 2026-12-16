"""Explicit acquisition tools and independent acceptance for the v0.7 study."""

import base64
import json
from functools import partial
from io import BytesIO
from time import perf_counter

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from reliable_sem.core import normalize

from .prompts import PLANNER, REVISED
from .stopping import SE

CODES = {"supported": "accept", "improve": "acquire", "uncertain": "abstain"}
TOOLS = {
    "inspect_bse": "Read contrast and fine residual noise of the current BSE without extra dwell.",
    "acquire_se": "Spend the indicated extra cost on low-dwell SE and end imaging.",
    "stop_imaging": "End imaging now and submit the BSE estimate to the Python gate.",
}


def inspect_bse(image: np.ndarray) -> dict:
    """Only the already acquired crop is available."""
    x = normalize(image)
    return {
        "contrast": float(x.std()),
        "noise": float((x - gaussian_filter(x, 1)).std()),
    }


def tool(name: str) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": TOOLS[name],
            "parameters": {
                "type": "object",
                "properties": {"reason": {"type": "string"}},
                "required": ["reason"],
                "additionalProperties": False,
            },
        },
    }


def request(
    report: dict, images: tuple, config: dict, vision: bool, available: list | None
) -> tuple[dict, dict]:
    from .models import ollama

    user = {"role": "user", "content": json.dumps(report)}
    if vision:
        user["images"] = []
        for image in images:
            buf = BytesIO()
            Image.fromarray(image).save(buf, format="PNG")
            user["images"].append(base64.b64encode(buf.getvalue()).decode())
    payload = {
        "model": config["model"],
        "options": config["options"],
        "think": False,
        "messages": [
            {"role": "system", "content": PLANNER if available else REVISED},
            user,
        ],
    }
    if available:
        payload["tools"] = [tool(n) for n in available]
    else:
        payload["format"] = {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": report["legal"]},
                "reason_code": {"type": "string", "enum": list(CODES)},
                "reason": {"type": "string"},
            },
            "required": ["action", "reason_code", "reason"],
        }
    start = perf_counter()
    response = ollama(payload)
    log = {
        "inference_s": perf_counter() - start,
        "images": len(user.get("images", [])),
        "input_tokens": response.get("prompt_eval_count"),
        "offered": available or [],
    }
    return response["message"], log


def invalid(events: list, problem: str) -> dict:
    return {
        "action": "abstain",
        "actor": "fallback",
        "invalid": True,
        "reason": problem,
        "events": events,
    }


def revised(report: dict, images: tuple, config: dict, vision: bool) -> dict:
    msg, log = request(report, images, config, vision, None)
    raw = msg.get("content", "")
    log["raw"] = raw
    try:
        reply = json.loads(raw)
        if (
            not isinstance(reply, dict)
            or reply.get("action") not in report["legal"]
            or reply.get("reason_code") not in CODES
            or not isinstance(reply.get("reason"), str)
            or not reply["reason"].strip()
        ):
            raise ValueError
    except (TypeError, ValueError):
        return invalid([log], "Invalid structured decision")
    code = reply["reason_code"]
    return {
        "action": reply["action"],
        "actor": "model_json",
        "reason": reply["reason"],
        "reason_code": code,
        "mismatch": CODES[code] != reply["action"],
        "events": [log],
    }


def gate(report: dict, config: dict, events: list) -> dict:
    accepted = report["hits"] >= config["min_hits"]
    return {
        "action": "accept" if accepted else "abstain",
        "actor": "python_gate",
        "reason": f"{report['hits']} hits, minimum {config['min_hits']}",
        "events": events,
    }


def hybrid(report: dict, images: tuple, config: dict, vision: bool) -> dict:
    """An acquisition request is executed by episode through Replay after validation."""
    if report["view"] == SE or "acquire" not in report["legal"]:
        return gate(report, config, [])
    evidence = {k: v for k, v in report.items() if k != "legal"}
    available = list(TOOLS)
    events = []
    for _ in range(2):
        msg, event = request(evidence, images, config, vision, available.copy())
        calls = msg.get("tool_calls") or []
        event.update(calls=calls, executed=None)
        events.append(event)
        if (
            not isinstance(calls, list)
            or len(calls) != 1
            or not isinstance(calls[0], dict)
        ):
            event["raw"] = msg.get("content", "")
            return invalid(events, "Expected exactly one acquisition tool call")
        fn = calls[0].get("function")
        if not isinstance(fn, dict) or fn.get("name") not in available:
            return invalid(events, "Tool unavailable")
        name = fn["name"]
        args = fn.get("arguments")
        if (
            not isinstance(args, dict)
            or set(args) != {"reason"}
            or not isinstance(args["reason"], str)
            or not args["reason"].strip()
        ):
            return invalid(events, "Invalid tool arguments")
        event["executed"] = name
        if name == "inspect_bse":
            event["result"] = inspect_bse(images[0])
            evidence["inspect_bse"] = event["result"]
            available.remove(name)
        elif name == "acquire_se":
            return {
                "action": "acquire",
                "actor": "model_tool",
                "reason": args["reason"],
                "events": events,
            }
        else:
            return gate(report, config, events)
    raise RuntimeError("Unterminated planner")


def policies(config: dict) -> dict:
    return {
        f"{fn.__name__}_{mode}": partial(fn, config=config, vision=mode == "vision")
        for fn in (revised, hybrid)
        for mode in ("numeric", "vision")
    }
