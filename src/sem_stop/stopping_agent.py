"""Structured local Qwen decisions with acquired evidence only."""

import base64
import json
from io import BytesIO
from time import perf_counter

from PIL import Image

from .prompts import STOP


def choose(
    report: dict, images: tuple, model: str, vision: bool, options: dict
) -> dict:
    from .models import ollama

    message = {"role": "user", "content": json.dumps(report)}
    if vision:
        message["images"] = []
        for image in images:
            buf = BytesIO()
            Image.fromarray(image).save(buf, format="PNG")
            message["images"].append(base64.b64encode(buf.getvalue()).decode())
    schema = {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": report["legal"]},
            "reason": {"type": "string"},
        },
        "required": ["action", "reason"],
    }
    start = perf_counter()
    response = ollama(
        {
            "model": model,
            "options": options,
            "think": False,
            "format": schema,
            "messages": [{"role": "system", "content": STOP}, message],
        }
    )
    raw = response["message"].get("content", "")
    log = {
        "inference_s": perf_counter() - start,
        "images": len(message.get("images", [])),
        "input_tokens": response.get("prompt_eval_count"),
    }
    try:
        reply = json.loads(raw)
        if (
            not isinstance(reply, dict)
            or reply.get("action") not in report["legal"]
            or not isinstance(reply.get("reason"), str)
            or not reply["reason"].strip()
        ):
            raise ValueError("Invalid response")
        return {**log, "action": reply["action"], "reason": reply["reason"]}
    except (ValueError, TypeError):
        return {
            **log,
            "action": "abstain",
            "reason": "Invalid model output",
            "invalid": True,
            "raw": raw,
        }
