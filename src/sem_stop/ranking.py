"""One-shot Ollama tool for ranking an anonymous batch of acquired low views."""

import base64
import json
from io import BytesIO
from time import perf_counter

import numpy as np
from PIL import Image

from .prompts import RANK

SCHEMA = {
    "type": "object",
    "properties": {
        "order": {
            "type": "array",
            "items": {"type": "integer", "enum": [0, 1, 2, 3]},
            "minItems": 4,
            "maxItems": 4,
            "uniqueItems": True,
        },
        "reason": {"type": "string"},
    },
    "required": ["order", "reason"],
}


def validate(order: list[int]) -> tuple[int, ...]:
    if (
        not isinstance(order, list)
        or any(type(i) is not int for i in order)
        or sorted(order) != list(range(4))
    ):
        raise ValueError("Expected a permutation of 0,1,2,3")
    return tuple(order)


def rank(
    reports: list[dict], images: list[np.ndarray], model: str, options: dict
) -> dict:
    """Fail closed on malformed responses. Never attribute a fallback to Qwen."""
    from .models import ollama

    user = {"role": "user", "content": json.dumps(reports)}
    if images:
        if len(images) != 4:
            raise ValueError("Expected four acquired images")
        user["images"] = []
        for image in images:
            buf = BytesIO()
            Image.fromarray(image).save(buf, format="PNG")
            user["images"].append(base64.b64encode(buf.getvalue()).decode())
    start = perf_counter()
    response = ollama(
        {
            "model": model,
            "think": False,
            "options": options,
            "format": SCHEMA,
            "messages": [{"role": "system", "content": RANK}, user],
        }
    )
    args = json.loads(response["message"].get("content", ""))
    if (
        not isinstance(args, dict)
        or not isinstance(args.get("reason"), str)
        or not args["reason"].strip()
    ):
        raise ValueError("Missing ranking reason")
    return {
        "order": validate(args.get("order", [])),
        "reason": args["reason"],
        "inference_s": perf_counter() - start,
        "images": len(images),
        "input_tokens": response.get("prompt_eval_count"),
    }
