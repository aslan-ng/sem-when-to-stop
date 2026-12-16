"""Local Ollama transport for smolagents with explicit image handling."""

import base64
import json
from io import BytesIO
from time import perf_counter
from urllib.request import Request, urlopen

from PIL import Image
from smolagents import Model, Tool
from smolagents.models import (
    ChatMessage,
    ChatMessageToolCall,
    ChatMessageToolCallFunction,
    MessageRole,
    get_clean_message_list,
    get_tool_json_schema,
    tool_role_conversions,
)

from .environment import Episode
from .tools import METHODS


def _compact(data: dict) -> dict:
    """Round model-visible values only. Preserve full precision for scoring."""
    return {
        k: _compact(v)
        if isinstance(v, dict)
        else round(v, 5)
        if isinstance(v, float)
        else v
        for k, v in data.items()
    }


def ollama(payload: dict) -> dict:
    """Send one non-streaming request to the local daemon."""
    request = Request(
        "http://127.0.0.1:11434/api/chat",
        data=json.dumps({"stream": False, **payload}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=180) as response:
        return json.load(response)


class OllamaModel(Model):
    """Bind a fresh model adapter to one episode, never to the dataset."""

    def __init__(
        self, name: str, episode: Episode, vision: bool, options: dict
    ) -> None:
        super().__init__(model_id=name)
        self.episode = episode
        self.vision = vision
        self.options = options
        self.seconds = 0.0

    def generate(
        self, messages: list[ChatMessage], tools_to_call_from: list[Tool], **kwargs
    ) -> ChatMessage:
        # Supply a fresh snapshot so older measurements never show stale
        # agreement statistics and Qwen cannot imitate serialized tool logs.
        history = get_clean_message_list(
            messages[:2],
            role_conversions=tool_role_conversions,
            flatten_messages_as_text=True,
        )
        reports = _compact(self.episode.snapshot())
        history[-1]["content"] += "\nCurrent evidence " + json.dumps(reports)
        if "error" in self.episode.trace[-1]:
            history[-1]["content"] += (
                "\nPrevious action failed. Choose a legal tool and arguments."
            )
        views = []
        if self.vision:
            images = []
            for view, obs in self.episode.observed.items():
                buffer = BytesIO()
                Image.fromarray(obs.image).save(buffer, format="PNG")
                images.append(base64.b64encode(buffer.getvalue()).decode())
                views.append(view)
            history[-1]["images"] = images
            history[-1]["content"] += "\nAcquired images in order: " + ", ".join(views)

        tools = [
            get_tool_json_schema(t)
            for t in tools_to_call_from
            if t.name != "final_answer"
            and (t.name != "acquire_view" or self.episode.available)
        ]
        for spec in tools:
            function = spec["function"]
            fields = function["parameters"]["properties"]
            if function["name"] == "acquire_view":
                fields["view"]["enum"] = list(self.episode.available)
            if function["name"] == "accept_measurement":
                fields["view"]["enum"] = list(self.episode.observed)
                fields["method"]["enum"] = list(METHODS)
        start = perf_counter()
        response = ollama(
            {
                "model": self.model_id,
                "messages": history,
                "tools": tools,
                "options": self.options,
                "think": False,
            }
        )
        elapsed = perf_counter() - start
        self.seconds += elapsed
        message = response["message"]
        calls = message.get("tool_calls") or []
        self.episode.trace.append(
            {
                "inference_s": elapsed,
                "images": views,
                "calls": calls,
                "input_tokens": response.get("prompt_eval_count"),
            }
        )
        # Re-evaluate after each observation, even if the model proposed a batch.
        actions = []
        if calls:
            function = calls[0]["function"]
            actions.append(
                ChatMessageToolCall(
                    id=str(len(self.episode.trace)),
                    type="function",
                    function=ChatMessageToolCallFunction(
                        name=function["name"], arguments=function.get("arguments", {})
                    ),
                )
            )
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=message.get("content", ""),
            tool_calls=actions,
        )
