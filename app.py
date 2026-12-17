import json
import os
import sys
import time
from collections.abc import Iterator

import requests

API_BASE = os.getenv("LLM_API_BASE", "http://localhost:8080/v1")
MODEL = os.getenv("LLM_MODEL", "phi-3.5-mini-instruct")

# (seconds to connect, seconds to wait for data). The second is long because
# the first request also loads the model into memory.
TIMEOUT = (5, 600)


class App:
    """Simple app that talks with LocalAI's API"""

    def __init__(self, api_base: str = API_BASE, model: str = MODEL):
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.session = requests.Session()

    def list_models(self) -> list[str]:
        """Return the names of the available models"""
        response = self.session.get(f"{self.api_base}/models", timeout=10)
        response.raise_for_status()
        return [model["id"] for model in response.json()["data"]]

    @staticmethod
    def _format_phi_prompt(messages: list[dict[str, str]]) -> str:
        """Turn the whole conversation into Phi's expected input format"""
        turns = [f"<|{m['role']}|>\n{m['content']}<|end|>\n" for m in messages]
        return "".join(turns) + "<|assistant|>\n"

    def chat(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Send the conversation and yield the reply piece by piece"""
        data = {
            "model": self.model,
            "prompt": self._format_phi_prompt(messages),
            "stream": True,
            "temperature": 0.3,
            "max_tokens": 1024,
            "stop": ["<|endoftext|>", "<|end|>"],
        }
        with self.session.post(
            f"{self.api_base}/completions", json=data, stream=True, timeout=TIMEOUT
        ) as response:
            if not response.ok:
                raise RuntimeError(f"LocalAI returned {response.status_code}: {response.text}")

            for raw_line in response.iter_lines():
                line = raw_line.decode("utf-8")
                if not line.startswith("data:"):
                    continue
                payload = line.removeprefix("data:").strip()
                if payload == "[DONE]":
                    return
                event = json.loads(payload)
                if event.get("error"):
                    raise RuntimeError(f"LocalAI error: {event['error']}")
                for choice in event.get("choices") or []:
                    if text := choice.get("text"):
                        yield text


def basic_chat() -> None:
    """Ask one example question and print the reply as it arrives"""
    app = App()
    models = app.list_models()
    print("Available models:", ", ".join(models) or "none")
    if app.model not in models:
        raise RuntimeError(f"LocalAI hasn't loaded '{app.model}'. Check the models folder and its YAML file.")

    messages = [
        {"role": "system", "content": "You are a helpful and concise assistant."},
        {"role": "user", "content": "What is Software Engineering in one sentence?"},
    ]
    print(f"\nQuestion: {messages[-1]['content']}\nAnswer: ", end="", flush=True)

    start = time.perf_counter()
    received = False
    for piece in app.chat(messages):
        received = True
        print(piece, end="", flush=True)
    if not received:
        raise RuntimeError("The model returned an empty reply")
    print(f"\n\nTime taken: {time.perf_counter() - start:.1f}s")


if __name__ == "__main__":
    print("This is a local AI app... are you ready to chat?")
    try:
        basic_chat()
    except (requests.RequestException, RuntimeError) as error:
        print(f"\nError: {error}", file=sys.stderr)
        sys.exit(1)