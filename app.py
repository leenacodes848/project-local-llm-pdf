"""Ask questions about your PDFs:  python app.py

For every question:
  1. Retrieve: find the chunks closest in meaning     (rag.py + Qdrant)
  2. Augment:  paste those chunks into the prompt     (build_messages)
  3. Generate: have the LLM write an answer from them (App.chat)
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

# Built into Python
import json   # reads the JSON data LocalAI sends back
import os     # reads settings from docker-compose.yml
import sys    # exit codes and error output
import time   # measures how long an answer takes
from collections.abc import Iterator  # type hint: "gives you values one at a time"

# Installed from requirements.txt
import requests  # sends web requests to LocalAI
from qdrant_client import QdrantClient, models        # used here for type hints
from qdrant_client.http.exceptions import ApiException  # errors from Qdrant

# Our shared tools: connect() and search()
import rag

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

API_BASE = os.getenv("LLM_API_BASE", "http://localhost:8080/v1")  # LocalAI's address
MODEL = os.getenv("LLM_MODEL", "phi-3.5-mini-instruct")  # the "name" in the model's YAML

# (seconds to connect, seconds to wait for data). The second is long because
# the first request also loads the model into memory.
TIMEOUT = (5, 600)

# How many chunks to give the LLM. More chunks means more to work with, but a
# slower answer. 5 chunks is about 2,250 tokens, which fits the 8,192 limit.
CHUNKS_PER_QUESTION = 2

# The standing instructions, sent with every question
SYSTEM_PROMPT = (
    "You answer questions using only the passages you are given. "
    "Be concise. Mention the page numbers you used, like (page 12). "
    "If the passages don't contain the answer, say: "
    "\"I couldn't find that in the PDF.\""
)


# ---------------------------------------------------------------------------
# Talking to the LLM
# ---------------------------------------------------------------------------

class App:
    """Simple app that talks with LocalAI's API

    It knows nothing about PDFs or searching. It only sends text to the LLM
    and passes the reply back.
    """

    def __init__(self, api_base: str = API_BASE, model: str = MODEL):
        """Runs automatically when you write App()"""
        self.api_base = api_base.rstrip("/")  # remove a trailing "/" if there is one
        self.model = model
        self.session = requests.Session()     # reuses one connection, which is faster

    def list_models(self) -> list[str]:
        """Return the names of the available models"""
        response = self.session.get(f"{self.api_base}/models", timeout=10)
        response.raise_for_status()  # turns a failed request into an error
        return [model["id"] for model in response.json()["data"]]

    # @staticmethod: belongs to the class, but doesn't need anything from "self"
    @staticmethod
    def _format_phi_prompt(messages: list[dict[str, str]]) -> str:
        """Turn the whole conversation into Phi's expected input format

        Phi was trained on text marked up like this:
            <|system|>
            You answer questions...<|end|>
            <|user|>
            What is a hook?<|end|>
            <|assistant|>

        Ending with <|assistant|> tells Phi it's its turn to write.
        """
        turns = [f"<|{m['role']}|>\n{m['content']}<|end|>\n" for m in messages]
        return "".join(turns) + "<|assistant|>\n"

    def chat(self, messages: list[dict[str, str]]) -> Iterator[str]:
        """Send the conversation and yield the reply piece by piece"""
        data = {
            "model": self.model,
            "prompt": self._format_phi_prompt(messages),
            "stream": True,       # ask LocalAI to send the reply in pieces
            "temperature": 0.3,   # low = focused and predictable, high = more creative
            "max_tokens": 400,   # the longest reply allowed
            "stop": ["<|endoftext|>", "<|end|>"],  # stop writing at either marker
        }

        # stream=True here tells requests not to wait for the whole reply.
        # "with" closes the connection when we're finished.
        with self.session.post(
            f"{self.api_base}/completions", json=data, stream=True, timeout=TIMEOUT
        ) as response:
            if not response.ok:
                raise RuntimeError(f"LocalAI returned {response.status_code}: {response.text}")

            # Each piece arrives as a line like:  data: {"choices": [{"text": "Hel"}]}
            for raw_line in response.iter_lines():
                line = raw_line.decode("utf-8")      # bytes -> text
                if not line.startswith("data:"):     # skip blank lines
                    continue
                payload = line.removeprefix("data:").strip()
                if payload == "[DONE]":              # LocalAI's "that's everything"
                    return
                event = json.loads(payload)          # JSON text -> Python dictionary
                if event.get("error"):
                    raise RuntimeError(f"LocalAI error: {event['error']}")
                for choice in event.get("choices") or []:
                    # ":=" saves the text in a variable and checks it isn't empty
                    if text := choice.get("text"):
                        yield text                   # hand this piece over, then pause


# ---------------------------------------------------------------------------
# RAG: connecting the search to the LLM
# ---------------------------------------------------------------------------

def build_messages(
    question: str, chunks: list[models.ScoredPoint]
) -> list[dict[str, str]]:
    """The "augment" step: put the chunks and the question into one prompt

    question: what you typed
    chunks:   the search results from rag.search()
    Returns:  the messages to send to the LLM
    """
    # Label each chunk with its file and page, so the LLM can mention pages
    passages = "\n\n".join(
        f"[{chunk.payload['file']}, page {chunk.payload['page']}]\n{chunk.payload['text']}"
        for chunk in chunks
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        # The question goes last, so it's the freshest thing the LLM has read
        {"role": "user", "content": f"Passages:\n\n{passages}\n\nQuestion: {question}"},
    ]


def answer(app: App, client: QdrantClient, question: str) -> None:
    """Answer one question and print the reply as it arrives"""
    start = time.perf_counter()  # start the stopwatch

    # 1. Retrieve: find the closest chunks. No LLM is involved here.
    chunks = rag.search(client, question, limit=CHUNKS_PER_QUESTION)
    if not chunks:
        print("Nothing to search yet. Ingest a PDF first.")
        return

    # 2. Augment: build the prompt
    messages = build_messages(question, chunks)

    # 3. Generate: print each piece of the answer as it arrives.
    # end="" keeps the pieces on one line, and flush=True shows them right away.
    print(f"\nFound {len(chunks)} passages. The model is reading them, which can take a few minutes...")
    print("\nAnswer: ", end="", flush=True)
    received = False
    for piece in app.chat(messages):
        received = True
        print(piece, end="", flush=True)
    if not received:
        raise RuntimeError("The model returned an empty reply")

    # List the pages we gave the LLM. This comes from our search results, not
    # from the LLM, so these page numbers can't be made up.
    # dict.fromkeys() removes duplicates and keeps the order.
    sources = dict.fromkeys(
        f"{chunk.payload['file']}, page {chunk.payload['page']}" for chunk in chunks
    )
    print("\n\nPages searched:")
    for source in sources:
        print(f"  - {source}")
    print(f"Time taken: {time.perf_counter() - start:.1f}s")


# ---------------------------------------------------------------------------
# The main program
# ---------------------------------------------------------------------------

def main() -> None:
    """Check everything is ready, then answer questions until you quit"""
    # Is the LLM available?
    app = App()
    available = app.list_models()
    if app.model not in available:
        raise RuntimeError(
            f"LocalAI hasn't loaded '{app.model}'. Check the models folder and its YAML file."
        )

    # Connect to the vector database
    client = rag.connect()

    print("Ask a question about your PDFs. Press Enter on an empty line to quit.")
    while True:  # repeat until "break"
        question = input("\nQuestion: ").strip()
        if not question:
            break
        answer(app, client, question)


# Only true when you run this file directly
if __name__ == "__main__":
    try:
        main()
    except (EOFError, KeyboardInterrupt):
        # Ctrl+D, Ctrl+C, or no keyboard attached: leave quietly
        print("\nBye!")
    except (requests.RequestException, ApiException, RuntimeError) as error:
        # Problems with LocalAI, Qdrant or the model: show a short message.
        # Exit code 1 tells Docker that something went wrong.
        print(f"\nError: {error}", file=sys.stderr)
        sys.exit(1)