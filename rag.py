"""Shared pieces: chunking, embedding, and talking to Qdrant.

ingest.py and search.py both import this file. Keeping these pieces in one
place means both scripts always use the same model and settings. If they
didn't match, search results would be meaningless.
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

# Built into Python
import os                        # reads environment variables (set in docker-compose.yml)
import re                        # finds and replaces text using patterns ("regular expressions")
from functools import lru_cache  # remembers a function's result so it isn't worked out again

# Installed from requirements.txt
from fastembed import TextEmbedding  # runs the embedding model
from langchain_text_splitters import RecursiveCharacterTextSplitter  # cuts long text into chunks
from qdrant_client import QdrantClient, models  # QdrantClient talks to the database;
                                                # models has its building blocks, like filters

# ---------------------------------------------------------------------------
# Settings (CAPITALS are a Python convention for values that shouldn't change
# while the program runs)
# ---------------------------------------------------------------------------

# The database's address. Uses the QDRANT_URL environment variable if it's set
# (docker-compose.yml sets it to http://qdrant:6333). Otherwise it falls back
# to localhost, for running this file outside Docker.
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# The model that turns text into vectors (lists of numbers that capture meaning).
# If you change the model, change COLLECTION too and ingest your PDFs again.
# Vectors from different models can't be compared.
EMBED_MODEL = "nomic-ai/nomic-embed-text-v1.5-Q"

# How many numbers are in each vector. The model decides this, not us,
# and Qdrant has to be told the same size.
VECTOR_SIZE = 768

# A collection is like a table in a database. Including the model's name
# helps keep vectors from different models apart.
COLLECTION = "pdf_chunks_nomic_v1_5"

# The longest a chunk can be, in characters. English averages about 4
# characters per token, so this is ~450 tokens.
# Bigger chunks give more context but less precise matches.
# Smaller chunks are more precise but can lose context.
CHUNK_SIZE = 1800

# Neighboring chunks can share up to this many characters, so an idea that
# falls on the edge of one chunk isn't lost.
CHUNK_OVERLAP = 200

# The tool that does the cutting. "Recursive" means it tries the cleanest break
# first (paragraphs), then lines, then words, and only cuts through the middle
# of a word as a last resort.
splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP
)


# ---------------------------------------------------------------------------
# Cleaning text
# ---------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Undo common PDF damage: split words, odd characters, extra spaces

    Used by: ingest.py, on every page.
    Takes:   the raw text of a page.
    Returns: the same text, tidied up. Cleaner text makes better vectors.
    """
    # Different systems mark the end of a line differently. Make them all "\n".
    # "\x00" is an invalid character that some PDFs contain, so remove it.
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")

    # Rejoin words that were split across two lines: "exam-" + "ple" -> "example".
    # Reading the pattern from left to right:
    #   (\w)               a letter or number, remembered as \1
    #   [-\u00ad\ufffe]    a hyphen, or one of two hidden hyphen characters
    #   \s*\n\s*           a line break, with any spaces around it
    #   (\w)               a letter or number, remembered as \2
    # r"\1\2" keeps the two letters and drops everything between them.
    # Downside: a real hyphen at a line end goes too ("well-/known" -> "wellknown").
    text = re.sub(r"(\w)[-\u00ad\ufffe]\s*\n\s*(\w)", r"\1\2", text)

    # Remove any hidden hyphen characters that are left
    text = text.replace("\ufffe", "").replace("\u00ad", "")

    # Turn any run of spaces or tabs into a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Turn 3 or more line breaks into 2, so paragraphs stay separate without big
    # gaps. .strip() removes empty space from the start and end.
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# ---------------------------------------------------------------------------
# Embedding: turning text into vectors
# ---------------------------------------------------------------------------

# @lru_cache is a "decorator": it adds behavior to the function below it.
# The first call loads the model, which is slow. Later calls get the same
# model back immediately. maxsize=1 means "remember one result".
@lru_cache(maxsize=1)
def get_embedder() -> TextEmbedding:
    """Load the model once, the first time it's needed"""
    return TextEmbedding(EMBED_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    """Turn texts into vectors, in small batches to keep memory use low

    Used by: the two functions below, which add the right label first.
    Takes:   a list of texts.
    Returns: one vector per text, in the same order. Each vector is a list of
             768 numbers, so the result is a list of lists.
    """
    # batch_size=16  processes 16 texts at a time
    # .tolist()      converts each vector to an ordinary Python list
    # [... for ...]  a "list comprehension": builds a list using a loop on one line
    return [vector.tolist() for vector in get_embedder().embed(texts, batch_size=16)]


# The Nomic model was trained with a label at the start of each text, saying
# whether it's a document or a question. Leaving the labels out makes search
# worse, and nothing warns you.

def embed_documents(texts: list[str]) -> list[list[float]]:
    """Turn PDF chunks into vectors. Used by ingest.py."""
    return embed([f"search_document: {text}" for text in texts])


def embed_question(question: str) -> list[float]:
    """Turn one question into one vector. Used by search() below."""
    # embed() expects a list, so the question goes in as a list of one.
    # [0] takes the single vector back out.
    return embed([f"search_query: {question}"])[0]


# ---------------------------------------------------------------------------
# Qdrant: storing and searching vectors
# ---------------------------------------------------------------------------

def connect() -> QdrantClient:
    """Connect to Qdrant, creating the collection the first time

    Used by: ingest.py and search.py, before anything else.
    Returns: a client, the object used for every request to the database.
    """
    # timeout=60 gives each request up to 60 seconds before giving up
    client = QdrantClient(url=QDRANT_URL, timeout=60)

    # Only runs the first time. After that the collection already exists.
    if not client.collection_exists(COLLECTION):
        client.create_collection(
            COLLECTION,
            # Describes the vectors we'll store. COSINE compares the direction
            # two vectors point in: similar direction means similar meaning.
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE, distance=models.Distance.COSINE
            ),
        )

        # The "payload" is the extra information stored beside each vector.
        # Like the index of a book, an index here lets Qdrant find matching
        # entries without checking every one.
        keyword = models.PayloadSchemaType.KEYWORD  # text that must match exactly
        integer = models.PayloadSchemaType.INTEGER  # whole numbers, which can be sorted
        client.create_payload_index(COLLECTION, "file", field_schema=keyword)    # PDF's filename
        client.create_payload_index(COLLECTION, "doc_id", field_schema=keyword)  # PDF's fingerprint
        client.create_payload_index(COLLECTION, "page", field_schema=integer)    # page number
    return client


def match(field: str, value: str) -> models.FieldCondition:
    """A filter condition: this field must equal this value

    Example: match("file", "my.pdf") means "only chunks from my.pdf".
    This is just a shortcut, because Qdrant's own version is long.
    """
    return models.FieldCondition(key=field, match=models.MatchValue(value=value))


def search(
    client: QdrantClient, question: str, limit: int = 5, file: str | None = None
) -> list[models.ScoredPoint]:
    """Return the chunks closest in meaning to the question, best first

    client:   the connection returned by connect()
    question: what you want to find, in plain English
    limit:    how many chunks to return (5 unless you say otherwise)
    file:     only search this PDF; None means search all of them
    Returns:  a list of results. Each has a .score (higher is closer) and a
              .payload (the text, filename and page number).
    """
    # Build a filter if a filename was given. Otherwise None means "no filter".
    only_file = models.Filter(must=[match("file", file)]) if file else None

    return client.query_points(
        COLLECTION,                      # where to search
        query=embed_question(question),  # the question as a vector
        query_filter=only_file,          # limits the search to one PDF, if set
        limit=limit,                     # how many results to return
        with_payload=True,               # include the text and page, not just IDs
    ).points                             # .points is the list of results in the response