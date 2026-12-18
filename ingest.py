"""Load one PDF into Qdrant:  python ingest.py local/my.pdf

The whole job:
  PDF -> read each page -> cut into chunks -> turn into vectors -> save in Qdrant
"""

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------

# Built into Python
import argparse   # reads what you type after "python ingest.py"
import hashlib    # makes a "fingerprint" of a file
import os         # reads settings from docker-compose.yml
import uuid       # makes ID codes
from concurrent.futures import ThreadPoolExecutor  # does several jobs at the same time
from pathlib import Path                           # makes file paths easier to work with

# Installed from requirements.txt
import pypdfium2 as pdfium  # opens PDFs ("as pdfium" gives it a shorter name)
import pytesseract          # reads words in a picture (this is called OCR)
from PIL import Image       # handles pictures
from qdrant_client import QdrantClient, models  # the database, and its building blocks

# Our own file: the shared tools in rag.py
import rag

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

MAX_PAGES = 1000        # refuse PDFs longer than this
PAGES_PER_BATCH = 16    # work on 16 pages at a time, so a long PDF doesn't fill the memory
MIN_TEXT = 50           # fewer visible characters than this: treat the page as a scan
OCR_DPI = 300           # how sharp the page picture is; blurry pictures are hard to read
OCR_MAX_PIXELS = 5000   # longest side, so huge pages don't use up memory

# How many scanned pages to read at once. Settings from docker-compose.yml
# arrive as text, so int() turns "4" into the number 4.
OCR_WORKERS = int(os.getenv("OCR_WORKERS", "4"))


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def document_id(path: Path) -> str:
    """Same file and same settings give the same ID, so re-runs can resume

    Think of it as the PDF's fingerprint. Change one letter in the PDF, or
    change the chunk settings, and the fingerprint is completely different.
    """
    # Start the fingerprint with our chunk settings.
    # .encode() turns text into bytes, which is what sha256 needs.
    digest = hashlib.sha256(f"{rag.CHUNK_SIZE}/{rag.CHUNK_OVERLAP}/".encode())

    digest.update(path.read_bytes())  # add everything inside the PDF
    return digest.hexdigest()         # give it back as a string of letters and numbers


def visible_length(text: str) -> int:
    """Number of characters, ignoring spaces and line breaks

    A page containing only blank lines should count as 0.
    """
    # .split() breaks the text apart at every space, "".join() glues it back
    # together without them, and len() counts what's left.
    return len("".join(text.split()))


# ---------------------------------------------------------------------------
# Reading pages
# ---------------------------------------------------------------------------

def read_page(pdf: pdfium.PdfDocument, index: int) -> tuple[str, Image.Image | None]:
    """Return the page's text, plus a picture of the page if it needs OCR

    pdf:     the open PDF
    index:   which page, counting from 0
    Returns: two things, (text, image). image is None if OCR isn't needed.
    """
    # First, try the fast way: copy the text stored inside the PDF
    page = pdf[index]
    textpage = page.get_textpage()
    text = rag.clean_text(textpage.get_text_bounded())
    textpage.close()  # finished with this, so free its memory

    image = None  # assume we won't need a picture

    # Almost no text? It's probably a scan, so take a picture of the page.
    if visible_length(text) < MIN_TEXT:
        # How much to enlarge the page. PDFs use 72 points per inch, so
        # 300 / 72 gives 300 dots per inch. min() picks the smaller option,
        # which stops a poster-sized page from becoming a gigantic picture.
        scale = min(OCR_DPI / 72, OCR_MAX_PIXELS / max(page.get_size()))

        bitmap = page.render(scale=scale, grayscale=True)  # draw the page in gray
        image = bitmap.to_pil().copy()  # keep our own copy of the picture...
        bitmap.close()                  # ...so the original can be thrown away
    page.close()
    return text, image


def ocr(image: Image.Image) -> str:
    """Read the words in a picture of a page, then tidy them up"""
    return rag.clean_text(pytesseract.image_to_string(image, lang="eng"))  # "eng" = English


# ---------------------------------------------------------------------------
# Talking to Qdrant
# ---------------------------------------------------------------------------

def last_stored_page(client: QdrantClient, doc_id: str) -> int:
    """Where an earlier run got to (0 if this PDF is new)

    Like a bookmark: if we stopped at page 48, we carry on from there.
    """
    # .scroll() looks through saved chunks without doing a meaning search.
    # It returns two things. We only need the first, and "_" is the usual
    # name for something you plan to ignore.
    points, _ = client.scroll(
        rag.COLLECTION,
        scroll_filter=models.Filter(must=[rag.match("doc_id", doc_id)]),  # only this PDF
        order_by=models.OrderBy(key="page", direction=models.Direction.DESC),  # highest page first
        limit=1,  # we only need the top one
    )
    # If we found something, return its page number. Otherwise start from 0.
    return points[0].payload["page"] if points else 0


def store(
    client: QdrantClient, doc_id: str, file: str, pages: list[tuple[int, str]]
) -> int:
    """Chunk, embed and save some pages; return the number of chunks

    client: the connection to Qdrant
    doc_id: the PDF's fingerprint
    file:   the PDF's filename
    pages:  a list of (page number, page text) pairs
    """
    # Step 1: cut each page into chunks, remembering where each one came from.
    # enumerate() counts as it goes, so "number" is 0, 1, 2... on each page.
    chunks = []
    for page, page_text in pages:
        for number, text in enumerate(rag.splitter.split_text(page_text)):
            chunks.append((page, number, text))
    if not chunks:
        return 0  # these pages had no text, so there's nothing to save

    # Step 2: turn every chunk's text into a vector.
    # Each chunk is (page, number, text), and here we only want the text.
    vectors = rag.embed_documents([text for _, _, text in chunks])

    # Step 3: put each chunk and its vector together into a "point",
    # which is Qdrant's word for one saved item.
    points = []
    # zip() pairs the two lists up: first chunk with first vector, and so on.
    # strict=True gives an error if the lists are different lengths.
    for (page, number, text), vector in zip(chunks, vectors, strict=True):
        # A repeatable ID: the same PDF, page and chunk number always make the
        # same ID, so saving a chunk twice overwrites it instead of copying it.
        point_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}/{page}/{number}"))

        # The label on the note card: which PDF, which page, and the words.
        # search.py shows you this information.
        payload = {"doc_id": doc_id, "file": file, "page": page, "text": text}
        points.append(models.PointStruct(id=point_id, vector=vector, payload=payload))

    # Step 4: save them all. "Upsert" means update it if it exists, insert it
    # if it doesn't. wait=True means don't continue until it's really saved.
    client.upsert(rag.COLLECTION, points=points, wait=True)
    return len(points)


# ---------------------------------------------------------------------------
# The main job: this runs everything above in the right order
# ---------------------------------------------------------------------------

def ingest(path: Path) -> None:
    """Load one PDF from start to finish"""

    # --- 1. Check the PDF before doing any work ---

    # "raise SystemExit(...)" prints a message and stops the program
    if not path.is_file():
        raise SystemExit(f"File not found: {path}")

    # "try" something that might fail, and "except" says what to do if it does
    try:
        pdf = pdfium.PdfDocument(path)
    except pdfium.PdfiumError as error:
        raise SystemExit(f"Can't open {path.name}. Is it damaged or locked? ({error})")

    total = len(pdf)  # number of pages
    if total > MAX_PAGES:
        raise SystemExit(f"{path.name} has {total} pages; the limit is {MAX_PAGES}.")

    # --- 2. Connect, and find out where to start ---

    client = rag.connect()
    doc_id = document_id(path)
    done = last_stored_page(client, doc_id)  # the bookmark: 0 for a new PDF
    print(f"{path.name}: {total} pages, starting after page {done}")

    # Things to count along the way
    new_chunks = scanned = 0  # chunks saved, and pages that needed OCR
    blank = []                # page numbers where we found no text

    # --- 3. Work through the PDF, 16 pages at a time ---

    # The "pool" is a team of workers (4 by default) for reading scanned pages.
    # "with" sends the team home automatically when the work is finished.
    with ThreadPoolExecutor(OCR_WORKERS) as pool:

        # range(start, stop, step) counts 0, 16, 32, 48...
        for first in range(done, total, PAGES_PER_BATCH):
            # Where this batch ends. min() stops us running past the last page.
            last = min(first + PAGES_PER_BATCH, total)

            # Read each page. Every result is a (text, image) pair.
            results = [read_page(pdf, index) for index in range(first, last)]

            # Hand each picture to a worker. pool.submit() starts the job and
            # moves on without waiting. Pages that don't need OCR get None.
            jobs = [
                pool.submit(ocr, image) if image is not None else None
                for _, image in results
            ]

            # Collect the final text for each page in this batch
            pages = []
            for offset, (text, _) in enumerate(results):
                # Computers count from 0 but people count pages from 1, so add 1
                page_number = first + offset + 1

                job = jobs[offset]
                if job is not None:
                    scanned += 1
                    # job.result() waits for the worker to finish. max() then
                    # keeps whichever text is longer: the PDF's own, or OCR's.
                    text = max(text, job.result(), key=visible_length)

                if text:
                    pages.append((page_number, text))
                else:
                    blank.append(page_number)

            # Save this batch before starting the next one. If the program
            # stops, only the batch it was working on has to be redone.
            new_chunks += store(client, doc_id, path.name, pages)
            print(f"  page {last}/{total}, {new_chunks} new chunks")

    # --- 4. Clean up ---

    # If this file was ingested before and has changed, remove the old version.
    # Delete chunks that have the same filename but a different
    # fingerprint. This comes last so the old version stays
    # searchable until the new one is completely saved.
    client.delete(
        rag.COLLECTION,
        points_selector=models.Filter(
            must=[rag.match("file", path.name)],
            must_not=[rag.match("doc_id", doc_id)],
        ),
        wait=True,
    )

    # --- 5. Report what happened ---

    print(f"Done: {new_chunks} new chunks, {scanned} pages read with OCR.")
    if blank:
        # blank[:20] shows only the first 20, in case there are hundreds
        print(f"No text found on {len(blank)} page(s), starting with: {blank[:20]}")


# ---------------------------------------------------------------------------
# Starting point
# ---------------------------------------------------------------------------

# Only true when you run this file directly, not when another file imports it
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load one PDF into Qdrant")
    parser.add_argument("pdf", type=Path)  # you must type a PDF's path
    ingest(parser.parse_args().pdf)        # read what was typed, then start the job