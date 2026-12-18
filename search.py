"""Show the best matches for a question:  python search.py "your question" """

import argparse

import rag

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Search your ingested PDFs")
    parser.add_argument("question")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--file", help="only search this PDF, e.g. my.pdf")
    args = parser.parse_args()

    results = rag.search(rag.connect(), args.question, args.limit, args.file)
    if not results:
        raise SystemExit("Nothing found. Have you ingested a PDF yet?")

    for rank, point in enumerate(results, start=1):
        info = point.payload
        print(f"\n{rank}. {info['file']}, page {info['page']} (score {point.score:.3f})")
        print("   " + " ".join(info["text"].split())[:400])