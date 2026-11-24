"""Download public-domain books from Project Gutenberg into data/.

    haystack.txt    filler text for needle-in-a-haystack tests
    perplexity.txt  long text for the perplexity test

Usage: .venv/bin/python scripts/download_data.py
"""
import pathlib
import re
import urllib.request

BOOKS = {
    "haystack.txt": 1342,     # Pride and Prejudice, Jane Austen
    "perplexity.txt": 2701,   # Moby-Dick, Herman Melville
}
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def strip_gutenberg_boilerplate(text):
    start = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
    end = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG EBOOK", text)
    text = text[start.end() if start else 0 : end.start() if end else len(text)]
    return re.sub(r"\s+", " ", text).strip()   # one long paragraph-free string


def book_urls(book_id):
    """Main site first, then official mirrors (the main site sometimes returns 503)."""
    digits = "/".join(str(book_id)[:-1])  # 1342 -> "1/3/4"
    yield f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
    yield f"https://gutenberg.pglaf.org/{digits}/{book_id}/{book_id}-0.txt"
    yield f"https://mirrors.xmission.com/gutenberg/{digits}/{book_id}/{book_id}-0.txt"


def download(book_id):
    for url in book_urls(book_id):
        try:
            return urllib.request.urlopen(url, timeout=60).read().decode("utf-8", errors="ignore")
        except OSError as e:
            print(f"  {url} failed ({e}), trying next")
    raise RuntimeError(f"could not download book {book_id}")


def main():
    DATA.mkdir(exist_ok=True)
    for name, book_id in BOOKS.items():
        text = strip_gutenberg_boilerplate(download(book_id))
        (DATA / name).write_text(text)
        print(f"{name}: book {book_id}, {len(text):,} characters")


if __name__ == "__main__":
    main()
