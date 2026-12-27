"""PDF text extraction, title extraction and overlapping chunking utilities."""
from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import List, Tuple

import fitz  # PyMuPDF

from .config import CHUNK_OVERLAP, CHUNK_SIZE, MAX_CHUNKS_PER_PAPER

_WS_RE = re.compile(r"\s+")
_BAD_META_TITLE = re.compile(r"(microsoft word|\.docx?$|latex|untitled|^microsoft excel)", re.I)


def file_sha1(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute content-based file ID (invariant to file moves/renames)."""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        while True:
            data = f.read(chunk_size)
            if not data:
                break
            h.update(data)
    return h.hexdigest()[:16]


def normalize_text(text: str) -> str:
    # Normalize common LaTeX ligatures for cleaner text and better embeddings
    for src, dst in [("\ufb01", "fi"), ("\ufb02", "fl"), ("\ufb00", "ff"), ("\ufb03", "ffi"), ("\ufb04", "ffl")]:
        text = text.replace(src, dst)
    return _WS_RE.sub(" ", text).strip()


def extract_title_from_doc(doc: fitz.Document, pdf_path: Path) -> str:
    """Best-effort extraction of a clean human-readable paper title.

    Strategy: (1) PDF metadata title if plausible; (2) largest-font text spans on
    page 1 before "Abstract" (academic titles are typically set in 16-24pt font,
    much larger than copyright footers or author affiliations); (3) clean filename.
    """
    meta_title = normalize_text((doc.metadata or {}).get("title") or "")
    if (
        len(meta_title) >= 8
        and not _BAD_META_TITLE.search(meta_title)
        and not meta_title.lower().startswith("published as")
    ):
        return meta_title

    try:
        page = doc[0]
        abstract_pos = None
        d = page.get_text("dict")
        lines_info = []
        max_size = 0.0
        for blk in d.get("blocks", []):
            if blk.get("type") != 0:
                continue
            for line in blk.get("lines", []):
                spans = line.get("spans", [])
                txt = normalize_text("".join(sp.get("text", "") for sp in spans))
                size = max((sp.get("size", 0) for sp in spans), default=0.0)
                y0 = line.get("bbox", [0, 0, 0, 0])[1]
                if not txt:
                    continue
                if re.fullmatch(r"abstract", txt, re.I):
                    abstract_pos = y0
                    continue
                # Skip arXiv watermark stamp and standalone date lines
                if re.search(r"arxiv\s*:|doi:|https?://", txt, re.I):
                    continue
                if len(txt) < 45 and re.search(r"\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b", txt, re.I):
                    continue
                if size > max_size:
                    max_size = size
                lines_info.append((y0, line["bbox"][0], size, txt))

        # Keep large-font lines above the Abstract heading (or upper 45% of page)
        cutoff_y = abstract_pos if abstract_pos is not None else page.rect.height * 0.45
        big = [(y, x, sz, t) for (y, x, sz, t) in lines_info if sz >= max_size * 0.85 and y < cutoff_y and sz >= 11]
        big.sort(key=lambda r: (round(r[0], 1), r[1]))
        parts: List[str] = []
        prev_y = None
        for y, _, _, t in big:
            # Merge same-line fragments, otherwise join separate title lines with space
            if prev_y is not None and abs(y - prev_y) < 3:
                parts[-1] += t
            else:
                parts.append(t)
            prev_y = y
        title = normalize_text(" ".join(parts)).strip(" ,.-")
        # Strip common preprint header prefixes if attached
        title = re.sub(r"^(arXiv:[^\s]+\s+[^\s]*\s*)", "", title)
        if 6 <= len(title) <= 240 and not re.search(r"arxiv|\d{4}\s*$", title):
            return title
    except Exception:
        pass

    # Fallback: cleaned filename stem
    stem = pdf_path.stem
    stem = re.sub(r"_\d{4}\.\d{4,5}(v\d+)?$", "", stem)
    stem = re.sub(r"^\d+[_\-\s]+", "", stem)
    return stem.replace("_", " ").strip()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """Split text into overlapping chunks, breaking preferably at sentence/word boundaries."""
    text = normalize_text(text)
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]
    chunks: List[str] = []
    start = 0
    n = len(text)
    step_floor = max(60, chunk_size - overlap)
    while start < n:
        end = min(start + chunk_size, n)
        if end < n:
            # Try to break at sentence end or space inside the second half of the window
            window = text[start:end]
            cut = max(window.rfind(". "), window.rfind("; "), window.rfind("? "))
            if cut < chunk_size // 2:
                cut = window.rfind(" ")
            if cut >= step_floor // 2:
                end = start + cut + 1
        piece = text[start:end].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if end >= n:
            break
        start = max(start + step_floor, end - overlap)
        if start >= n - 30:
            break
    return chunks


def parse_pdf_chunks(
    pdf_path: Path,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> Tuple[str, List[Tuple[int, str]]]:
    """Parse a PDF file into (title, [(page_number_1_based, chunk_text), ...])."""
    pdf_path = Path(pdf_path)
    chunks: List[Tuple[int, str]] = []
    with fitz.open(str(pdf_path)) as doc:
        title = extract_title_from_doc(doc, pdf_path)
        for pno in range(doc.page_count):
            page_text = doc[pno].get_text("text")
            for c in chunk_text(page_text, chunk_size=chunk_size, overlap=overlap):
                chunks.append((pno + 1, c))
    if not chunks:
        chunks.append((1, pdf_path.stem.replace("_", " ")))
    if len(chunks) > MAX_CHUNKS_PER_PAPER:
        # Uniformly subsample if a thesis-length PDF is given
        step = len(chunks) / MAX_CHUNKS_PER_PAPER
        chunks = [chunks[int(i * step)] for i in range(MAX_CHUNKS_PER_PAPER)]
    return title, chunks
