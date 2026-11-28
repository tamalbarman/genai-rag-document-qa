import re


def extract_pages_from_pdf(file_path: str) -> list[dict]:
    """Extract non-empty text per page from a PDF file."""
    from pypdf import PdfReader

    reader = PdfReader(file_path)
    pages = []

    for page_num, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append({"page": page_num, "text": page_text})

    return pages


def extract_text_from_pdf(file_path: str) -> str:
    """Extract full concatenated text from a PDF file."""
    return "\n".join(p["text"] for p in extract_pages_from_pdf(file_path))


def _split_long_segment(segment: str, chunk_size: int) -> list[str]:
    """Split a segment that exceeds chunk_size along word boundaries."""
    words = segment.split()
    if not words:
        return []

    parts = []
    current = words[0]
    for word in words[1:]:
        if len(current) + 1 + len(word) <= chunk_size:
            current += " " + word
        else:
            parts.append(current)
            current = word
    parts.append(current)
    return parts


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    """Split text into sentence- and paragraph-aware chunks with word overlap."""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    # Split into paragraphs, then sentences
    raw_units = []
    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        sentences = re.split(r"(?<=[.!?])\s+|\n+", para)
        for sent in sentences:
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > chunk_size:
                raw_units.extend(_split_long_segment(sent, chunk_size))
            else:
                raw_units.append(sent)

    chunks = []
    current_units = []
    current_len = 0

    for unit in raw_units:
        added_len = len(unit) + (1 if current_units else 0)
        if current_len + added_len <= chunk_size:
            current_units.append(unit)
            current_len += added_len
        else:
            if current_units:
                chunks.append(" ".join(current_units))

            # Build overlap tail from the end of current_units without exceeding chunk_size
            overlap_units = []
            overlap_len = 0
            max_overlap_budget = min(overlap, max(0, chunk_size - len(unit) - 1))
            for prev in reversed(current_units):
                extra = len(prev) + (1 if overlap_units else 0)
                if overlap_len + extra <= max_overlap_budget:
                    overlap_units.insert(0, prev)
                    overlap_len += extra
                else:
                    break

            current_units = overlap_units + [unit]
            current_len = sum(len(u) for u in current_units) + max(0, len(current_units) - 1)

    if current_units:
        chunks.append(" ".join(current_units))

    return chunks


def process_pdf(
    file_path: str,
    filename: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """Extract PDF pages and return chunk dicts with source and page metadata."""
    pages = extract_pages_from_pdf(file_path)
    records = []

    for page_info in pages:
        page_chunks = chunk_text(page_info["text"], chunk_size=chunk_size, overlap=overlap)
        for chunk in page_chunks:
            records.append(
                {
                    "text": chunk,
                    "source": filename,
                    "page": page_info["page"],
                }
            )

    return records


def process_document(
    file_path: str,
    filename: str,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[dict]:
    """Process a PDF, TXT, or Markdown file into chunk records with metadata."""
    if filename.lower().endswith(".pdf"):
        return process_pdf(file_path, filename, chunk_size=chunk_size, overlap=overlap)

    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    return [
        {
            "text": chunk,
            "source": filename,
            "page": None,
        }
        for chunk in chunks
    ]
