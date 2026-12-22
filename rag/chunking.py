"""Split documents into chunks: fixed size, recursive, and by markdown headings."""
import re

SEPARATORS = ["\n\n", "\n", ". ", " "]
HEADING = re.compile(r"^(#{1,6})\s+(.*)")   # 1-6 '#' then a space then the title


def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Split text into fixed-size chunks with overlap."""
    if size <= 0:
        raise ValueError("size must be positive")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be >= 0 and smaller than size")
    if not text:
        return []

    chunks = []
    step = size - overlap
    start = 0
    while True:
        chunks.append(text[start:start + size])
        if start + size >= len(text):
            break
        start += step
    return chunks


def pack(pieces: list[str], max_size: int, sep: str) -> list[str]:
    """Join pieces with sep, starting a new chunk whenever the next piece
    would push the current chunk over max_size."""
    chunks = []
    current = ""
    for piece in pieces:
        candidate = current + sep + piece if current else piece
        if len(candidate) <= max_size:
            current = candidate          # it fits: keep growing
        else:
            if current:                  # it doesn't fit: close the current chunk
                chunks.append(current)
            current = piece              # and start a new one with this piece
    if current:                          # don't lose the last chunk
        chunks.append(current)
    return chunks


def recursive_chunks(text: str, max_size: int, separators=SEPARATORS) -> list[str]:
    """Split on blank line → line → sentence → word, then pack back up to max_size."""
    if len(text) <= max_size:
        return [text] if text.strip() else []
    if not separators:
        return fixed_chunks(text, max_size, 0)

    sep, rest = separators[0], separators[1:]
    small_pieces = []
    for piece in text.split(sep):
        if len(piece) <= max_size:
            small_pieces.append(piece)
        else:
            small_pieces.extend(recursive_chunks(piece, max_size, rest))
    return pack(small_pieces, max_size, sep)


def split_sections(text: str) -> list[dict]:
    """Split markdown at heading lines. Each section gets its heading path."""
    sections = []
    stack = []          # [(level, title), ...], the headings we're currently "inside"
    body = []           # lines of the current section

    def close_section():
        content = "\n".join(body).strip()
        if content:
            path = " > ".join(title for level, title in stack if level > 1)   # skip the top-level title
            sections.append({"heading": path, "text": content})

    for line in text.splitlines():
        m = HEADING.match(line)
        if m:
            close_section()
            body = []
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            body.append(line)
    close_section()
    return sections


def chunk_doc(doc: dict, max_size: int) -> list[dict]:
    """One loaded doc → list of chunk records with metadata.
    Markdown is split by headings first; code is one section with no heading."""
    if doc["source"].endswith(".md"):
        sections = split_sections(doc["text"])
    else:
        sections = [{"heading": "", "text": doc["text"]}]

    records = []
    for sec in sections:
        for piece in recursive_chunks(sec["text"], max_size):
            i = len(records)
            records.append({
                "id": f"{doc['source']}#{i}",
                "source": doc["source"],
                "chunk_index": i,
                "heading": sec["heading"],
                "text": piece,
            })
    return records


def embed_text(c: dict) -> str:
    """What the embedding model reads: heading (or file path for code) + chunk text."""
    label = c["heading"] if c["heading"] else c["source"]
    return f"{label}\n{c['text']}"


def dedup(chunks: list[dict]) -> list[dict]:
    """Remove exact duplicate texts: keep the first, list the other files in also_in."""
    seen, unique = {}, []
    for c in chunks:
        t = c["text"]
        if t in seen:
            seen[t]["also_in"].append(c["source"])
        else:
            c["also_in"] = []
            seen[t] = c
            unique.append(c)
    return unique
