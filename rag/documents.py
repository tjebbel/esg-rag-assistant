"""Load documents (Markdown, text, PDF, HTML) and cut them into chunks that keep their headings."""
from __future__ import annotations

import hashlib
import re
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path

SUPPORTED = (".md", ".txt", ".pdf", ".html", ".htm")


@dataclass
class Document:
    id: str
    title: str
    text: str
    source: str  # URL(s) or file name
    path: str
    page_starts: list[int] = field(default_factory=list)  # PDFs: where each page begins, in characters without whitespace


@dataclass
class Chunk:
    id: str
    doc_id: str
    title: str
    section: str
    text: str
    source: str
    context: str = ""  # optional LLM-written sentence that situates the chunk in its document
    page: int | None = None  # PDFs: the page the chunk starts on

    @property
    def heading(self) -> str:
        return f"{self.title} > {self.section}" if self.section else self.title

    @property
    def place(self) -> str:
        """The section shown with a citation, with the page for a PDF: 'Water > p. 12'."""
        return " > ".join(part for part in (self.section, f"p. {self.page}" if self.page else "") if part)

    @property
    def embed_text(self) -> str:
        """What gets embedded and keyword-indexed by default: headings carry a lot of meaning."""
        return self.index_text()

    def index_text(self, headers: bool = True, context: bool = True) -> str:
        """Text for the indexes. headers: prepend 'Title > Section' (contextual chunk headers);
        context: prepend the LLM-written situating sentence, when there is one (contextual retrieval)."""
        parts = []
        if context and self.context:
            parts.append(self.context)
        if headers:
            parts.append(self.heading)
        parts.append(self.text)
        return "\n".join(parts)


# ----------------------------------------------------------------------------- loading


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """Read a simple `key: value` block between --- lines at the top of a Markdown file."""
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 3)
    if end == -1:
        return {}, text
    meta = {}
    for line in text[3:end].strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            meta[key.strip().lower()] = value.strip()
    return meta, text[end + 4 :].lstrip("\n")


def load_document(path: Path) -> Document:
    suffix = path.suffix.lower()
    page_starts: list[int] = []
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        pages = [page.extract_text() or "" for page in reader.pages]
        position = 0
        for page in pages:
            page_starts.append(position)
            position += len(_compact(page))
        text = "\n\n".join(pages)
        meta = {"title": (reader.metadata.title if reader.metadata and reader.metadata.title else "")}
    elif suffix in (".html", ".htm"):
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(path.read_text(errors="ignore"), "html.parser")
        for tag in soup(["script", "style", "nav", "header", "footer"]):
            tag.decompose()
        text = soup.get_text("\n")
        meta = {"title": soup.title.get_text(strip=True) if soup.title else ""}
    else:
        meta, text = parse_front_matter(path.read_text(errors="ignore"))
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    title = meta.get("title") or _first_heading(text) or path.stem.replace("-", " ").replace("_", " ")
    return Document(id=path.stem, title=title, text=text, source=meta.get("sources") or path.name, path=str(path), page_starts=page_starts)


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def load_folder(*folders: Path, problems: list[str] | None = None) -> list[Document]:
    """Load every supported file. A file that cannot be read is skipped and named in `problems`.

    Ids come from file names. When two files share one (report.md and report.pdf), the later ones get
    their extension or folder added, because chunk ids must be unique: citations look chunks up by id.
    """
    documents: list[Document] = []
    seen: set[str] = set()
    for folder in folders:
        if not folder.exists():
            continue
        for path in sorted(folder.rglob("*")):
            if path.suffix.lower() not in SUPPORTED or not path.is_file():
                continue
            try:
                document = load_document(path)
            except Exception as exc:  # a damaged or encrypted file must not take the other documents down
                _note(problems, f"{path.name}: could not be read ({type(exc).__name__})")
                continue
            if not document.text:
                _note(problems, f"{path.name}: no text found" + (" (a scan needs OCR first)" if path.suffix.lower() == ".pdf" else ""))
                continue
            base, number = document.id, 2
            for candidate in (base, f"{base}-{path.suffix[1:].lower()}", f"{path.parent.name}-{base}"):
                if candidate not in seen:
                    document.id = candidate
                    break
            while document.id in seen:
                document.id, number = f"{base}-{number}", number + 1
            seen.add(document.id)
            documents.append(document)
    return documents


def _note(problems: list[str] | None, message: str) -> None:
    if problems is not None:
        problems.append(message)


def fingerprint(*folders: Path) -> str:
    """Changes when any document is added, removed or edited: used to rebuild the index."""
    digest = hashlib.sha256()
    for folder in folders:
        if folder.exists():
            for path in sorted(folder.rglob("*")):
                if path.suffix.lower() in SUPPORTED and path.is_file():
                    stat = path.stat()
                    digest.update(f"{path.name}:{stat.st_size}:{int(stat.st_mtime)}".encode())
    return digest.hexdigest()[:16]


def _first_heading(text: str) -> str:
    match = re.search(r"^#\s+(.+)$", text, re.MULTILINE)
    return match.group(1).strip() if match else ""


# ----------------------------------------------------------------------------- chunking

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_PLAIN_HEADING = re.compile(r"^(Article \d+[a-z]?|ANNEX [IVX]+|Annex [IVX]+|[BC]\d{1,2}\s*[-–].+|Basic Module.*|Comprehensive Module.*)$")


def _sections(doc: Document) -> list[tuple[str, str]]:
    """Split a document into (heading path, body) pairs."""
    path: list[str] = []
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in doc.text.splitlines():
        md = _MD_HEADING.match(line)
        plain = _PLAIN_HEADING.match(line.strip()) if not md and len(line.strip()) < 90 else None
        if md:
            level = len(md.group(1))
            path = path[: level - 1] + [md.group(2)]
            path = [p for p in path if p]
        elif plain:
            path = [plain.group(1)]
        else:
            sections[-1][1].append(line)
            continue
        # drop the document title itself from the path
        heading = " > ".join(p for p in path if p != doc.title)
        sections.append((heading, []))
    return [(heading, "\n".join(lines).strip()) for heading, lines in sections if "\n".join(lines).strip()]


def _units(text: str, size: int) -> list[str]:
    """Paragraphs and sentences; anything longer than `size` (a table, a list without full stops) is cut at a space."""
    units = []
    for unit in re.split(r"(?<=\n)\n|(?<=[.!?])\s+", text):
        unit = (unit or "").strip()
        while len(unit) > size:
            cut = max(unit.rfind(" ", size // 2, size), unit.rfind("\n", size // 2, size))
            cut = cut if cut > 0 else size
            units.append(unit[:cut].strip())
            unit = unit[cut:].strip()
        if unit:
            units.append(unit)
    return units


def _windows(text: str, size: int, overlap: int) -> list[str]:
    """Cut text into pieces of about `size` characters at paragraph or sentence ends."""
    if len(text) <= size:
        return [text]
    pieces, current = [], ""
    for unit in _units(text, size):
        if current and len(current) + len(unit) + 1 > size:
            pieces.append(current.strip())
            current = current[-overlap:].split(" ", 1)[-1] if overlap else ""
        current = f"{current} {unit}" if current else unit
    if current.strip():
        pieces.append(current.strip())
    return pieces


def chunk_document(doc: Document, size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks = []
    compact, position = (_compact(doc.text), 0) if doc.page_starts else ("", 0)
    for heading, body in _sections(doc):
        for piece in _windows(body, size, overlap):
            page = None
            if doc.page_starts:  # find the piece in the text without whitespace, from where the last one was
                found = compact.find(_compact(piece)[:80], position)
                position = found if found >= 0 else position
                page = bisect_right(doc.page_starts, position)
            chunks.append(Chunk(f"{doc.id}#{len(chunks)}", doc.id, doc.title, heading, piece, doc.source, page=page))
    return chunks
