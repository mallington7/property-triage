"""Text extraction: PDF / DOCX / Markdown / plain text -> normalised Markdown.

The output is always the same shape, whatever the input format:

    title, publisher, source_url (when the file says), page_count, and
    sections = [(heading, text), ...]  ->  rendered as "## heading\\n text" Markdown

Headings are what the chunker splits on, so each format finds them its own way:
- Markdown: "## " lines (front matter "--- title: ... ---" gives title/publisher/source_url);
- DOCX: paragraphs with a Heading style (Heading 1 = title if there is no core title);
- PDF: lines set in a larger font than the body text (pypdf's text visitor gives font sizes).

Uploaded files are untrusted: size, page and text limits are enforced, DOCX files are checked for
zip bombs before parsing, and the file type is taken from its first bytes, not only its name.
OCR is out of scope: a PDF without a text layer fails with a clear message.
"""
import io
import re
import zipfile
from collections import Counter
from dataclasses import dataclass, field

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_PAGES = 300
MAX_TEXT_CHARS = 400_000
MAX_DOCX_UNZIPPED = 60 * 1024 * 1024
FORMATS = {".pdf": "pdf", ".docx": "docx", ".md": "md", ".markdown": "md", ".txt": "txt"}
CONTENT_TYPES = {"pdf": "application/pdf", "md": "text/markdown", "txt": "text/plain",
                 "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"}


class ExtractError(Exception):
    """The file cannot be turned into text; the message is shown to the user."""


@dataclass
class Extracted:
    format: str
    title: str = ""
    publisher: str = ""
    source_url: str = ""
    page_count: int | None = None
    sections: list = field(default_factory=list)      # [(heading, text)]

    def markdown(self):
        front = "\n".join(f"{k}: {v}" for k, v in
                          (("title", self.title), ("publisher", self.publisher), ("source_url", self.source_url)) if v)
        body = "\n\n".join(f"## {h}\n{t}" if h else t for h, t in self.sections)
        return (f"---\n{front}\n---\n" if front else "") + body + "\n"

    @property
    def text_chars(self):
        return sum(len(h) + len(t) for h, t in self.sections)


def detect_format(filename, data):
    ext = ("." + filename.rsplit(".", 1)[-1].lower()) if "." in filename else ""
    fmt = FORMATS.get(ext)
    if not fmt:
        raise ExtractError(f"Unsupported file type '{ext or filename}'. Upload a PDF, DOCX, Markdown or text file.")
    if fmt == "pdf" and not data.startswith(b"%PDF"):
        raise ExtractError("This file is named .pdf but is not a PDF.")
    if fmt == "docx" and not data.startswith(b"PK"):
        raise ExtractError("This file is named .docx but is not a Word document.")
    if fmt in ("md", "txt") and b"\x00" in data[:4096]:
        raise ExtractError("This text file contains binary data.")
    return fmt


def extract(filename, data):
    if not data:
        raise ExtractError("The file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise ExtractError(f"The file is larger than {MAX_FILE_BYTES // (1024 * 1024)} MB.")
    fmt = detect_format(filename, data)
    doc = {"pdf": _pdf, "docx": _docx, "md": _markdown, "txt": _markdown}[fmt](data)
    doc.format = fmt
    doc.sections = [(_clean(h), _clean(t)) for h, t in doc.sections if _clean(t) or _clean(h)]
    doc.sections = [(h, t) for h, t in doc.sections if t]           # a heading with no text is not a chunk
    if not doc.sections:
        raise ExtractError("No text could be extracted. Scanned PDFs need OCR, which is not supported.")
    if doc.text_chars > MAX_TEXT_CHARS:
        raise ExtractError(f"The document has more than {MAX_TEXT_CHARS:,} characters of text.")
    doc.title = _clean(doc.title)[:200]
    return doc


def _clean(text):
    return " ".join((text or "").replace("­", "").split())


# --------------------------------------------------------------------------
# Markdown / text
# --------------------------------------------------------------------------
def _markdown(data):
    try:
        raw = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        raw = data.decode("cp1252", errors="replace")
    raw = raw.replace("\r\n", "\n")
    doc = Extracted(format="md")
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if m:
        raw = m.group(2)
        for line in m.group(1).splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in ("title", "publisher", "source_url"):
                setattr(doc, key.strip(), value.strip())
    heading, buf = "", []
    for line in raw.split("\n"):
        h1 = re.match(r"^# +(.+)$", line)
        h = re.match(r"^#{2,6} +(.+)$", line)
        if h1 and not doc.title:
            doc.title = h1.group(1)
        elif h or h1:
            doc.sections.append((heading, " ".join(buf)))
            heading, buf = (h or h1).group(1).strip(), []
        else:
            buf.append(line)
    doc.sections.append((heading, " ".join(buf)))
    return doc


# --------------------------------------------------------------------------
# DOCX
# --------------------------------------------------------------------------
def _docx(data):
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            if sum(i.file_size for i in zf.infolist()) > MAX_DOCX_UNZIPPED:
                raise ExtractError("The Word document expands to too much data.")
        import docx
        d = docx.Document(io.BytesIO(data))
    except ExtractError:
        raise
    except Exception as exc:  # noqa: BLE001 - corrupt or password-protected files
        raise ExtractError("The Word document could not be read (corrupt or password-protected?).") from exc
    doc = Extracted(format="docx", title=d.core_properties.title or "")
    props = d.core_properties
    doc.publisher = props.author or ""
    if (props.comments or "").startswith("http"):
        doc.source_url = props.comments.strip()
    heading, buf = "", []
    for block in _docx_blocks(d):
        kind, text = block
        if kind == "h1" and not doc.title:
            doc.title = text
        elif kind in ("h1", "h"):
            doc.sections.append((heading, " ".join(buf)))
            heading, buf = text, []
        elif text:
            buf.append(text)
    doc.sections.append((heading, " ".join(buf)))
    return doc


def _docx_blocks(d):
    """Paragraphs and tables in document order: ("h1"|"h"|"p", text)."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            p = Paragraph(child, d)
            style = (p.style.name if p.style is not None else "") or ""
            text = p.text.strip()
            if not text:
                continue
            if style == "Title" or style == "Heading 1":
                yield "h1", text
            elif style.startswith("Heading"):
                yield "h", text
            else:
                yield "p", text
        elif tag == "tbl":
            for row in Table(child, d).rows:
                cells = [c.text.strip() for c in row.cells]
                if any(cells):
                    yield "p", " | ".join(dict.fromkeys(cells)) + "."


# --------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------
def _pdf(data):
    try:
        from pypdf import PdfReader
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception as exc:  # noqa: BLE001
                raise ExtractError("The PDF is password-protected.") from exc
        pages = reader.pages
        if len(pages) > MAX_PAGES:
            raise ExtractError(f"The PDF has more than {MAX_PAGES} pages.")
        info = reader.metadata or {}
    except ExtractError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ExtractError("The PDF could not be read (corrupt file?).") from exc

    lines = []   # (text, font size)
    for page in pages:
        cur = {"text": "", "sizes": Counter()}

        def visit(text, cm, tm, font, size, cur=cur):
            # pypdf reports the size in text space; scale by the text matrix to get the rendered size.
            eff = round(abs(size * (tm[0] if tm and tm[0] else 1)), 1)
            for i, piece in enumerate(text.split("\n")):
                if i > 0:
                    lines.append((cur["text"], cur["sizes"].most_common(1)[0][0] if cur["sizes"] else 0))
                    cur["text"], cur["sizes"] = "", Counter()
                if piece.strip():
                    cur["text"] += piece
                    cur["sizes"][eff] += len(piece)

        try:
            page.extract_text(visitor_text=visit)
        except Exception as exc:  # noqa: BLE001
            raise ExtractError("Text could not be extracted from the PDF.") from exc
        lines.append((cur["text"], cur["sizes"].most_common(1)[0][0] if cur["sizes"] else 0))

    lines = [(t.strip(), s) for t, s in lines if t.strip()]
    doc = Extracted(format="pdf", title=str(info.get("/Title") or ""), page_count=len(pages),
                    publisher=str(info.get("/Author") or ""))
    subject = str(info.get("/Subject") or "")
    if subject.startswith("http"):
        doc.source_url = subject
    if not lines:
        return doc
    body = Counter()
    for t, s in lines:
        body[s] += len(t)
    body_size = body.most_common(1)[0][0]
    largest = max(s for _, s in lines)
    heading, buf = "", []
    for t, s in lines:
        if s >= body_size * 1.15 and len(t) <= 150:
            if s == largest and largest > body_size * 1.4 and not doc.title and not buf and not heading:
                doc.title = t                       # biggest text at the very top = document title
                continue
            if s == largest and largest > body_size * 1.4 and t == doc.title:
                continue
            doc.sections.append((heading, " ".join(buf)))
            heading, buf = t, []
        else:
            buf.append(t)
    doc.sections.append((heading, " ".join(buf)))
    # Words hyphenated across line breaks are left as they are: rejoining would break "cloth- or rubber".
    return doc
