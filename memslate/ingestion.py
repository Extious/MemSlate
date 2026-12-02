"""Multi-modal document extractors (PDF via pypdf, HTML/URL reader) and AST-aware code chunker."""

from __future__ import annotations

import ast
import io
import re
from html.parser import HTMLParser
from typing import Any

try:
    from pypdf import PdfReader  # type: ignore[import-untyped]

    HAS_PYPDF = True
except ImportError:  # pragma: no cover
    PdfReader = None
    HAS_PYPDF = False

try:
    import httpx

    HAS_HTTPX = True
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]
    HAS_HTTPX = False


CODE_EXTENSIONS = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".cpp": "cpp",
    ".c": "c",
}

_DECL_BOUNDARY_RE = re.compile(
    r"^(?:export\s+)?(?:async\s+)?(?:function|class|interface|type|struct|enum|impl|fn|func|pub\s+fn|pub\s+struct)\s+[A-Za-z_][A-Za-z0-9_]*",
    re.MULTILINE,
)


class _CleanHTMLToMarkdownParser(HTMLParser):
    """Converts HTML documents into clean structured Markdown while stripping scripts/styles/nav."""

    _SKIP_TAGS = {"script", "style", "noscript", "svg", "nav", "footer", "iframe"}

    def __init__(self) -> None:
        super().__init__()
        self._skip_depth = 0
        self._chunks: list[str] = []
        self._href_stack: list[str | None] = []
        self._link_text_stack: list[list[str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            level = int(t[1])
            self._chunks.append(f"\n\n{'#' * level} ")
        elif t in ("p", "div", "section", "article", "blockquote", "tr"):
            self._chunks.append("\n\n")
        elif t == "br":
            self._chunks.append("\n")
        elif t == "li":
            self._chunks.append("\n- ")
        elif t == "pre":
            self._chunks.append("\n```\n")
        elif t == "a":
            href = dict(attrs).get("href")
            self._href_stack.append(href)
            self._link_text_stack.append([])

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._skip_depth > 0:
            return
        if t == "pre":
            self._chunks.append("\n```\n")
        elif t == "a" and self._href_stack:
            href = self._href_stack.pop()
            ltxt = "".join(self._link_text_stack.pop()).strip()
            if ltxt and href and href.startswith(("http://", "https://")):
                self._chunks.append(f"[{ltxt}]({href})")
            elif ltxt:
                self._chunks.append(ltxt)

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._link_text_stack:
            self._link_text_stack[-1].append(data)
        else:
            self._chunks.append(data)

    def get_markdown(self) -> str:
        raw = "".join(self._chunks)
        raw = re.sub(r"[ \t]+", " ", raw)
        raw = re.sub(r"\n{3,}", "\n\n", raw)
        return raw.strip()


def html_to_markdown(html_text: str) -> str:
    parser = _CleanHTMLToMarkdownParser()
    parser.feed(html_text or "")
    return parser.get_markdown()


def extract_pdf_bytes(raw_bytes: bytes) -> tuple[str, dict[str, Any]]:
    """Extract text and document metadata from raw PDF bytes using `pypdf`."""
    if not HAS_PYPDF:
        raise RuntimeError("pypdf is required for binary PDF extraction (`pip install pypdf`)")
    reader = PdfReader(io.BytesIO(raw_bytes))
    pages_text: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        txt = (page.extract_text() or "").strip()
        if txt:
            pages_text.append(f"[Page {idx}]\n{txt}")

    meta: dict[str, Any] = {"pageCount": len(reader.pages)}
    if reader.metadata:
        if getattr(reader.metadata, "title", None):
            meta["title"] = str(reader.metadata.title)
        if getattr(reader.metadata, "author", None):
            meta["author"] = str(reader.metadata.author)
    return "\n\n".join(pages_text), meta


def fetch_url_as_markdown(url: str, timeout: float = 20.0) -> tuple[str, dict[str, Any]]:
    """Fetch a public HTTP/HTTPS document or webpage and extract clean Markdown or PDF text."""
    if not HAS_HTTPX:
        raise RuntimeError("httpx is required for URL ingestion")
    with httpx.Client(timeout=timeout, follow_redirects=True) as client:
        resp = client.get(url)
        resp.raise_for_status()
        ctype = resp.headers.get("content-type", "").lower()
        if "application/pdf" in ctype or url.lower().endswith(".pdf"):
            txt, meta = extract_pdf_bytes(resp.content)
            meta["sourceUrl"] = str(resp.url)
            return txt, meta
        if "text/html" in ctype or "<html" in resp.text[:500].lower():
            md = html_to_markdown(resp.text)
            return md, {"sourceUrl": str(resp.url), "mimeType": "text/html"}
        return resp.text, {"sourceUrl": str(resp.url), "mimeType": ctype or "text/plain"}


def extract_file_payload(
    raw_bytes: bytes,
    file_name: str | None = None,
    mime_type: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Route uploaded binary/text files to PDF, HTML, or UTF-8 code/text extractors."""
    fname = (file_name or "").lower()
    mtype = (mime_type or "").lower()

    if "application/pdf" in mtype or fname.endswith(".pdf") or raw_bytes.startswith(b"%PDF-"):
        return extract_pdf_bytes(raw_bytes)

    text = raw_bytes.decode("utf-8", errors="replace")
    if "text/html" in mtype or fname.endswith((".html", ".htm")):
        return html_to_markdown(text), {"extractedFrom": "html"}

    for ext, lang in CODE_EXTENSIONS.items():
        if fname.endswith(ext):
            return text, {"language": lang, "isCode": True}

    return text, {}


def chunk_python_ast(source: str, chunk_size: int = 1200) -> list[str]:
    """
    AST-aware Python code chunker: keeps classes, methods, and functions intact with
    module-level import context rather than slicing mid-statement.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return chunk_prose_or_markdown(source, chunk_size=chunk_size, chunk_overlap=120)

    lines = source.splitlines()
    imports_header: list[str] = []
    symbol_blocks: list[str] = []

    for node in tree.body:
        start = getattr(node, "lineno", 1) - 1
        end = getattr(node, "end_lineno", start + 1)
        snippet = "\n".join(lines[start:end]).strip()
        if not snippet:
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imports_header.append(snippet)
        elif isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            # If a class is huge, split per method while preserving the `class Name:` signature
            if isinstance(node, ast.ClassDef) and len(snippet) > chunk_size * 1.5:
                cls_head_end = node.body[0].lineno - 1 if node.body else start + 1
                cls_signature = "\n".join(lines[start:cls_head_end]).strip()
                for item in node.body:
                    m_start = getattr(item, "lineno", cls_head_end + 1) - 1
                    m_end = getattr(item, "end_lineno", m_start + 1)
                    method_src = "\n".join(lines[m_start:m_end]).rstrip()
                    if method_src:
                        symbol_blocks.append(f"{cls_signature}\n{method_src}")
            else:
                symbol_blocks.append(snippet)
        else:
            symbol_blocks.append(snippet)

    header_prefix = ("\n".join(imports_header[:15]) + "\n\n") if imports_header else ""
    chunks: list[str] = []
    current = ""

    for blk in symbol_blocks:
        candidate = f"{current}\n\n{blk}".strip() if current else f"{header_prefix}{blk}".strip()
        if len(candidate) <= chunk_size or not current:
            current = candidate
        else:
            chunks.append(current)
            current = f"{header_prefix}{blk}".strip()

    if current:
        chunks.append(current)
    return chunks if chunks else ([source.strip()] if source.strip() else [])


def chunk_polyglot_code(source: str, chunk_size: int = 1200) -> list[str]:
    """Symbol-boundary chunker for TypeScript, JavaScript, Go, Rust, Java, and C++."""
    matches = list(_DECL_BOUNDARY_RE.finditer(source))
    if not matches:
        return chunk_prose_or_markdown(source, chunk_size=chunk_size, chunk_overlap=120)

    preamble = source[: matches[0].start()].strip()
    header = (preamble[:400] + "\n\n") if preamble else ""
    blocks: list[str] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(source)
        seg = source[start:end].strip()
        if seg:
            blocks.append(seg)

    chunks: list[str] = []
    current = ""
    for blk in blocks:
        cand = f"{current}\n\n{blk}".strip() if current else f"{header}{blk}".strip()
        if len(cand) <= chunk_size or not current:
            current = cand
        else:
            chunks.append(current)
            current = f"{header}{blk}".strip()
    if current:
        chunks.append(current)
    return chunks


def chunk_prose_or_markdown(text: str, chunk_size: int = 800, chunk_overlap: int = 120) -> list[str]:
    """Heading-aware Markdown & prose chunker."""
    cleaned = (text or "").strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Split on Markdown headings or double-newline paragraph boundaries
    sections = [s.strip() for s in re.split(r"\n(?=#{1,4}\s)|\n\s*\n", cleaned) if s.strip()]
    chunks: list[str] = []
    current = ""
    active_heading = ""

    for sec in sections:
        if sec.startswith("#"):
            first_line = sec.splitlines()[0].strip()
            if len(first_line) <= 120:
                active_heading = first_line

        if len(sec) > chunk_size:
            if current:
                chunks.append(current)
                current = ""
            step = max(1, chunk_size - chunk_overlap)
            for start in range(0, len(sec), step):
                piece = sec[start : start + chunk_size].strip()
                if piece:
                    if active_heading and not piece.startswith("#"):
                        piece = f"{active_heading}\n{piece}"
                    chunks.append(piece)
                if start + chunk_size >= len(sec):
                    break
        elif not current:
            current = sec
        elif len(current) + 2 + len(sec) <= chunk_size:
            current = f"{current}\n\n{sec}"
        else:
            chunks.append(current)
            tail = current[-chunk_overlap:] if chunk_overlap > 0 else ""
            prefix = f"{active_heading}\n" if (active_heading and not sec.startswith("#")) else ""
            current = f"{prefix}{tail}\n\n{sec}".strip() if tail else f"{prefix}{sec}".strip()

    if current:
        chunks.append(current)
    return chunks


def smart_chunk_document(
    content: str,
    file_name: str | None = None,
    mime_type: str | None = None,
    chunk_size: int = 800,
    chunk_overlap: int = 120,
) -> list[str]:
    """Dispatch document text to Python AST, polyglot code, or Markdown heading-aware chunking."""
    fname = (file_name or "").lower()
    mtype = (mime_type or "").lower()

    if fname.endswith(".py") or "python" in mtype:
        return chunk_python_ast(content, chunk_size=max(chunk_size, 1000))

    if any(fname.endswith(ext) for ext in CODE_EXTENSIONS if ext != ".py"):
        return chunk_polyglot_code(content, chunk_size=max(chunk_size, 1000))

    # Auto-detect unmarked Python source blocks
    stripped = (content or "").lstrip()
    if stripped.startswith(("def ", "class ", "async def ", "from ", "import ")) and ":\n" in stripped:
        return chunk_python_ast(content, chunk_size=max(chunk_size, 1000))

    return chunk_prose_or_markdown(content, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
