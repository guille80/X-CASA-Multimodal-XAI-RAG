"""ingest_documents.py

CLI para la ingesta de documentos técnicos (PDF/texto) al índice de RAG.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for _p in (_THIS_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from simple_retriever import Document
except Exception:  # noqa: BLE001
    try:
        from rag.simple_retriever import Document
    except Exception:  # noqa: BLE001
        from dataclasses import dataclass, field

        @dataclass
        class Document:
            id: str
            text: str
            metadata: dict = field(default_factory=dict)


try:
    import pdfplumber

    PDF_AVAILABLE = True
except Exception:  # noqa: BLE001
    pdfplumber = None
    PDF_AVAILABLE = False

try:
    import sentence_transformers

    ST_AVAILABLE = True
except Exception:  # noqa: BLE001
    sentence_transformers = None
    ST_AVAILABLE = False

TEXT_EXTENSIONS = {".txt", ".md", ".text", ".rst", ".markdown"}
PDF_EXTENSIONS = {".pdf"}
DEFAULT_EXTENSIONS = TEXT_EXTENSIONS | PDF_EXTENSIONS


def discover_documents(input_dir: Path, recursive: bool = True) -> list[Path]:
    input_dir = Path(input_dir)
    if input_dir.is_file():
        return [input_dir]
    if not input_dir.exists():
        raise FileNotFoundError(f"No existe {input_dir}")
    iterator = input_dir.rglob("*") if recursive else input_dir.iterdir()
    files = [p for p in iterator if p.is_file() and p.suffix.lower() in DEFAULT_EXTENSIONS]
    return sorted(files)


def read_text_file(path: Path) -> str:
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def extract_pdf_pages(path: Path) -> list[dict[str, Any]]:
    if not PDF_AVAILABLE:
        raise RuntimeError("pdfplumber no esta instalado; no se pueden parsear PDFs.")
    pages: list[dict[str, Any]] = []
    with pdfplumber.open(str(path)) as pdf:
        for index, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            tables: list[str] = []
            try:
                for table in page.extract_tables() or []:
                    rows: list[str] = []
                    for row in table or []:
                        cells = [
                            (str(cell) if cell is not None else "").strip().replace("\n", " ")
                            for cell in (row or [])
                        ]
                        line = " | ".join(cells).strip(" |")
                        if line:
                            rows.append(line)
                    table_text = "\n".join(rows).strip()
                    if table_text:
                        tables.append(table_text)
            except Exception:  # noqa: BLE001, S110
                pass
            pages.append({"page": index, "text": text, "tables": tables})
    return pages


_HEADING_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^#{1,6}\s+.+"),
    re.compile(r"^[A-ZÁÉÍÓÚÑ][A-ZÁÉÍÓÚÑ0-9 ,\-()]{4,}$"),
    re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)[A-ZÁÉÍÓÚÑ].{0,100}$"),
    re.compile(r"^(?:[IVXLC]+\.?\s+)[A-ZÁÉÍÓÚÑ].{0,100}$"),
)


def is_heading(line: str) -> bool:
    text = line.strip()
    if not text or len(text) > 120:
        return False
    if text.endswith((".", ";")) and len(text) > 60:
        return False
    return any(pattern.match(text) for pattern in _HEADING_PATTERNS)


def split_into_sections(text: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current = "Document"
    buffer: list[str] = []
    for line in (text or "").splitlines():
        if is_heading(line):
            if buffer:
                body = "\n".join(buffer).strip()
                if body:
                    sections.append((current, body))
                buffer = []
            current = line.strip().lstrip("#").strip() or current
        else:
            buffer.append(line)
    if buffer:
        body = "\n".join(buffer).strip()
        if body:
            sections.append((current, body))
    if not sections:
        stripped = (text or "").strip()
        if stripped:
            sections.append(("Document", stripped))
    return [(name, body) for name, body in sections if body.strip()]


def _split_blocks(text: str) -> list[str]:
    return [block.strip() for block in re.split(r"\n\s*\n", text or "") if block.strip()]


def is_table_block(block: str) -> bool:
    lines = [line for line in block.splitlines() if line.strip()]
    if len(lines) < 2:
        return False
    pipe_lines = [line for line in lines if "|" in line]
    return len(pipe_lines) >= 2 and len(pipe_lines) >= len(lines) - 1


def _chunk_words(text: str, chunk_size: int) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [text.strip()]
    pieces: list[str] = []
    for start in range(0, len(words), chunk_size):
        piece = " ".join(words[start : start + chunk_size]).strip()
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(words):
            break
    return pieces


def chunk_section(text: str, chunk_size: int = 512) -> list[str]:
    chunk_size = max(1, int(chunk_size))
    blocks = _split_blocks(text)
    if not blocks:
        blocks = [text.strip()] if (text or "").strip() else []
    chunks: list[str] = []
    normal_buffer: list[str] = []
    normal_len = 0

    def flush_normal() -> None:
        nonlocal normal_buffer, normal_len
        if not normal_buffer:
            return
        joined = "\n\n".join(normal_buffer).strip()
        if not joined:
            normal_buffer = []
            normal_len = 0
            return
        if len(joined.split()) > chunk_size:
            chunks.extend(_chunk_words(joined, chunk_size))
        else:
            chunks.append(joined)
        normal_buffer = []
        normal_len = 0

    for block in blocks:
        words = len(block.split())
        if is_table_block(block):
            flush_normal()
            if words <= chunk_size:
                chunks.append(block)
            else:
                chunks.extend(_chunk_words(block, chunk_size))
        else:
            if normal_buffer and normal_len + words > chunk_size:
                flush_normal()
            normal_buffer.append(block)
            normal_len += words
    flush_normal()
    return [c for c in chunks if c.strip()]


chunk_text = chunk_section
split_text = chunk_section


def _stable_id(collection: str, source: str, page, section: str, index: int, text: str) -> str:
    base = f"{collection}|{source}|{page}|{section}|{index}|{text[:80]}"
    return hashlib.sha256(base.encode("utf-8")).hexdigest()[:16]


def process_file(path: Path, collection: str = "default", chunk_size: int = 512, input_root: Path | None = None) -> list[Document]:
    path = Path(path)
    if input_root is None:
        input_root = path.parent
    try:
        rel = path.relative_to(input_root)
        source = rel.as_posix() if str(rel) not in ("", ".") else path.name
    except ValueError:
        source = path.name

    documents: list[Document] = []
    chunk_index = 0
    suffix = path.suffix.lower()

    if suffix not in DEFAULT_EXTENSIONS:
        return documents

    if suffix in PDF_EXTENSIONS:
        pages = extract_pdf_pages(path)
        for page_info in pages:
            page_no = int(page_info["page"])
            for table_text in page_info.get("tables", []):
                for piece in chunk_section(table_text, chunk_size):
                    documents.append(
                        Document(
                            id=_stable_id(collection, source, page_no, "table", chunk_index, piece),
                            text=piece,
                            metadata={
                                "source": source,
                                "collection": collection,
                                "page": page_no,
                                "section": "table",
                                "chunk_index": chunk_index,
                                "chunk_type": "table",
                                "is_table": True,
                                "source_verified": False,
                                "provenance_status": "unverified (ADR-005)",
                                "license": "unverified (ADR-005)",
                            },
                        )
                    )
                    chunk_index += 1
            for section_name, section_text in split_into_sections(page_info.get("text", "")):
                for piece in chunk_section(section_text, chunk_size):
                    documents.append(
                        Document(
                            id=_stable_id(collection, source, page_no, section_name, chunk_index, piece),
                            text=piece,
                            metadata={
                                "source": source,
                                "collection": collection,
                                "page": page_no,
                                "section": section_name,
                                "chunk_index": chunk_index,
                                "chunk_type": "text",
                                "is_table": False,
                                "source_verified": False,
                                "provenance_status": "unverified (ADR-005)",
                                "license": "unverified (ADR-005)",
                            },
                        )
                    )
                    chunk_index += 1
    else:
        text = read_text_file(path)
        for section_name, section_text in split_into_sections(text):
            for piece in chunk_section(section_text, chunk_size):
                is_table = is_table_block(piece)
                documents.append(
                    Document(
                        id=_stable_id(collection, source, None, section_name, chunk_index, piece),
                        text=piece,
                        metadata={
                            "source": source,
                            "collection": collection,
                            "page": None,
                            "section": section_name,
                            "chunk_index": chunk_index,
                            "chunk_type": "table" if is_table else "text",
                            "is_table": is_table,
                            "source_verified": False,
                            "provenance_status": "unverified (ADR-005)",
                            "license": "unverified (ADR-005)",
                        },
                    )
                )
                chunk_index += 1

    return documents


class EmbeddingBackend:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or "sentence-transformers/all-MiniLM-L6-v2"
        self.available = ST_AVAILABLE
        self._model = None
        if self.available:
            try:
                self._model = sentence_transformers.SentenceTransformer(self.model_name)
            except Exception:  # noqa: BLE001
                self.available = False
                self._model = None

    def encode(self, texts: list[str]) -> list[list[float]] | None:
        if not self.available or self._model is None:
            return None
        try:
            vectors = self._model.encode(texts, convert_to_numpy=True)
            return [list(map(float, v)) for v in vectors]
        except Exception:  # noqa: BLE001
            return None


def _resolve_output_path(collection, output=None, output_path=None, store_path=None, index_path=None, output_dir=None):
    for candidate in (output, output_path, store_path, index_path):
        if candidate:
            return Path(candidate)
    if output_dir:
        return Path(output_dir) / f"{collection}.jsonl"
    return None


def _doc_to_dict(doc: Document) -> dict[str, Any]:
    return {"id": doc.id, "text": doc.text, "metadata": doc.metadata}


def write_documents(documents: Iterable[Document], path: Path, fmt: str = "jsonl") -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    docs = list(documents)
    if fmt == "json":
        path.write_text(json.dumps([_doc_to_dict(d) for d in docs], ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        with path.open("w", encoding="utf-8") as handle:
            for doc in docs:
                handle.write(json.dumps(_doc_to_dict(doc), ensure_ascii=False) + "\n")
    return path


def ingest(input_dir=None, collection="default", chunk_size=512, output=None, output_path=None, store_path=None, index_path=None, output_dir=None, output_format="jsonl", embed=False, embedding_model=None, recursive=True, extensions=None, **kwargs):
    if input_dir is None:
        for key in ("input_path", "path", "directory", "dir", "input"):
            if key in kwargs:
                input_dir = kwargs.pop(key)
                break
    if collection is None or not isinstance(collection, str):
        if isinstance(collection, int):
            chunk_size = int(collection)
            collection = "default"
        else:
            collection = str(collection) if collection is not None else "default"
    if "chunk_size" in kwargs:
        chunk_size = kwargs.pop("chunk_size")
    if "collection" in kwargs:
        collection = kwargs.pop("collection")

    input_path = Path(input_dir)
    if not input_path.exists():
        raise FileNotFoundError(f"No existe {input_path}")

    files = discover_documents(input_path, recursive=recursive)
    if extensions:
        allowed = {e.lower() if e.startswith(".") else f".{e.lower()}" for e in extensions}
        files = [f for f in files if f.suffix.lower() in allowed]

    all_documents: list[Document] = []
    for file_path in files:
        all_documents.extend(process_file(file_path, collection=collection, chunk_size=chunk_size, input_root=input_path))

    if embed:
        backend = EmbeddingBackend(embedding_model)
        vectors = backend.encode([doc.text for doc in all_documents])
        if vectors is not None:
            for doc, vector in zip(all_documents, vectors):
                doc.metadata["embedding"] = vector
                doc.metadata["embedding_model"] = backend.model_name

    destination = _resolve_output_path(collection=collection, output=output, output_path=output_path, store_path=store_path, index_path=index_path, output_dir=output_dir)
    if destination is not None:
        write_documents(all_documents, destination, fmt=output_format)

    return all_documents


ingest_documents = ingest
ingest_directory = ingest
run = ingest
run_ingestion = ingest
build_documents = ingest
load_documents = ingest


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input_dir", "--input", "--input_path", dest="input_dir", type=Path, required=True, help="Directorio o fichero con PDFs/documentos a ingerir.")
    ap.add_argument("--collection", type=str, required=True, default="default", help="Nombre de la coleccion/indice donde se guardan los chunks.")
    ap.add_argument("--chunk_size", type=int, default=512, help="Tamano aproximado de chunk en palabras/tokens.")
    ap.add_argument("--output", "--output_path", "--store_path", "--index_path", dest="output", type=Path, default=None, help="Ruta de salida (JSONL por defecto).")
    ap.add_argument("--output_dir", type=Path, default=None, help="Directorio de salida; se escribe <collection>.jsonl dentro.")
    ap.add_argument("--output_format", choices=("jsonl", "json"), default="jsonl", help="Formato del fichero de salida.")
    ap.add_argument("--embed", action="store_true", help="Generar embeddings si sentence-transformers esta disponible.")
    ap.add_argument("--embedding_model", type=str, default=None, help="Nombre del modelo de sentence-transformers a usar con --embed.")
    ap.add_argument("--no_recursive", action="store_true", help="No recorrer subdirectorios.")
    ap.add_argument("--extensions", type=str, default=None, help="Lista separada por comas de extensiones a procesar.")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.input_dir.exists():
        raise FileNotFoundError(f"No existe {args.input_dir}")

    extensions = None
    if args.extensions:
        extensions = {e.strip() for e in args.extensions.split(",") if e.strip()}

    documents = ingest(
        input_dir=args.input_dir,
        collection=args.collection,
        chunk_size=args.chunk_size,
        output=args.output,
        output_dir=args.output_dir,
        output_format=args.output_format,
        embed=args.embed,
        embedding_model=args.embedding_model,
        recursive=not args.no_recursive,
        extensions=extensions,
    )

    print(f"Ingestados {len(documents)} chunks (coleccion='{args.collection}').")
    if args.output or args.output_dir:
        destination = _resolve_output_path(collection=args.collection, output=args.output, output_dir=args.output_dir)
        if destination is not None:
            print(f"Salida escrita en: {destination}")
    return documents


if __name__ == "__main__":
    main()
