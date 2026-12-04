import json
import subprocess
import sys
from pathlib import Path

import pytest

from rag.ingest_documents import (
    Document,
    chunk_section,
    ingest,
    process_file,
    split_into_sections,
)
from rag.simple_retriever import SimpleRetriever


def test_help_runs():
    result = subprocess.run(
        [sys.executable, "rag/ingest_documents.py", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--input_dir" in result.stdout
    assert "--collection" in result.stdout


def test_ingest_text_file_creates_documents(tmp_path):
    src = tmp_path / "doc.txt"
    src.write_text(
        "# Seccion A\n\nParrafo uno sobre morfologia.\n\nParrafo dos.\n\n"
        "# Seccion B\n\nOtro texto con | col1 | col2 |\n| a | b |\n",
        encoding="utf-8",
    )
    docs = ingest(src, collection="demo", chunk_size=10)
    assert len(docs) >= 2
    assert all(isinstance(d, Document) for d in docs)
    sections = {d.metadata["section"] for d in docs}
    assert "Seccion A" in sections or "Seccion B" in sections
    for doc in docs:
        assert doc.metadata["source"] == "doc.txt"
        assert doc.metadata["collection"] == "demo"
        assert "page" in doc.metadata
        assert "chunk_index" in doc.metadata


def test_ingest_directory_and_retriever_compat(tmp_path):
    d = tmp_path / "corpus"
    d.mkdir()
    (d / "a.txt").write_text("Morfologia normal del espermatozoide.", encoding="utf-8")
    (d / "b.md").write_text("## Valores\n\nVCL y VSL son parametros CASA.", encoding="utf-8")
    docs = ingest(d, collection="c", chunk_size=100)
    assert len(docs) == 2
    retriever = SimpleRetriever()
    retriever.add_documents(docs)
    results = retriever.query("morfologia", top_k=2)
    assert results
    assert results[0].document.metadata["source"] in {"a.txt", "b.md"}


def test_split_sections_and_tables():
    text = "INTRO\n\nHola mundo.\n\nRESULTADOS\n\n| x | y |\n| 1 | 2 |\n"
    sections = split_into_sections(text)
    assert len(sections) >= 1
    chunks = chunk_section(text, chunk_size=50)
    assert chunks
    # El bloque con pipes se detecta como tabla.
    assert any("|" in c for c in chunks)


def test_output_file_written(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "x.txt").write_text("Texto simple.", encoding="utf-8")
    out = tmp_path / "out.jsonl"
    docs = ingest(src, collection="c", output=out)
    assert out.exists()
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == len(docs)
    obj = json.loads(lines[0])
    assert set(obj.keys()) == {"id", "text", "metadata"}


def test_pdf_ingestion_if_available(tmp_path):
    pdf = Path("rag/corpus/raw/dmq019.pdf")
    if not pdf.exists():
        pytest.skip("corpus no disponible")
    try:
        import pdfplumber  # noqa: F401
    except Exception:  # noqa: BLE001
        pytest.skip("pdfplumber no disponible")
    docs = ingest(pdf, collection="pdf", chunk_size=50)
    assert docs
    assert any(d.metadata.get("page") == 1 for d in docs)
    assert all(d.metadata["source"] == "dmq019.pdf" for d in docs)


def test_process_file_unknown_extension_returns_empty(tmp_path):
    p = tmp_path / "data.bin"
    p.write_bytes(b"\x00\x01")
    docs = process_file(p, collection="c")
    assert docs == []
