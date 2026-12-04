import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "classify_and_retrieve.py"


def test_help_exits_zero():
    result = subprocess.run(
        [sys.executable, str(EXAMPLE), "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
    assert "--retriever" in result.stdout
    assert "--index_path" in result.stdout


def test_simple_exits_zero_without_index():
    result = subprocess.run(
        [sys.executable, str(EXAMPLE), "--retriever", "simple"],
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr


def test_load_documents_from_jsonl(tmp_path):
    sys.path.insert(0, str(ROOT / "examples"))
    import classify_and_retrieve as car  # noqa: WPS433

    records = [
        {"id": "a", "text": "hello world", "metadata": {"source": "t"}},
        {"id": "b", "text": "another", "metadata": {}},
    ]
    path = tmp_path / "small.jsonl"
    path.write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    docs = car.load_documents_from_jsonl(path)
    assert len(docs) == 2
    assert docs[0].id == "a"
    assert docs[0].text == "hello world"
    assert docs[0].metadata["source"] == "t"
    assert docs[1].metadata == {}


def test_build_retriever_simple_uses_sample_documents():
    sys.path.insert(0, str(ROOT / "examples"))
    import classify_and_retrieve as car

    retriever, used_index, warning = car.build_retriever("simple", Path("/nope.jsonl"))
    assert used_index is False
    assert warning is None
    assert len(retriever.documents) == 5


def test_build_retriever_semantic_missing_index_degrades(tmp_path):
    sys.path.insert(0, str(ROOT / "examples"))
    import classify_and_retrieve as car

    missing = tmp_path / "does_not_exist.jsonl"
    _retriever, used_index, warning = car.build_retriever("semantic", missing)
    assert used_index is False
    assert warning is not None
    assert "Degradando" in warning


def test_build_retriever_semantic_empty_index_degrades(tmp_path):
    sys.path.insert(0, str(ROOT / "examples"))
    import classify_and_retrieve as car

    empty = tmp_path / "empty.jsonl"
    empty.write_text("", encoding="utf-8")
    _retriever, used_index, warning = car.build_retriever("semantic", empty)
    assert used_index is False
    assert warning is not None
