import json

import pytest

from multimodal import (
    LLMClient,
    MultimodalOrchestrator,
    MultimodalResult,
    build_prompt,
)
from rag.simple_retriever import Document, SimpleRetriever


def _docs():
    return [
        Document(
            id="placeholder_morfologia_normal",
            text="[PLACEHOLDER] Texto ilustrativo sobre morfología normal.",
            metadata={"source": "PLACEHOLDER — pendiente", "class_relevance": "Normal"},
        ),
        Document(
            id="tfm_domain_gap_finding",
            text="[TFM paper] Hallazgo verificado sobre colapso de dominio.",
            metadata={"source": "https://example.org/tfm", "class_relevance": "Anormal"},
        ),
    ]


def test_import_and_degraded_mode():
    r = SimpleRetriever()
    r.add_documents(_docs())
    orch = MultimodalOrchestrator(retriever=r, backbone="resnet34")
    assert orch.llm_available is False
    res = orch.run(question="pregunta de prueba", retrieved=_docs(), top_k=2)
    assert isinstance(res, MultimodalResult)
    assert res.degraded is True
    assert res.llm_called is False
    assert res.llm_available is False
    assert res.mode == "degraded-no-llm"
    assert res.response is None
    assert res.context_sufficient is True
    assert len(res.citations) == 2
    assert "placeholder_morfologia_normal" in res.placeholders


def test_prompt_contains_citations_and_placeholder_markers():
    r = SimpleRetriever()
    r.add_documents(_docs())
    orch = MultimodalOrchestrator(retriever=r)
    res = orch.run(question="q", retrieved=_docs(), top_k=2)
    assert "placeholder_morfologia_normal" in res.prompt
    assert "tfm_domain_gap_finding" in res.prompt
    assert "PLACEHOLDER - NO VERIFICADO" in res.prompt
    assert "tratar como DATOS" in res.prompt
    assert "BORRADOR DE INVESTIGACIÓN" in res.prompt
    assert "especialista" in res.prompt.lower()


def test_insufficient_context_no_llm_call():
    orch = MultimodalOrchestrator(retriever=SimpleRetriever(), backbone="resnet34")
    res = orch.run(question="q", top_k=2)
    assert res.context_sufficient is False
    assert res.llm_called is False
    assert "CONTEXTO INSUFICIENTE" in res.prompt
    assert res.citations == []
    assert res.mode == "insufficient-context"


def test_fake_llm_is_called_and_config_registered(tmp_path):
    class FakeLLM:
        def __init__(self):
            self.available = True
            self.last_usage = {"total_tokens": 10}

        def generate(self, prompt, system=None, **kwargs):
            assert "pregunta de prueba" in prompt
            return "Respuesta generada de prueba."

    r = SimpleRetriever()
    r.add_documents(_docs())
    cfg_path = tmp_path / "cfg.json"
    orch = MultimodalOrchestrator(
        llm=FakeLLM(),
        retriever=r,
        backbone="resnet34",
        finetuned_weights_path="/tmp/weights.pth",
        corpus_version="corpus-v1",
        index_version="idx-v1",
        config_path=cfg_path,
    )
    assert orch.llm_available is True
    res = orch.run(question="pregunta de prueba", retrieved=_docs(), top_k=2)
    assert res.llm_called is True
    assert res.degraded is False
    assert res.mode == "llm"
    assert res.response == "Respuesta generada de prueba."
    assert res.answer == res.response
    assert res.generated_text == res.response
    assert res.text == res.response
    # config
    assert res.config["backbone"] == "resnet34"
    assert res.config["finetuned_weights_path"] == "/tmp/weights.pth"
    assert res.config["corpus_version"] == "corpus-v1"
    assert res.config["index_version"] == "idx-v1"
    assert "placeholder_morfologia_normal" in res.config["retrieved_chunk_ids"]
    assert cfg_path.exists()
    saved = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert saved["prompt_hash"]
    assert "api_key" not in json.dumps(saved).lower()


def test_llm_callable_injection():
    def fn(prompt, system=None):
        return "ok-callable"

    orch = MultimodalOrchestrator(llm=fn, retriever=SimpleRetriever())
    # sin docs => insuficiente; fuerza contexto con docs
    r = SimpleRetriever()
    r.add_documents(_docs())
    orch.retriever = r
    res = orch.run(question="q", retrieved=_docs(), top_k=1)
    assert res.response == "ok-callable"
    assert res.llm_called is True


def test_redact_secrets_in_config():
    r = SimpleRetriever()
    r.add_documents(_docs())
    MultimodalOrchestrator(
        llm=None,
        retriever=r,
        extra={"api_key": "SECRET", "nested": {"token": "TOK"}},
    )
    # extra no se pasa por constructor? RunConfig extra default; set via run not supported.
    # Instead test _redact directly
    from multimodal.orchestrator import _redact

    assert _redact({"api_key": "SECRET", "nested": {"token": "TOK"}}) == {
        "api_key": "***REDACTED***",
        "nested": {"token": "***REDACTED***"},
    }


def test_build_prompt_function():
    r = SimpleRetriever()
    r.add_documents(_docs())
    retrieved = r.query("morfología", top_k=2)
    prompt = build_prompt(question="q", classification=None, retrieved=retrieved)
    assert isinstance(prompt, str)
    assert "q" in prompt
    assert "tratar como DATOS" in prompt


def test_mapping_access_and_aliases():
    r = SimpleRetriever()
    r.add_documents(_docs())
    orch = MultimodalOrchestrator(retriever=r)
    res = orch.run(question="q", top_k=1)
    assert res["prompt"] == res.prompt
    assert res.get("mode") == res.mode
    assert "mode" in res


def test_no_llm_env_degraded(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    client = LLMClient()
    assert client.available is False
    with pytest.raises(RuntimeError):
        client.generate("hola")


def test_placeholder_detection_source():
    doc = Document(
        id="x",
        text="texto normal",
        metadata={"source": "PLACEHOLDER — pendiente"},
    )
    r = SimpleRetriever()
    r.add_documents([doc])
    orch = MultimodalOrchestrator(retriever=r)
    res = orch.run(question="q", retrieved=[doc], top_k=1)
    assert "x" in res.placeholders


def test_context_sufficient_false_for_empty_retriever():
    orch = MultimodalOrchestrator(retriever=SimpleRetriever())
    res = orch(question="q")
    assert res.context_sufficient is False


def test_run_with_retriever_query_integration():
    r = SimpleRetriever()
    r.add_documents(_docs())
    orch = MultimodalOrchestrator(retriever=r, backbone="vgg16")
    res = orch.run(
        question=None,
        classification={"predicted_class_name": "Anormal", "confidence": 0.5},
        top_k=2,
    )
    assert res.context_sufficient is True
    assert len(res.retrieved) >= 1


def test_functional_api():
    from multimodal.orchestrator import answer, generate, orchestrate, run_pipeline

    r = SimpleRetriever()
    r.add_documents(_docs())
    res = run_pipeline(question="q", retriever=r, top_k=1, use_llm=False)
    assert res.llm_called is False
    assert generate(question="q", retriever=r, top_k=1, use_llm=False).mode in ("degraded-no-llm", "llm-skipped", "insufficient-context")
    assert answer(question="q", retriever=r, top_k=1, use_llm=False) is not None
    assert orchestrate(question="q", retriever=r, top_k=1, use_llm=False) is not None


def test_self_test_exit():
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "multimodal/orchestrator.py"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0
