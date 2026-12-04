from rag.semantic_retriever import (
    Document as SemDocument,
)
from rag.semantic_retriever import (
    RetrievedChunk,
    SemanticRetriever,
)
from rag.simple_retriever import Document, SimpleRetriever


def test_same_document_class():
    assert SemDocument is Document


def test_empty_query_returns_empty():
    r = SemanticRetriever(use_embeddings=False)
    assert r.query("algo") == []
    r.add_documents([])
    assert r.query("algo") == []


def test_fallback_ordering_matches_simple():
    docs = [
        Document(id="a", text="La morfologia normal del espermatozoide incluye cabeza ovalada."),
        Document(id="b", text="La velocidad curvilinea (VCL) mide la distancia recorrida por frame."),
        Document(id="c", text="Las cabezas piriformes y amorfas se consideran morfologia anormal."),
    ]
    r = SemanticRetriever(use_embeddings=False)
    r.add_documents(docs)
    res = r.query("cabezas piriformes y amorfas", top_k=2)
    assert res
    assert res[0].document.id == "c"
    assert all(isinstance(x, RetrievedChunk) for x in res)


def test_top_k_and_no_matches():
    docs = [Document(id="a", text="morfologia normal")]
    r = SemanticRetriever(use_embeddings=False)
    r.add_documents(docs)
    assert r.query("zzzzzz", top_k=5) == []
    assert r.query("morfologia", top_k=0) == []


def test_degraded_mode_without_sentence_transformers(monkeypatch):
    import rag.semantic_retriever as sr

    monkeypatch.setattr(sr, "sentence_transformers", None)
    r = sr.SemanticRetriever()
    assert r.backend is None or not r.backend_available
    assert r.mode in ("tfidf-fallback", "none", "empty")
    assert r.is_semantic is False


def test_semantic_with_fake_backend():
    class FakeBackend:
        available = True

        def encode(self, texts):
            out = []
            for t in texts:
                if "piriforme" in t.lower() or "consulta" in t.lower():
                    out.append([1.0, 0.0])
                else:
                    out.append([0.0, 1.0])
            return out

    docs = [
        Document(id="rel", text="cabezas piriformes amorfas"),
        Document(id="irr", text="velocidad curvilinea VCL"),
    ]
    r = SemanticRetriever(backend=FakeBackend())
    r.add_documents(docs)
    assert r.is_semantic is True
    res = r.query("consulta sobre piriformes", top_k=2)
    assert res
    assert res[0].document.id == "rel"


def test_metadata_embeddings_used_with_backend():
    class FakeBackend:
        available = True

        def encode(self, texts):
            return [[1.0, 0.0] for _ in texts]

    docs = [
        Document(id="rel", text="texto a", metadata={"embedding": [1.0, 0.0]}),
        Document(id="irr", text="texto b", metadata={"embedding": [0.0, 1.0]}),
    ]
    r = SemanticRetriever(backend=FakeBackend())
    r.add_documents(docs)
    assert r.is_semantic is True
    res = r.query("consulta", top_k=2)
    assert res and res[0].document.id == "rel"


def test_add_documents_none_is_noop():
    r = SemanticRetriever(use_embeddings=False)
    docs = [Document(id="a", text="morfologia normal")]
    r.add_documents(docs)
    before = len(r.documents)
    r.add_documents(None)
    assert len(r.documents) == before


def test_compatibility_simple_retriever_api():
    assert hasattr(SimpleRetriever, "add_documents")
    assert hasattr(SimpleRetriever, "query")
    r = SemanticRetriever(use_embeddings=False)
    assert callable(r.add_documents)
    assert callable(r.query)
