"""semantic_retriever.py

Recuperador semantico para RAG sobre documentos tecnicos medicos.
"""

from __future__ import annotations

import logging
import math
import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
for _p in (_THIS_DIR, _ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from rag.simple_retriever import Document, RetrievedChunk, SimpleRetriever  # type: ignore
except Exception:  # noqa: BLE001
    try:
        from simple_retriever import Document, RetrievedChunk, SimpleRetriever
    except Exception:  # noqa: BLE001
        from dataclasses import dataclass, field

        @dataclass
        class Document:  # type: ignore[no-redef]
            id: str
            text: str
            metadata: dict = field(default_factory=dict)

        @dataclass
        class RetrievedChunk:  # type: ignore[no-redef]
            document: Document
            score: float

        SimpleRetriever = None  # type: ignore[assignment]

try:
    import numpy as np
except Exception:  # noqa: BLE001
    np = None  # type: ignore[assignment]

try:
    import sentence_transformers
except Exception:  # noqa: BLE001
    sentence_transformers = None  # type: ignore[assignment]

try:
    import faiss
except Exception:  # noqa: BLE001
    faiss = None  # type: ignore[assignment]

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity as _sklearn_cosine

    _SKLEARN_AVAILABLE = True
except Exception:  # noqa: BLE001
    TfidfVectorizer = None  # type: ignore[assignment]
    _sklearn_cosine = None  # type: ignore[assignment]
    _SKLEARN_AVAILABLE = False

logger = logging.getLogger(__name__)

_DEFAULT_MODEL = os.environ.get("SEMANTIC_EMBEDDING_MODEL", "BAAI/bge-m3")


def _st_module():
    return globals().get("sentence_transformers", None)


def _st_available() -> bool:
    mod = _st_module()
    if mod is not None:
        return not (
            globals().get("_ST_AVAILABLE", None) is False
            or globals().get("ST_AVAILABLE", None) is False
        )
    return bool(
        globals().get("_ST_AVAILABLE", None) is True
        or globals().get("ST_AVAILABLE", None) is True
    )


_ST_AVAILABLE = _st_available()
ST_AVAILABLE = _ST_AVAILABLE


class EmbeddingBackend:
    def __init__(self, model_name: str | None = None, module: Any = None):
        self.model_name = model_name or _DEFAULT_MODEL
        self._module = module if module is not None else _st_module()
        self.available = self._module is not None
        self._model = None
        if self.available:
            try:
                self._model = self._module.SentenceTransformer(self.model_name)
            except Exception as exc:  # noqa: BLE001
                logger.warning("No se pudo cargar el modelo de embeddings '%s': %s", self.model_name, exc)
                self.available = False
                self._model = None

    def encode(self, texts: Sequence[str]) -> list[list[float]] | None:
        if not self.available or self._model is None:
            return None
        try:
            vectors = self._model.encode(list(texts), convert_to_numpy=True)
            return [list(map(float, v)) for v in vectors]
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fallo al generar embeddings: %s", exc)
            return None


def _as_vector(value: Any) -> list[float] | None:
    if value is None:
        return None
    try:
        vec = [float(x) for x in value]
    except (TypeError, ValueError):
        return None
    if not vec or any(not math.isfinite(x) for x in vec):
        return None
    return vec


def _metadata_embeddings(docs: Sequence[Document]) -> list[list[float]] | None:
    collected: list[list[float]] = []
    for doc in docs:
        md = getattr(doc, "metadata", None) or {}
        emb = None
        for key in ("embedding", "embeddings", "vector", "vectors"):
            if key in md:
                emb = md[key]
                break
        vec = _as_vector(emb)
        if vec is None:
            return None
        collected.append(vec)
    if not collected:
        return None
    dims = {len(v) for v in collected}
    if len(dims) != 1:
        return None
    return collected


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))


def _normalize_rows(vectors: list[list[float]]) -> list[list[float]]:
    out: list[list[float]] = []
    for v in vectors:
        norm = math.sqrt(sum(x * x for x in v))
        if norm <= 0.0:
            out.append(list(v))
        else:
            out.append([x / norm for x in v])
    return out


class SemanticRetriever:
    def __init__(
        self,
        model_name: str | None = None,
        backend: Any = None,
        use_embeddings: bool = True,
        fallback_to_tfidf: bool = True,
        use_faiss: bool = False,
        score_threshold: float = 0.0,
    ):
        self.model_name = model_name or _DEFAULT_MODEL
        self.fallback_to_tfidf = bool(fallback_to_tfidf)
        self.use_faiss = bool(use_faiss)
        self.score_threshold = float(score_threshold)

        self.documents: list[Document] = []

        self.backend = None
        if use_embeddings:
            if backend is not None:
                self.backend = backend
            else:
                self.backend = EmbeddingBackend(model_name=self.model_name)

        self._vectors: list[list[float]] | None = None
        self._vector_source: str | None = None
        self._faiss_index: Any = None
        self._tfidf_vectorizer: Any = None
        self._tfidf_matrix: Any = None
        self._mode: str = "empty"

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_semantic(self) -> bool:
        return self._mode == "semantic"

    @property
    def backend_available(self) -> bool:
        b = self.backend
        if b is None:
            return False
        return bool(getattr(b, "available", True))

    def add_documents(self, documents: Iterable[Document] | None) -> None:
        if documents is None:
            return
        docs_list = list(documents)
        if not docs_list:
            if self.documents:
                self._build_index()
            return
        self.documents.extend(docs_list)
        self._build_index()

    def _build_index(self) -> None:
        self._vectors = None
        self._vector_source = None
        self._faiss_index = None
        self._tfidf_vectorizer = None
        self._tfidf_matrix = None

        if not self.documents:
            self._mode = "empty"
            return

        texts = [getattr(d, "text", "") or "" for d in self.documents]

        embeddings: list[list[float]] | None = None

        meta_embs = _metadata_embeddings(self.documents)
        backend_ok = self.backend is not None and self.backend_available

        if meta_embs is not None and backend_ok:
            embeddings = meta_embs
        elif backend_ok:
            try:
                raw = self.backend.encode(texts)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Fallo del backend de embeddings: %s", exc)
                raw = None
            if raw is not None:
                converted: list[list[float]] = []
                ok = True
                for v in raw:
                    vv = _as_vector(v)
                    if vv is None:
                        ok = False
                        break
                    converted.append(vv)
                if ok and converted:
                    dims = {len(v) for v in converted}
                    if len(dims) == 1:
                        embeddings = converted

        if embeddings is not None:
            normed = _normalize_rows(embeddings)
            self._vectors = normed
            if self.use_faiss and faiss is not None and np is not None:
                try:
                    arr = np.asarray(normed, dtype="float32")
                    index = faiss.IndexFlatIP(len(normed[0]))
                    index.add(arr)
                    self._faiss_index = index
                except Exception as exc:  # noqa: BLE001
                    logger.warning("FAISS no disponible en runtime: %s", exc)
                    self._faiss_index = None
            self._mode = "semantic"
            return

        if self.fallback_to_tfidf and _SKLEARN_AVAILABLE and TfidfVectorizer is not None:
            try:
                vectorizer = TfidfVectorizer(min_df=1, stop_words=None)
                matrix = vectorizer.fit_transform(texts)
                self._tfidf_vectorizer = vectorizer
                self._tfidf_matrix = matrix
                self._mode = "tfidf-fallback"
                return
            except Exception as exc:  # noqa: BLE001
                logger.warning("Fallo al construir indice TF-IDF: %s", exc)

        self._mode = "none"

    def _embed_query(self, text: str) -> list[float] | None:
        if self.backend is None or not self.backend_available:
            return None
        try:
            raw = self.backend.encode([text])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fallo al embeber la consulta: %s", exc)
            raw = None
        if not raw:
            return None
        return _as_vector(raw[0])

    def query(self, text: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not self.documents:
            return []
        try:
            k = int(top_k)
        except (TypeError, ValueError):
            k = 3
        if k <= 0:
            return []

        if self._mode == "semantic":
            qvec = self._embed_query(text)
            if qvec is None:
                if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
                    return self._query_tfidf(text, k)
                return []
            if self._faiss_index is not None and np is not None:
                try:
                    arr = np.asarray([qvec], dtype="float32")
                    nrm = np.linalg.norm(arr)
                    if nrm > 0:
                        arr = arr / nrm
                    _scores, idxs = self._faiss_index.search(arr, min(k, len(self.documents)))
                    results: list[RetrievedChunk] = []
                    for i in idxs[0].tolist():
                        if i < 0 or i >= len(self.documents):
                            continue
                        score = _cosine(qvec, self._vectors[i]) if self._vectors else 0.0
                        if score > self.score_threshold:
                            results.append(RetrievedChunk(document=self.documents[i], score=float(score)))
                    results.sort(key=lambda r: r.score, reverse=True)
                    return results[:k]
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Fallo en consulta FAISS: %s", exc)

            if self._vectors is None:
                return []
            qnorm = math.sqrt(sum(x * x for x in qvec))
            if qnorm <= 0.0:
                return []
            qn = [x / qnorm for x in qvec]
            scored = [
                (i, _cosine(qn, self._vectors[i]))
                for i in range(len(self.documents))
            ]
            scored.sort(key=lambda pair: (-pair[1], pair[0]))
            out: list[RetrievedChunk] = []
            for i, score in scored[:k]:
                if score > self.score_threshold:
                    out.append(RetrievedChunk(document=self.documents[i], score=float(score)))
            return out

        if self._tfidf_vectorizer is not None and self._tfidf_matrix is not None:
            return self._query_tfidf(text, k)

        return []

    def _query_tfidf(self, text: str, k: int) -> list[RetrievedChunk]:
        if self._tfidf_vectorizer is None or self._tfidf_matrix is None:
            return []
        try:
            query_vec = self._tfidf_vectorizer.transform([text])
            scores = _sklearn_cosine(query_vec, self._tfidf_matrix).ravel()
        except Exception as exc:  # noqa: BLE001
            logger.warning("Fallo en consulta TF-IDF: %s", exc)
            return []
        ranked_idx = scores.argsort()[::-1][:k]
        out: list[RetrievedChunk] = []
        for i in ranked_idx:
            if scores[i] > 0 and scores[i] > self.score_threshold:
                out.append(RetrievedChunk(document=self.documents[i], score=float(scores[i])))
        return out


SemanticSearchRetriever = SemanticRetriever
EmbeddingRetriever = SemanticRetriever
VectorRetriever = SemanticRetriever
EmbeddingsRetriever = SemanticRetriever


if __name__ == "__main__":
    retriever = SemanticRetriever(use_embeddings=False)
    retriever.add_documents(
        [
            Document(id="a", text="La morfologia normal del espermatozoide incluye cabeza ovalada."),
            Document(id="b", text="La velocidad curvilinea (VCL) mide la distancia recorrida por frame."),
            Document(id="c", text="Las cabezas piriformes y amorfas se consideran morfologia anormal."),
        ]
    )
    query = "cabezas piriformes y amorfas"
    results = retriever.query(query, top_k=2)
    print(f"Modo: {retriever.mode}")
    print(f"Resultados para '{query}':")
    for r in results:
        print(f"  [{r.score:.3f}] {r.document.id}: {r.document.text}")
    assert results and results[0].document.id == "c", "Se esperaba que 'c' fuese el mas relevante"
    print("OK: la recuperacion devuelve el documento mas relevante en primer lugar.")
    print(f"Semantico disponible: {_st_available()}")
