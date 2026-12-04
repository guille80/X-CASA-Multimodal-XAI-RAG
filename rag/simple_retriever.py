"""simple_retriever.py

Recuperador TF-IDF mínimo, funcional, para probar de extremo a extremo el
flujo clasificación -> consulta -> recuperación en
`examples/classify_and_retrieve.py` sin depender de las decisiones de
diseño pendientes en `rag/README.md` (modelo de embeddings, vector store).

Es una base de referencia (baseline TF-IDF). Para recuperación semántica,
ver ``rag/semantic_retriever.py`` (`SemanticRetriever`), que mantiene esta
misma interfaz y usa embeddings cuando la dependencia está disponible.

TF-IDF y similitud coseno no capturan sinónimos ni relaciones semánticas (por ejemplo, no relaciona
"cabeza piriforme" con "morfología anormal de la cabeza" si no comparten
palabras). Para producción, sustituir `SimpleRetriever` por embeddings
semánticos (sentence-transformers o un modelo biomédico) sobre un vector
store persistente (ver `rag/README.md`, sección "Decisiones de diseño
pendientes"). La interfaz (`add_documents` / `query`) está diseñada para
que ese reemplazo no requiera modificar `examples/classify_and_retrieve.py`.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class Document:
    id: str
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    document: Document
    score: float


class SimpleRetriever:
    """Uso:
    retriever = SimpleRetriever()
    retriever.add_documents([Document(id="doc1", text="...", metadata={"source": "..."})])
    results = retriever.query("morfología anormal de la cabeza", top_k=3)
    """

    def __init__(self):
        self.documents: list[Document] = []
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix = None

    def add_documents(self, documents: list[Document]):
        self.documents.extend(documents)
        self._reindex()

    def _reindex(self):
        if not self.documents:
            return
        # min_df=1 porque el corpus de ejemplo es minúsculo; con un corpus
        # real (cientos/miles de chunks) conviene revisar estos parámetros.
        self._vectorizer = TfidfVectorizer(min_df=1, stop_words=None)
        self._doc_matrix = self._vectorizer.fit_transform(
            [d.text for d in self.documents]
        )

    def query(self, text: str, top_k: int = 3) -> list[RetrievedChunk]:
        if not self.documents:
            return []

        if self._vectorizer is None or self._doc_matrix is None:
            raise RuntimeError(
                "El índice TF-IDF no está construido. Llama a _reindex() primero."
            )

        query_vec = self._vectorizer.transform([text])
        scores = cosine_similarity(query_vec, self._doc_matrix).ravel()
        ranked_idx = scores.argsort()[::-1][:top_k]
        return [
            RetrievedChunk(document=self.documents[i], score=float(scores[i]))
            for i in ranked_idx
            if scores[i] > 0
        ]


if __name__ == "__main__":
    # Autovalidación: confirma que indexar + recuperar funciona de extremo a
    # extremo con un corpus de juguete (no el corpus real, ver sample_documents.py).
    retriever = SimpleRetriever()
    retriever.add_documents(
        [
            Document(
                id="a",
                text="La morfología normal del espermatozoide incluye cabeza ovalada.",
            ),
            Document(
                id="b",
                text="La velocidad curvilínea (VCL) mide la distancia recorrida por frame.",
            ),
            Document(
                id="c",
                text="Las cabezas piriformes y amorfas se consideran morfología anormal.",
            ),
        ]
    )
    query = "cabezas piriformes y amorfas"
    results = retriever.query(query, top_k=2)
    print(f"Resultados para '{query}':")
    for r in results:
        print(f"  [{r.score:.3f}] {r.document.id}: {r.document.text}")
    assert (
        results and results[0].document.id == "c"
    ), "Se esperaba que 'c' fuese el más relevante"
    print("OK: la recuperación devuelve el documento más relevante en primer lugar.")
    print(
        "\nNota: con un query menos específico ('criterios de morfología anormal de "
        "la cabeza', que comparte palabras con ambos documentos), TF-IDF puede "
        "rankear el documento equivocado primero. Es una limitación conocida de "
        "este baseline, motivo de sustituirlo por embeddings semánticos antes de "
        "un uso en producción (ver docstring del módulo)."
    )
