"""classify_and_retrieve.py

Ejemplo de extremo a extremo que conecta los dos componentes implementados
del repositorio:

    1. feature_extraction/  -> clasifica una imagen (Normal/Anormal) y
       extrae su embedding.
    2. rag/                 -> usa esa clasificación para construir una
       consulta y recuperar los pasajes más relevantes del corpus.

Termina imprimiendo el prompt final (contexto recuperado + pregunta) en el
formato que se pasaría a un LLM. Este script no invoca ningún LLM ni genera
una respuesta en lenguaje natural; esa integración corresponde a
`multimodal/` (ver `multimodal/README.md`).

Uso:
    python classify_and_retrieve.py                  # pesos base ImageNet (sin validez clínica)
    python classify_and_retrieve.py --image ruta.png --backbone resnet34 \
        --finetuned_weights /ruta/a/best_weights/ResNet34_finetune_complete.pth
        # pesos afinados reales, ver feature_extraction/results_3sources/README.md

    # con pesos reales afinados, ejemplo completo:
    python classify_and_retrieve.py --image ruta.png --backbone resnet34 \
        --finetuned_weights ~/ia/visem/sdd-casa-multimodal/results/models/best_weights/ResNet34_finetune_complete.pth

    # recuperador semántico sobre el índice persistido:
    python classify_and_retrieve.py --retriever semantic

Sin `--finetuned_weights`, la clase predicha no tiene validez clínica: ver
`feature_extraction/results_3sources/README.md` para los pesos disponibles
y sus métricas en test.
"""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "feature_extraction"))
sys.path.insert(0, str(REPO_ROOT / "rag"))

from feature_extractor import EmbeddingExtractor
from sample_documents import SAMPLE_DOCUMENTS
from simple_retriever import Document, SimpleRetriever


def make_synthetic_demo_image(path: Path) -> Path:
    """Genera una imagen sintética (ruido) solo para poder ejecutar el
    ejemplo sin depender de tener una imagen real de espermatozoide a mano.
    NO representa nada biológico — sustituir por un recorte real en cuanto
    se tenga acceso al dataset."""
    rng = np.random.RandomState(42)
    img = Image.fromarray((rng.rand(224, 224, 3) * 255).astype("uint8"))
    img.save(path)
    return path


def build_rag_query(predicted_class_name: str) -> str:
    """Construye la consulta al RAG a partir del resultado de clasificación.
    Placeholder simple (concatena la clase con una pregunta fija) — sustituir
    por algo más rico (p. ej. incluir la confianza, o generar la pregunta con
    un LLM) cuando se implemente multimodal/."""
    return (
        f"morfología {predicted_class_name.lower()} del espermatozoide: "
        f"criterios clínicos, causas y significado para selección en FIV/ICSI"
    )


def load_documents_from_jsonl(path: Path) -> list[Document]:
    """Carga documentos (id/text/metadata) desde un JSONL persistido."""
    path = Path(path)
    documents: list[Document] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            documents.append(
                Document(
                    id=obj["id"],
                    text=obj["text"],
                    metadata=obj.get("metadata", {}) or {},
                )
            )
    return documents


def build_retriever(retriever_kind: str, index_path: Path):
    """Construye el recuperador solicitado.

    Devuelve (retriever, used_index, warning). En modo ``semantic`` intenta
    cargar el índice JSONL; si falla, degrada a ``SimpleRetriever`` +
    ``SAMPLE_DOCUMENTS`` y devuelve un aviso.
    """
    kind = (retriever_kind or "simple").lower()
    if kind == "simple":
        retriever = SimpleRetriever()
        retriever.add_documents(list(SAMPLE_DOCUMENTS))
        return retriever, False, None

    # semantic
    try:
        docs = load_documents_from_jsonl(index_path)
    except Exception as exc:  # noqa: BLE001
        msg = (
            f"[aviso] No se pudo cargar el índice semántico '{index_path}': {exc}. "
            "Degradando a SimpleRetriever + SAMPLE_DOCUMENTS."
        )
        retriever = SimpleRetriever()
        retriever.add_documents(list(SAMPLE_DOCUMENTS))
        return retriever, False, msg

    if not docs:
        msg = (
            f"[aviso] El índice semántico '{index_path}' está vacío. "
            "Degradando a SimpleRetriever + SAMPLE_DOCUMENTS."
        )
        retriever = SimpleRetriever()
        retriever.add_documents(list(SAMPLE_DOCUMENTS))
        return retriever, False, msg

    SemanticRetriever = globals().get("SemanticRetriever", None)
    if SemanticRetriever is None:
        try:
            from rag.semantic_retriever import SemanticRetriever
        except Exception:  # noqa: BLE001
            try:
                from semantic_retriever import SemanticRetriever
            except Exception as exc:  # noqa: BLE001
                msg = (
                    f"[aviso] No se pudo importar SemanticRetriever: {exc}. "
                    "Degradando a SimpleRetriever + SAMPLE_DOCUMENTS."
                )
                retriever = SimpleRetriever()
                retriever.add_documents(list(SAMPLE_DOCUMENTS))
                return retriever, False, msg
    globals()["SemanticRetriever"] = SemanticRetriever

    try:
        retriever = SemanticRetriever(
            model_name="BAAI/bge-m3", use_embeddings=True, use_faiss=False
        )
        retriever.add_documents(docs)
    except Exception as exc:  # noqa: BLE001
        msg = (
            f"[aviso] Fallo al construir el recuperador semántico: {exc}. "
            "Degradando a SimpleRetriever + SAMPLE_DOCUMENTS."
        )
        retriever = SimpleRetriever()
        retriever.add_documents(list(SAMPLE_DOCUMENTS))
        return retriever, False, msg

    return retriever, True, None


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Ruta a una imagen real (recorte de espermatozoide). "
        "Si no se da, se genera una imagen sintética de demo.",
    )
    ap.add_argument(
        "--backbone",
        type=str,
        default="resnet34",
        choices=list(EmbeddingExtractor.EMBEDDING_DIMS),
    )
    ap.add_argument(
        "--finetuned_weights",
        type=Path,
        default=None,
        help="Ruta a un .pth afinado del TFM, si ya se ha conseguido (ver README).",
    )
    ap.add_argument("--top_k", type=int, default=3)
    ap.add_argument(
        "--retriever",
        type=str,
        default="simple",
        choices=["simple", "semantic"],
        help="Recuperador a usar: 'simple' (TF-IDF, corpus de juguete) o "
        "'semantic' (embeddings, índice persistido).",
    )
    ap.add_argument(
        "--index_path",
        type=Path,
        default=REPO_ROOT / "rag" / "corpus" / "processed" / "sperm.jsonl",
        help="Ruta al índice JSONL para el recuperador semántico.",
    )
    args = ap.parse_args()

    image_path = args.image
    if image_path is None:
        demo_path = Path(tempfile.gettempdir()) / "casa_mllm_demo_image.png"
        image_path = make_synthetic_demo_image(demo_path)
        print(
            f"[i] No se dio --image: usando imagen sintética de demo en {image_path}\n"
        )

    # --- 1. Clasificación + embedding ---
    print(f"=== 1. Clasificación (backbone={args.backbone}) ===")
    extractor = EmbeddingExtractor(
        backbone=args.backbone,
        finetuned_weights_path=(
            str(args.finetuned_weights) if args.finetuned_weights else None
        ),
    )
    result = extractor.predict_from_path(str(image_path))

    if args.finetuned_weights is None:
        print(
            "Nota: sin --finetuned_weights, usando pesos base de ImageNet. "
            "La clase predicha no tiene validez clínica (ver docstring del módulo).\n"
        )

    print(f"Clase predicha: {result.predicted_class_name}")
    print(
        f"Confianza: {result.confidence:.3f}  (P(Normal)={result.probabilities[0]:.3f}, "
        f"P(Anormal)={result.probabilities[1]:.3f})"
    )
    print(
        f"Embedding: shape {tuple(result.embedding.shape)} (listo para multimodal/)\n"
    )

    # --- 2. Consulta al RAG a partir del resultado ---
    query = build_rag_query(result.predicted_class_name)
    print("=== 2. Consulta al RAG (construida a partir de la clasificación) ===")
    print(f'Query: "{query}"\n')

    retriever, used_index, warning = build_retriever(args.retriever, args.index_path)
    if warning:
        print(warning + "\n")
    if used_index:
        print(f"[i] Recuperador semántico cargado desde {args.index_path}\n")

    retrieved = retriever.query(query, top_k=args.top_k)

    header = (
        f"=== 3. Top-{args.top_k} pasajes recuperados "
        f"({'índice semántico' if used_index else 'corpus de juguete, ver rag/sample_documents.py'}) ==="
    )
    print(header)
    for chunk in retrieved:
        print(
            f"  [{chunk.score:.3f}] ({chunk.document.id}) {chunk.document.text[:100]}..."
        )
    print()

    # --- 3. Prompt final (NO se envía a ningún LLM en este script) ---
    context = "\n\n".join(
        f"[Fuente: {c.document.metadata.get('source', c.document.id)}]\n{c.document.text}"
        for c in retrieved
    )
    prompt = (
        "Eres un sistema de apoyo a la decisión, NO un diagnóstico autónomo. "
        "Usa únicamente el contexto recuperado para responder; si el contexto "
        "no es suficiente, dilo explícitamente.\n\n"
        f"--- CONTEXTO RECUPERADO ---\n{context}\n\n"
        f"--- CLASIFICACIÓN DEL MODELO DE VISIÓN ---\n"
        f"Clase: {result.predicted_class_name} (confianza {result.confidence:.3f})\n\n"
        f"--- PREGUNTA ---\n{query}\n"
    )
    print(
        "=== 4. Prompt final (listo para pasar a un LLM en multimodal/; no se llama a ninguno aquí) ==="
    )
    print(prompt)


if __name__ == "__main__":
    main()

# Alias de compatibilidad para tests/uso programatico.
load_documents = load_documents_from_jsonl
read_documents_jsonl = load_documents_from_jsonl
