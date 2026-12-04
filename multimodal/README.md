# multimodal/

Capa que combina los embeddings de imagen (`feature_extraction/`) con el
contexto textual recuperado (`rag/`) para alimentar a un LLM multimodal.

## Estado

No implementado. Hay dos enfoques posibles, sin decidir:

1. **LLM multimodal preentrenado (vía API u open-weight)**, pasándole la
   imagen directamente junto con el contexto RAG en el prompt. Más rápido
   de prototipar, pero no aprovecha los embeddings específicos de
   morfología de `feature_extraction/`: el LLM procesa la imagen con su
   propio encoder de visión, entrenado en dominios distintos al de
   microscopía de espermatozoides.
2. **Proyección del embedding de `feature_extraction.EmbeddingExtractor`
   al espacio de entrada de un LLM** (enfoque tipo LLaVA: un proyector
   lineal/MLP entrenado para alinear el espacio de embeddings de la CNN con
   el espacio de tokens del LLM). Aprovecha el conocimiento de dominio ya
   presente en los CNN, pero requiere un dataset de pares
   imagen-descripción para entrenar el proyector, que no existe
   actualmente.

Dado el hallazgo de colapso de dominio descrito en `docs/RESEARCH_PLAN.md`,
el enfoque 2 es más prometedor a medio plazo; el enfoque 1 permite validar
antes el resto del pipeline (RAG + XAI).

## Punto de partida disponible

`examples/classify_and_retrieve.py` implementa todo el trabajo previo a
este módulo: clasifica una imagen, construye una consulta a partir del
resultado, recupera contexto del RAG, y genera el prompt final en texto
plano (formato del enfoque 1), sin invocar un LLM. El siguiente paso de
este módulo es enviar ese mismo prompt a un LLM real y obtener una
respuesta generada, antes de evaluar el enfoque 2 (proyector entrenado).

## Pendiente

- Seleccionar el LLM base (open-weight vs. API); condiciona coste, latencia
  y viabilidad de fine-tuning del proyector.
- Si se opta por el enfoque 2: construir o conseguir un dataset de pares
  imagen-descripción para entrenar el proyector.
- Definir el formato del prompt: cómo se intercalan el embedding
  proyectado, el contexto recuperado por RAG y la pregunta del usuario.
