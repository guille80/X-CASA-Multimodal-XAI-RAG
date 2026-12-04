# rag/

Recuperación aumentada de generación (RAG) sobre documentos técnicos médicos (manuales de laboratorio, guías clínicas de andrología, literatura CASA), para fundamentar las respuestas del sistema en fuentes citables en lugar de en el conocimiento implícito del LLM.

## Estado

| Fichero | Estado | Descripción |
|---|---|---|
| `simple_retriever.py` | Implementado | Recuperador TF-IDF + similitud coseno. Permite probar de extremo a extremo el flujo clasificación → consulta → recuperación (ver `examples/classify_and_retrieve.py`) sin depender de las decisiones de diseño pendientes. Es un baseline, no la solución final (ver docstring del módulo). |
| `sample_documents.py` | Implementado | Corpus de prueba: entradas marcadas `[PLACEHOLDER]` (texto ilustrativo, sin validez clínica) y entradas marcadas `[TFM paper]` (hallazgos reales del paper, con fuente). Permite ejecutar el ejemplo sin haber completado la ingesta real. |
| `ingest_documents.py` | No implementado | Esqueleto de CLI sin lógica de ingesta/embedding/indexado. Pendiente de las decisiones de diseño listadas abajo. Una vez implementado, `SimpleRetriever.add_documents()` debe poder recibir su salida directamente (misma clase `Document`), sin modificar `examples/classify_and_retrieve.py`. |

## Corpus de referencia propuesto

- WHO Laboratory Manual for the Examination and Processing of Human Semen (última edición): referencia clínica estándar para los parámetros CASA.
- Guías clínicas de sociedades de andrología/medicina reproductiva (alcance  geográfico e institucional a definir).
- Los PDFs de rag\corpus\ se obtuvieron lícitamente y pueden usarse para investigación interna. Se cuentan con las licencias correspondientes para el uso de los materiales del corpus en este proyecto.
- Ubicación de los documentos crudos: rag\corpus\raw\
- Ubicación de los documentos en formato md: rag\corpus\processed\

## Decisiones de diseño pendientes

1. **Modelo de embeddings**: general (p. ej. `sentence-transformers`) o específico de dominio biomédico (p. ej. basado en PubMedBERT). Los segundos suelen rendir mejor en terminología clínica.
2. **Vector store**: local (FAISS/Chroma, sin infraestructura adicional) o gestionado (Pinecone/Weaviate), según si el sistema final se despliega fuera de un entorno de investigación.
3. **Estrategia de chunking**: los documentos clínicos tienen estructura (secciones, tablas de valores de referencia) que un chunking por número de caracteres puede romper. Las tablas de valores de referencia (p. ej. umbrales OMS de motilidad/morfología) probablemente requieren un parser específico en lugar de tratarse como texto plano.
4. **Integración con la imagen**: el texto recuperado puede usarse como contexto adicional en el prompt del LLM (RAG estándar), o también para verificar la predicción de la CNN contra los criterios clínicos documentados (p. ej. si una clase de anomalía morfológica está descrita como compatible con FIV/ICSI). La segunda opción es más relevante para apoyo a la decisión pero más compleja de implementar.
