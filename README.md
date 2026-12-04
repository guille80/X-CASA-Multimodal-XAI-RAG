# CASA-Multimodal-XAI-RAG

Prototipo de investigación sin uso clínico rutinario consistente en un sistema multimodal (imagen + texto) de apoyo a la decisión clínica en andrología. Extrae características de imágenes de espermatozoides con los modelos de visión de un TFM previo, las combina con conocimiento recuperado mediante RAG a partir de documentos técnicos médicos, y produce respuestas explicables (XAI) en lugar de una clasificación opaca.

El sistema **no diagnostica**, **no prescribe**, **no sustituye** al especialista y **no ha sido validado clínicamente**. Su salida es un **borrador trazable** que un profesional debe revisar. **El sistema tampoco constituye un dispositivo médico** ni está destinado a uso clínico rutinario; cualquier uso fuera de investigación requiere validación regulatoria independiente. 

La solución se implementará como una aplicación web capaz de procesar distintos tipos de entradas visuales, combinar técnicas de visión por computador, Inteligencia Artificial Explicable (XAI) y Retrieval-Augmented Generation (RAG), y generar informes clínicos interpretables y fundamentados en la evidencia científica disponible.

## Antecedentes

Este repositorio parte del trabajo de [CASA-sperm-morphology-motility](https://github.com/cjferba/CASA-sperm-morphology-motility)
(TFM) y de su [paper derivado](https://github.com/cjferba/CASA-sperm-morphology-motility-paper).
El objetivo cambia respecto al TFM: en lugar de comparar arquitecturas de clasificación, el trabajo aquí consiste en construir el sistema de apoyo a la decisión completo (RAG + capa multimodal + explicabilidad) sobre esa base.

El paper del TFM encontró que los clasificadores de morfología, con ~83% de accuracy en su propio test set, clasifican como "Anormal" entre el 99% y el 100% de los casos al aplicarse sobre vídeo real de otro dominio (VISEM-Tracking), con acuerdo nulo o negativo entre 10 modelos distintos (Fleiss' κ ≈ −0.03). Este resultado es el motivo de que la explicabilidad y
la señalización de incertidumbre sean requisitos de diseño del sistema, no funcionalidades adicionales. El planteamiento completo está en [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md).

## Alcance

Los modelos de visión y los datasets del TFM se usan tal como existen. El reentrenamiento, ampliación o sustitución de los CNN de morfología no forma parte de este proyecto; el trabajo se centra en la capa multimodal (`multimodal/`) y el RAG (`rag/`) construidos sobre ellos. Ver `docs/RESEARCH_PLAN.md`, sección "Alcance", para el detalle y una excepción puntual (ver más abajo, "Pesos entrenados").

## Estructura del repositorio

| Directorio | Estado | Contenido |
|---|---|---|
| [`feature_extraction/`](feature_extraction/) | Implementado | Código heredado del TFM, `feature_extractor.py` (clasificación y extracción de embeddings en un único forward pass), y `results_3sources/` (pesos entrenados, métricas de test). |
| [`xai/`](xai/) | Implementado | `gradcam.py`: Grad-CAM sobre los backbones de `feature_extraction/`. |
| [`rag/`](rag/) | Parcial | `simple_retriever.py` y `sample_documents.py` (recuperación TF-IDF funcional, corpus de prueba). La ingesta de documentos reales (`ingest_documents.py`) no está implementada. |
| [`multimodal/`](multimodal/) | No implementado | Combina embeddings de imagen y contexto RAG para un LLM multimodal. Dos enfoques documentados, sin decidir. |
| [`examples/classify_and_retrieve.py`](examples/classify_and_retrieve.py) | Implementado | Ejemplo de extremo a extremo: clasifica una imagen, construye una consulta a partir del resultado, recupera contexto del RAG y genera el prompt final (sin invocar un LLM). |
| [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md) | — | Planteamiento del problema, arquitectura propuesta y tareas pendientes. |

## Pesos entrenados

Los `.pth` originales del TFM no están disponibles (sin acceso al clúster HPC donde se entrenaron). Como excepción puntual al alcance descrito arriba, se reentrenó el mismo código sobre 3 de los 4 datasets originales (HuSHeM, SMIDS, MHSMA; SCIAN-MorphoSpermGS queda fuera por no tener descarga pública) en un servidor con GPU. Mejor modelo: `ResNet34_finetune_complete`, accuracy 80.2% / AUC 0.891 en test (n=756).
Detalle completo, matrices de confusión y ubicación de los ficheros de pesos (no versionados en este repositorio, 3.7GB) en
[`feature_extraction/results_3sources/README.md`](feature_extraction/results_3sources/README.md).

## Clasificación de datos

El sistema procesa exclusivamente datos de investigación anonimizados procedentes de datasets con licencia de uso válida. No se recopilan, almacenan ni tratan datos personales identificables ni información clínica nominal. El corpus documental utilizado por el sistema RAG ha sido obtenido de forma lícita y conforme a las condiciones de uso de sus fuentes. Los resultados generados tienen fines exclusivamente de investigación y no constituyen diagnósticos médicos ni recomendaciones clínicas. El repositorio no contiene datos personales reales ni secretos; solo documentos técnicos públicos.

## Instalación

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Las dependencias de `rag/` y `multimodal/` están comentadas en `requirements.txt`: la elección de motor RAG, vector store y modelo base de LLM es una decisión de diseño pendiente (ver el README de cada directorio).

## Tareas pendientes

- Decidir modelo de embeddings, vector store y estrategia de chunking para `rag/ingest_documents.py` (ver `rag/README.md`).
- Seleccionar el LLM base y el enfoque de integración multimodal (ver `multimodal/README.md`).
- Obtener el dataset SCIAN-MorphoSpermGS (petición al laboratorio SCIAN, Universidad de Chile) o justificar su exclusión permanente.
- Validación experta de las etiquetas de morfología sobre VISEM-Tracking (pendiente desde el repositorio del TFM; ver `Expert_Validation_Sample.py` en el repo padre).
- Diseñar la señal de fuera-de-dominio y su integración con la capa de explicabilidad (ver `xai/README.md`).
- Definir el protocolo de evaluación de las explicaciones generadas (no solo de las predicciones).

Lista con más contexto por tarea en [`docs/RESEARCH_PLAN.md`](docs/RESEARCH_PLAN.md), sección "Tareas pendientes".

## Repositorios relacionados

- [CASA-sperm-morphology-motility](https://github.com/cjferba/CASA-sperm-morphology-motility) — repositorio del TFM (código, datasets, resultados).
- [CASA-sperm-morphology-motility-paper](https://github.com/cjferba/CASA-sperm-morphology-motility-paper) — manuscrito LaTeX (elsarticle) del paper derivado del TFM.
