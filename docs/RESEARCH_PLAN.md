# Plan de investigación: LLM multimodal, RAG y XAI para apoyo a la decisión en andrología

Documento de planteamiento del proyecto. No es una especificación cerrada;
está sujeto a revisión con el director de tesis.

## 1. Antecedentes

El repositorio [CASA-sperm-morphology-motility](https://github.com/cjferba/CASA-sperm-morphology-motility)
(TFM previo) entrenó y comparó 10 configuraciones de CNN para clasificar
morfología de espermatozoides (Normal/Anormal) sobre 4 datasets públicos
combinados, junto con un módulo de motilidad basado en YOLOv8 y parámetros
cinemáticos CASA. El [paper](https://github.com/cjferba/CASA-sperm-morphology-motility-paper)
derivado de ese trabajo reporta el siguiente resultado, central para el
planteamiento de este proyecto:

> Los clasificadores con mejor rendimiento en su propio test set (82.9%
> accuracy, AUC 0.899) clasifican como "Anormal" entre el 99% y el 100% de
> los casos al aplicarse sobre vídeo real de otro dominio (VISEM-Tracking),
> con acuerdo nulo o negativo entre los 10 modelos (Fleiss' κ ≈ −0.03).

Un sistema de apoyo a la decisión clínica construido sobre estos modelos no
puede tratar sus salidas como verdad de facto. Requiere (a) explicabilidad
que permita verificar el razonamiento y (b) una señal de cuándo la entrada
se aleja del dominio de entrenamiento. Estos dos puntos son requisitos de
diseño del proyecto, no extensiones opcionales.

## 2. Alcance

El reentrenamiento, ampliación o sustitución de los CNN de morfología del
TFM no forma parte de este proyecto. Los modelos y los datos se usan tal
como existen; el trabajo se centra en la capa multimodal (`multimodal/`) y
el RAG (`rag/`) construidos sobre ellos.

Excepción registrada: los pesos `.pth` originales del TFM no estaban
disponibles (sin acceso al clúster HPC donde se entrenaron), por lo que se
reentrenó el mismo código sobre 3 de los 4 datasets originales en un
servidor distinto, como paso necesario para disponer de un punto de
partida. Ver `feature_extraction/results_3sources/README.md`. Esta
excepción no cambia el alcance del proyecto: el reentrenamiento de los CNN
de morfología sigue sin ser trabajo de esta tesis.

Entrenar componentes nuevos que no existían antes (por ejemplo, el
proyector multimodal descrito en la fase 2 más abajo) no está incluido en
esta exclusión: ese entrenamiento es sobre una pieza nueva del sistema, no
sobre los CNN de morfología ya entrenados.

## 3. Objetivo

Sistema multimodal de apoyo a la decisión (no diagnóstico autónomo) que:

1. Extrae características de imagen de espermatozoides usando los modelos
   de visión existentes, sin modificarlos (`feature_extraction/`).
2. Combina esas características con conocimiento textual recuperado de
   documentos técnicos médicos (manual de laboratorio de la OMS, guías
   clínicas de andrología, literatura recopilada en
   `references.bib` del paper del TFM) mediante RAG (`rag/`).
3. Genera una respuesta explicable que cite tanto la evidencia visual (qué
   características de la imagen influyeron en la respuesta) como la
   evidencia documental recuperada (qué guía o criterio clínico la respalda)
   (`xai/`).
4. Comunica su propio grado de incertidumbre y de aplicabilidad al dominio
   de entrada, dado el hallazgo de colapso de dominio descrito en la
   sección 1.

## 4. Arquitectura propuesta

```
   imagen recortada                 pregunta clínica / caso
   (espermatozoide)                 (texto)
         │                                 │
         ▼                                 ▼
 ┌─────────────────────┐         ┌──────────────────────────┐
 │ feature_extraction/ │         │  rag/ (retriever sobre   │
 │ CNN ya entrenado,   │         │  documentos técnicos     │
 │ sin modificar       │         │  médicos + literatura    │
 │ (embedding, no      │         │  CASA)                   │
 │  clase)             │         │                          │
 └─────────┬───────────┘         └────────────┬─────────────┘
           │  embedding (512/4096-d)          │ chunks recuperados
           ▼                                  ▼
        ┌───────────────────────────────────────────┐
        │   multimodal/  — proyección del embedding │
        │   de imagen al espacio de un LLM          │
        │   (estilo LLaVA: proyector lineal/MLP)    │
        │   + contexto RAG en el prompt             │
        └───────────────────────┬───────────────────┘
                                 ▼
                    respuesta + explicación (xai/)
                    - región/característica de la
                      imagen que influyó (Grad-CAM)
                    - pasajes recuperados citados
                    - score de confianza / señal de
                      fuera-de-dominio
```

## 5. Tareas pendientes

Lista de trabajo abierto, sin calendario asignado. Las primeras tres son
las de mayor prioridad para tener un prototipo end-to-end mínimo.

1. **RAG mínimo viable.** Ingerir un corpus curado (manual de laboratorio
   de la OMS, 2-3 guías clínicas de andrología, referencias del paper del
   TFM) e implementar `rag/ingest_documents.py` resolviendo las preguntas
   de diseño abiertas en `rag/README.md` (modelo de embeddings, vector
   store, estrategia de chunking). Validar la relevancia de la recuperación
   antes de escalar el corpus.
2. **Proyección multimodal mínima.** Seleccionar el LLM base (API u
   open-weight) y, si se opta por un proyector entrenado (ver
   `multimodal/README.md`), construir o conseguir un dataset de pares
   imagen-descripción para entrenarlo. Validar la arquitectura con el
   prompt en texto plano que ya genera
   `examples/classify_and_retrieve.py` antes de invertir en fine-tuning.
3. **Integración de XAI.** Aplicar `xai/gradcam.py` sobre imágenes y pesos
   reales, y diseñar cómo se combina la explicación visual con la
   atribución de qué pasaje del RAG contribuyó a la respuesta.
4. **Obtención de SCIAN-MorphoSpermGS.** El dataset no tiene descarga
   pública; requiere solicitud directa al laboratorio SCIAN (Universidad de
   Chile). Su inclusión permitiría reentrenar sobre las 4 fuentes
   originales del TFM.
5. **Señal de fuera-de-dominio.** Diseñar un mecanismo para detectar cuándo
   una imagen de entrada se aleja de la distribución de entrenamiento (por
   ejemplo, distancia en el espacio de embeddings, o desacuerdo entre un
   ensemble de modelos) y comunicarlo como parte de la explicación, no como
   nota aparte.
6. **Validación experta.** El TFM dejó preparado
   `Expert_Validation_Sample.py` (en el repositorio del TFM) para que un
   embriólogo revise una muestra de predicciones sobre VISEM-Tracking. Esa
   validación sigue pendiente y es un prerrequisito para cualquier
   afirmación de utilidad clínica del sistema.
7. **Evaluación de las explicaciones.** Definir un protocolo (con un
   experto) para verificar que las explicaciones generadas son útiles y no
   solo plausibles.

## 6. Estado actual

No hay implementación funcional de RAG completo ni de la capa multimodal.
`rag/` y `multimodal/` contienen la estructura y las decisiones de diseño
documentadas, no un pipeline de extremo a extremo. `feature_extraction/` y
`xai/` sí tienen componentes implementados y probados (ver sus respectivos
README). El desarrollo de RAG y multimodal es el objeto de este proyecto.
