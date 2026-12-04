"""sample_documents.py

Corpus de prueba para `examples/classify_and_retrieve.py`. Demuestra el
mecanismo de recuperación de extremo a extremo; no constituye una fuente
clínica:

- Las entradas marcadas "[PLACEHOLDER]" son texto ilustrativo y genérico,
  no una cita literal de un manual clínico. Deben sustituirse por
  fragmentos reales ingeridos vía `rag/ingest_documents.py` (WHO Laboratory
  Manual, guías clínicas) antes de cualquier uso distinto de probar el
  pipeline.
- Las entradas marcadas "[TFM paper]" son hallazgos verificados, con su
  fuente indicada:
  https://github.com/cjferba/CASA-sperm-morphology-motility-paper
"""

from simple_retriever import Document

SAMPLE_DOCUMENTS = [
    Document(
        id="placeholder_morfologia_normal",
        text=(
            "[PLACEHOLDER] La morfología espermática normal se caracteriza, de forma "
            "general, por una cabeza de forma y tamaño regulares, una pieza intermedia "
            "bien definida y una cola única sin angulaciones. Los criterios exactos y "
            "sus umbrales cuantitativos deben tomarse de la fuente clínica primaria "
            "(p. ej. el manual de laboratorio de la OMS), no de este texto de ejemplo."
        ),
        metadata={
            "source": "PLACEHOLDER — pendiente de ingesta real",
            "class_relevance": "Normal",
        },
    ),
    Document(
        id="placeholder_morfologia_anormal",
        text=(
            "[PLACEHOLDER] Entre las anomalías morfológicas descritas habitualmente en "
            "la literatura andrológica se incluyen defectos de cabeza (p. ej. formas "
            "piriformes o amorfas), defectos de pieza intermedia, y defectos de cola. "
            "Cada categoría tiene implicaciones distintas que deben consultarse en la "
            "fuente clínica primaria, no en este texto de ejemplo."
        ),
        metadata={
            "source": "PLACEHOLDER — pendiente de ingesta real",
            "class_relevance": "Anormal",
        },
    ),
    Document(
        id="tfm_domain_gap_finding",
        text=(
            "[TFM paper] Al aplicar 10 clasificadores de morfología (entrenados sobre "
            "HuSHeM+SMIDS+MHSMA+SCIAN, con hasta 82.9% de accuracy y AUC 0.899 en su "
            "propio test set) sobre vídeo real de VISEM-Tracking, 7 de los 10 modelos "
            "clasificaron como 'Anormal' entre el 99% y el 100% de las células, con "
            "acuerdo inter-modelo nulo o negativo (Fleiss' kappa aproximadamente -0.03). "
            "Esto es evidencia de un fallo de generalización de dominio, no de que la "
            "cohorte fuese realmente anómala en su mayoría."
        ),
        metadata={
            "source": "https://github.com/cjferba/CASA-sperm-morphology-motility-paper "
            "(manuscript.tex, seccion 5.4)",
            "class_relevance": "Anormal",
        },
    ),
    Document(
        id="tfm_test_set_performance",
        text=(
            "[TFM paper] En el conjunto de test combinado (n=982), el mejor modelo "
            "(VGG19 con fine-tuning parcial) alcanzo 82.9% de accuracy (IC 95%: "
            "0.804-0.851) y AUC 0.899 (IC 95%: 0.880-0.918), sin diferencia "
            "estadisticamente significativa frente a otras 5 configuraciones "
            "afinadas, pero si significativamente mejor que SimpleCNN y dos "
            "variantes de solo transfer learning (p<0.05)."
        ),
        metadata={
            "source": "https://github.com/cjferba/CASA-sperm-morphology-motility-paper "
            "(manuscript.tex, seccion 5.1-5.2)",
            "class_relevance": "ambas",
        },
    ),
    Document(
        id="tfm_kinematics",
        text=(
            "[TFM paper] El modulo de motilidad calcula el conjunto completo de "
            "parametros cinematicos CASA (VCL, VSL, VAP, LIN, STR, WOB, ALH, BCF), "
            "pero VISEM-Tracking no publica una calibracion pixel-a-micra, por lo "
            "que estos parametros solo pueden expresarse en unidades normalizadas o "
            "px/s, no en las unidades µm/s estandar de la OMS, sin una calibracion "
            "adicional."
        ),
        metadata={
            "source": "https://github.com/cjferba/CASA-sperm-morphology-motility-paper "
            "(manuscript.tex, seccion 4.2)",
            "class_relevance": "ambas",
        },
    ),
]
