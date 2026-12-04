# xai/

Explicabilidad para el sistema multimodal. Dado el hallazgo de colapso de
dominio descrito en `docs/RESEARCH_PLAN.md` (los clasificadores pueden
fallar con confianza fuera de su dominio de entrenamiento), este
componente es un requisito de diseño, no una funcionalidad adicional.

## Estado

| Fichero | Estado | Descripción |
|---|---|---|
| `gradcam.py` | Implementado | Grad-CAM sobre los backbones de `feature_extraction/Architectures.py`; genera un mapa de calor de la región de la imagen que influyó en la predicción. `python gradcam.py` ejecuta una autovalidación (sin requerir pesos afinados ni una imagen real) que confirma el funcionamiento del pipeline forward/backward/normalización. |

Pendiente: aplicación sobre imágenes y pesos reales (ver
`feature_extraction/results_3sources/README.md`), y diseño de cómo se
integra la explicación visual con la explicación textual (qué pasaje del
RAG se citó) en una única respuesta para el usuario clínico.

## Evaluación de la explicación (utilidad experta)

Umbral del protocolo: **U-021**, media ≥ 3/5 (candidato, Q-008). Método: un experto
(andrólogo/embriólogo) revisa una muestra de predicciones con su heatmap, sin ver la
etiqueta esperada, y puntúa cada caso con esta rúbrica de enteros 1-5:

| Puntuación | Criterio |
|---|---|
| 1 | Incoherente o irrelevante: la región destacada no corresponde a ninguna estructura del espermatozoide o contradice la predicción. |
| 2 | Poco coherente: la región es anatómicamente posible pero no explica la predicción; el experto no puede usarla. |
| 3 | Aceptable: la región es plausible y parcialmente relacionada con la predicción, pero insuficiente para justificarla. |
| 4 | Coherente: la región corresponde a la estructura relevante y respalda la predicción con matices menores. |
| 5 | Coherente y útil: la región identifica la estructura decisiva y permite verificar la predicción sin información adicional. |

Agregación: **media aritmética** de las puntuaciones de la muestra (una por caso), con
desviación estándar y n; se reporta además la distribución completa y el mínimo para no
ocultar casos 1-2 bajo una media aceptable. Con más de un experto se reporta la media por
experto y el acuerdo entre ellos. El muestreo (tamaño, estratificación, cegado de la
etiqueta) se registra en el manifiesto de run.

Referencia normativa completa: `docs/operations/evaluation-protocol.md` §6.7 y §7.3.

## Trabajo futuro

- **Atribución de la recuperación RAG**: identificar qué chunk(s) de
  `rag/` contribuyeron a la respuesta generada, no solo qué región de la
  imagen. Necesario para que un experto pueda verificar la fuente clínica
  del razonamiento, no solo la componente visual.
- **Señal de fuera-de-dominio**: dado el acuerdo nulo/negativo entre 10
  modelos observado en el TFM (Fleiss' κ ≈ −0.03) al aplicarse sobre vídeo
  real, detectar cuándo una imagen de entrada se aleja de la distribución
  de entrenamiento (por ejemplo, distancia en el espacio de embeddings, o
  desacuerdo entre un ensemble de modelos) y comunicarlo como parte de la
  explicación.
- **Evaluación de la explicación**: aplicar la rúbrica de esta página con un
  experto (ver `Expert_Validation_Sample.py` en el repositorio del TFM) para
  verificar que las explicaciones generadas son útiles y no solo plausibles.
  El protocolo y el umbral ya están definidos (arriba y en
  `docs/operations/evaluation-protocol.md` §6.7); falta ejecutar la muestra.
