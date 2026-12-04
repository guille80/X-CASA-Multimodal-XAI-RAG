# feature_extraction/

Código base para la extracción de características de imágenes de
espermatozoides, heredado del repositorio del TFM
[cjferba/CASA-sperm-morphology-motility](https://github.com/cjferba/CASA-sperm-morphology-motility).

| Fichero | Descripción |
|---|---|
| `Architectures.py` | Arquitecturas CNN (SimpleCNN, ResNet-34, VGG-16/19), `transform_on_load`, `set_binary_head`. Backbones candidatos para la extracción de embeddings de morfología. |
| `Train_Models.py` | Script de entrenamiento original del TFM (transfer learning / fine-tuning parcial / completo, 3-fold CV). Contiene un error (ver `results_3sources/README.md`). La versión efectivamente ejecutada es `scripts_3sources/Train_Models_server.py`. |
| `Test_on_test.py` | Evaluación sobre un conjunto de test independiente; admite `--save_raw_predictions` para guardar predicciones por muestra. |
| `Create_Datasets.py` | Combinación de HuSHeM, SMIDS, MHSMA y SCIAN-MorphoSpermGS en un dataset binario Normal/Anormal (versión original, 4 fuentes). La versión efectivamente ejecutada (sin SCIAN) es `scripts_3sources/Create_Datasets_3sources.py`. |
| `Inferencia_def.py` | Carga los 10 modelos entrenados y ejecuta inferencia sobre VISEM-Tracking. Referencia para `feature_extractor.py`: en lugar de `argmax(output)` (la clase predicha), se intercepta la salida de la penúltima capa para obtener el embedding. |
| `CASA_Kinematics.py` | Parámetros cinemáticos CASA (VCL, VSL, VAP, LIN, STR, WOB, ALH, BCF) a partir de un track. Características estructuradas, complementarias a las visuales. |
| `data.yaml` | Configuración de clases YOLO para detección y tracking de espermatozoides en VISEM-Tracking. |
| `feature_extractor.py` | `EmbeddingExtractor`: clasifica una imagen y extrae su embedding en un único forward pass. Único componente nuevo de este directorio. |

## Pesos entrenados

Los `.pth` originales del TFM no están disponibles (sin acceso al clúster
HPC donde se entrenaron). El mismo código (`Architectures.py`, con el error
de `Train_Models.py` corregido) se reentrenó en un servidor con GPU
(`tfg-server`) sobre 3 de las 4 fuentes originales — HuSHeM, SMIDS y MHSMA;
SCIAN-MorphoSpermGS queda excluido por no tener descarga pública.

Resultados completos, los dos errores encontrados y corregidos durante el
reentrenamiento, y la ubicación de los ficheros de pesos:
[`results_3sources/README.md`](results_3sources/README.md).

Mejor modelo: `ResNet34_finetune_complete` (accuracy 80.2%, AUC 0.891 en
test, n=756). Distinto del mejor modelo del TFM original
(`VGG19_finetune_partial`), lo cual es consistente con el cambio de
composición del dataset (3 de 4 fuentes) y no contradice el resultado del
paper.

## Hallazgo relevante del paper del TFM

El [paper](https://github.com/cjferba/CASA-sperm-morphology-motility-paper)
derivado de este código reporta que los mismos clasificadores, con ~83% de
accuracy en su propio test set, clasifican como "Anormal" entre el 99% y el
100% de los casos al aplicarse sobre vídeo real (VISEM-Tracking) — un fallo
de generalización de dominio. Esto condiciona el diseño de la capa de XAI:
cualquier explicación generada a partir de estos embeddings debe poder
señalar cuándo la imagen de entrada se aleja del dominio de entrenamiento,
en lugar de presentar como confiada una predicción que puede ser ruido. Ver
`docs/RESEARCH_PLAN.md`.
