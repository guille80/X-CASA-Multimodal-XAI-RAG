# results_3sources/

Resultados del reentrenamiento de los 10 modelos de morfología del TFM
(`Architectures.py` + `scripts_3sources/Train_Models_server.py`) sobre
HuSHeM, SMIDS y MHSMA. SCIAN-MorphoSpermGS no está incluido: no tiene
descarga pública y requiere solicitud directa al laboratorio SCIAN
(Universidad de Chile). Entrenamiento ejecutado en `tfg-server` (GPU NVIDIA
RTX A5000), ~1.6 horas de cómputo.

No es una reproducción exacta del TFM original: la composición del dataset
combinado difiere (3 de 4 fuentes) y la semilla del split train/test es
distinta. Es un reentrenamiento nuevo con el mismo código y las mismas
arquitecturas, no una réplica de las cifras del paper.

## Dataset combinado

3026 imágenes de entrenamiento, 756 de test (split 80/20 por fuente,
semilla fija = 42).

## Errores encontrados y corregidos durante el reentrenamiento

1. `SimpleCNN` (que usa `BatchNorm1d` en sus capas totalmente conectadas)
   produce `RuntimeError: Expected more than 1 value per channel when
   training` cuando el último batch de una época tiene exactamente una
   muestra (ocurre cuando `len(train_subset) % batch_size == 1`); BatchNorm
   en modo entrenamiento no puede calcular varianza con una sola muestra.
   Se observó en 2 de los 3 folds. Corregido añadiendo `drop_last=True` al
   `DataLoader` de entrenamiento (no al de validación, que usa
   `model.eval()` y no presenta este problema).

## Resultados en test (n=756)

| Modelo | Accuracy | F1 | AUC | Mejor fold |
|---|---|---|---|---|
| ResNet34_finetune_complete | 0.8016 | 0.8014 | 0.8907 | 3 |
| VGG16_finetune_complete | 0.7989 | 0.7987 | 0.8758 | 1 |
| VGG19_finetune_complete | 0.7950 | 0.7946 | 0.8783 | 1 |
| VGG19_finetune_partial | 0.7910 | 0.7908 | 0.8754 | 2 |
| ResNet34_finetune_partial | 0.7804 | 0.7802 | 0.8596 | 3 |
| VGG16_finetune_partial | 0.7804 | 0.7803 | 0.8605 | 1 |
| VGG16_transfer_learning | 0.7698 | 0.7698 | 0.8519 | 1 |
| VGG19_transfer_learning | 0.7619 | 0.7619 | 0.8424 | 1 |
| ResNet34_transfer_learning | 0.7341 | 0.7341 | 0.8146 | 3 |
| SimpleCNN | 0.7011 | 0.6937 | 0.8089 | 3 |

Tabla completa con matrices de confusión: `test_results.csv`. Predicciones
por muestra, necesarias para tests pareados (McNemar/DeLong) entre modelos:
`test_raw_predictions.pkl`.

Mejor modelo: `ResNet34_finetune_complete`, distinto del mejor modelo del
TFM original (`VGG19_finetune_partial`, 82.9% sobre las 4 fuentes
originales incluyendo SCIAN). La diferencia es consistente con el cambio de
composición del dataset.

## Ubicación de los pesos (.pth)

No están versionados en este repositorio (3.7GB en total para los 10
mejores folds). Se encuentran en:

1. Local: `/Users/admin/Documents/GitHub/CASA_trained_weights_3sources/best_weights/`
2. `tfg-server` (acceso SSH configurado): `~/casa-tfm-training/results/best_weights/`
   (los 30 checkpoints completos, uno por fold, están en
   `~/casa-tfm-training/results/Fold_{1,2,3}/<modelo>/`)

Uso con `feature_extraction/feature_extractor.py`:

```python
from feature_extractor import EmbeddingExtractor

extractor = EmbeddingExtractor(
    backbone="resnet34",
    finetuned_weights_path="/ruta/a/best_weights/ResNet34_finetune_complete.pth",
)
result = extractor.predict_from_path("recorte_espermatozoide.png")
```

El parámetro `backbone` debe coincidir con la familia del fichero de pesos
(`resnet34` para `ResNet34_*`, `vgg16`/`vgg19` según corresponda).
`SimpleCNN.pth` no es compatible con `EmbeddingExtractor`: esa clase solo
admite los tres backbones con pesos base de ImageNet de torchvision (ver
`feature_extractor.py`).
