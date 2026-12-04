"""feature_extractor.py

Extrae embeddings (para el proyector multimodal) y, opcionalmente, la
predicción de clase (Normal/Anormal) de imágenes de espermatozoides.
`predict()` reutiliza un único forward pass para ambas salidas: el
embedding para `multimodal/`, y la clase y confianza para construir una
consulta al RAG en `examples/classify_and_retrieve.py`. El script original
`Inferencia_def.py` solo retenía `argmax(output)` y descartaba el
embedding.

Un forward hook en la penúltima capa de cada arquitectura captura el
embedding sin reimplementar el forward pass de cada una.

Admite tanto los pesos base de ImageNet (`pretrained=True` de torchvision)
como pesos afinados sobre morfología de esperma, pasados vía
`finetuned_weights_path` (ver `results_3sources/README.md` para su
ubicación). Esos pesos se entrenaron sobre HuSHeM+SMIDS+MHSMA, sin
SCIAN-MorphoSpermGS, por lo que no reproducen exactamente las cifras del
paper del TFM. Sin `finetuned_weights_path`, la clase predicha por
`predict()` no tiene validez clínica: el backbone solo ha visto ImageNet.
"""

# from __future__ import annotations

# from dataclasses import dataclass
# from typing import Optional

# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from PIL import Image
# from torchvision import models

# from Architectures import transform_on_load, SimpleCNN, set_binary_head

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar, cast

import torch
import torch.nn.functional as F
from Architectures import set_binary_head, transform_on_load
from PIL import Image
from torch import nn
from torchvision import models

# Convención del TFM (ver Create_Datasets.py): 0 = Normal, 1 = Anormal.
CLASS_NAMES = {0: "Normal", 1: "Anormal"}


@dataclass
class ClassificationResult:
    predicted_class: int
    predicted_class_name: str
    confidence: float
    probabilities: list  # [P(Normal), P(Anormal)]
    embedding: torch.Tensor


class EmbeddingExtractor:
    """Envuelve un backbone CNN y expone `extract(image)` -> embedding (np.ndarray).

    Uso:
        extractor = EmbeddingExtractor(backbone="resnet34")
        embedding = extractor.extract_from_path("crop.png")  # shape (512,) para resnet34
    """

    # Dimensión del embedding justo antes de la cabeza de clasificación,
    # para cada backbone soportado (igual que en Architectures.set_binary_head).
    EMBEDDING_DIMS: ClassVar[dict[str, int]] = {
        "resnet34": 512,
        "vgg16": 4096,
        "vgg19": 4096,
    }

    def __init__(
        self,
        backbone: str = "resnet34",
        device: str | None = None,
        finetuned_weights_path: str | None = None,
    ):
        if backbone not in self.EMBEDDING_DIMS:
            raise ValueError(
                f"Backbone '{backbone}' no soportado. Usa uno de: {list(self.EMBEDDING_DIMS)}"
            )

        self.backbone_name = backbone
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._build_model()
        self._embedding = None
        self._register_hook()

        if finetuned_weights_path:
            self.load_finetuned_weights(finetuned_weights_path)

        self.model.eval().to(self.device)

    def _build_model(self) -> nn.Module:
        if self.backbone_name == "resnet34":
            model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        elif self.backbone_name == "vgg16":
            model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
        elif self.backbone_name == "vgg19":
            model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
        else:
            raise ValueError(f"Backbone '{self.backbone_name}' no soportado")

        return set_binary_head(model)

    def _register_hook(self):
        """Engancha un forward hook justo antes de la última capa lineal,
        para capturar el embedding en vez de tener que reimplementar el
        forward pass de cada arquitectura."""

        def hook(module, input, output):
            # `input` es la tupla de argumentos de la última capa lineal;
            # input[0] es el embedding que le entra, que es lo que queremos.
            self._embedding = input[0].detach()

        if isinstance(self.model, models.ResNet):
            self.model.fc[-1].register_forward_hook(hook)  # type: ignore[index]
        elif isinstance(self.model, models.VGG):
            self.model.classifier[-1].register_forward_hook(hook)
        else:
            raise NotImplementedError(f"Hook no implementado para {type(self.model)}")

    def load_finetuned_weights(self, weights_path: str):
        """Carga pesos afinados con morfología de esperma (formato .pth de
        Train_Models.py / Inferencia_def.py), cuando estén disponibles."""
        state_dict = torch.load(weights_path, map_location=self.device)
        self.model.load_state_dict(state_dict)

    @torch.no_grad()
    def extract(self, image: Image.Image):
        """Devuelve el embedding (torch.Tensor, shape (embedding_dim,)) de una
        imagen PIL ya recortada a la caja delimitadora del espermatozoide."""
        return self.predict(image).embedding

    @torch.no_grad()
    def predict(self, image: Image.Image) -> ClassificationResult:
        """Un único forward pass -> embedding (via el hook) + clase predicha +
        confianza (via la salida real del modelo, que `extract()` descartaba)."""
        # input_tensor = (
        #     transform_on_load(image.convert("RGB")).unsqueeze(0).to(self.device)
        # )
        imp_tensor = cast(torch.Tensor, transform_on_load(image.convert("RGB")))
        input_tensor = imp_tensor.unsqueeze(0).to(self.device)

        output = self.model(input_tensor)
        probs = F.softmax(output, dim=1).squeeze(0).cpu()
        predicted_class = int(probs.argmax().item())
        if self._embedding is None:
            raise RuntimeError("El hook no ha capturado ningún embedding")

        return ClassificationResult(
            predicted_class=predicted_class,
            predicted_class_name=CLASS_NAMES[predicted_class],
            confidence=float(probs[predicted_class].item()),
            probabilities=probs.tolist(),
            embedding=self._embedding.squeeze(0).cpu(),
        )

    def extract_from_path(self, image_path: str):
        return self.extract(Image.open(image_path))

    def predict_from_path(self, image_path: str) -> ClassificationResult:
        return self.predict(Image.open(image_path))


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Uso: python feature_extractor.py <ruta_a_imagen>")
        sys.exit(1)

    extractor = EmbeddingExtractor(backbone="resnet34")
    result = extractor.predict_from_path(sys.argv[1])
    print(
        f"Clase predicha: {result.predicted_class_name} (confianza: {result.confidence:.3f})"
    )
    print(f"Embedding shape: {tuple(result.embedding.shape)}")
    print(
        "NOTA: con pesos base de ImageNet esta predicción no tiene validez "
        "clínica alguna (ver docstring del módulo)."
    )
