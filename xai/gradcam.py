"""gradcam.py

Grad-CAM (Selvaraju et al., 2017, "Grad-CAM: Visual Explanations from Deep
Networks via Gradient-based Localization") sobre los backbones de
`feature_extraction/Architectures.py`, para señalar qué región de la imagen
influyó en la predicción de morfología (primer componente de XAI descrito
en `docs/RESEARCH_PLAN.md`).

Implementación funcional, probada (ver el bloque `if __name__ ==
"__main__"`). A diferencia de `rag/` y `multimodal/`, no depende de
decisiones de diseño pendientes.

Uso:
    from gradcam import GradCAM
    cam = GradCAM(model, target_layer=model.layer4[-1])  # último bloque conv de ResNet34
    heatmap = cam(image_tensor, target_class=1)  # (H, W) en [0, 1]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "feature_extraction"))
from Architectures import set_binary_head, transform_on_load


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module):
        self.model = model.eval()
        self.target_layer = target_layer
        self._activations = None
        self._gradients = None
        target_layer.register_forward_hook(self._save_activation)
        target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, input, output):
        self._activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self._gradients = grad_output[0].detach()

    def __call__(self, input_tensor: torch.Tensor, target_class: int) -> np.ndarray:
        """input_tensor: (1, 3, H, W). Devuelve el heatmap (H_map, W_map) en [0, 1],
        del tamaño espacial de target_layer (normalmente hay que hacer resize
        a (H, W) de la imagen original para superponerlo)."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        score = output[0, target_class]
        score.backward()

        # Se introduce esta verificación que no se hacía en la versión previa.
        # si los gradientes o activaciones no están disponibles, lanzar un error con mensaje en español
        if self._gradients is None or self._activations is None:
            raise RuntimeError(
                "Los gradientes o activaciones no están disponibles. "
                "Asegúrate de que el hook está registrado y que se ha llamado a backward()."
            )

        # Pesos de cada canal = media global de los gradientes (GAP, como en el paper original)
        weights = self._gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * self._activations).sum(dim=1)).squeeze(
            0
        )  # (H_map, W_map)

        cam_min, cam_max = cam.min(), cam.max()
        if (cam_max - cam_min) > 1e-8:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = torch.zeros_like(cam)

        return cam.cpu().numpy()


def last_conv_layer_for(model: torch.nn.Module, backbone: str) -> torch.nn.Module:
    """Devuelve la última capa convolucional razonable para hacer Grad-CAM,
    según la arquitectura (ver Architectures.py)."""
    from torchvision import models

    if isinstance(model, models.ResNet):
        return model.layer4[-1]
    if isinstance(model, models.VGG):
        return model.features[-1]  # type: ignore[index, assignment]
    raise NotImplementedError(f"Grad-CAM no implementado para {type(model)}")


if __name__ == "__main__":
    from torchvision import models

    # Autovalidación con una imagen sintética: no verifica que el heatmap
    # tenga sentido semántico (para eso hace falta una imagen y un modelo
    # reales), pero sí que el pipeline entero (forward + backward + hooks +
    # normalización) corre sin errores y produce un mapa del tamaño esperado.
    backbone = set_binary_head(
        models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    )
    # cam_tool = GradCAM(backbone, target_layer=last_conv_layer_for(backbone, "resnet34"))
    cam_tool: GradCAM = GradCAM(
        backbone, target_layer=last_conv_layer_for(backbone, "resnet34")
    )

    dummy_img = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))
    input_tensor = transform_on_load(dummy_img).unsqueeze(0)  # type: ignore[index, assignment]
    input_tensor.requires_grad_(False)

    heatmap = cam_tool(input_tensor, target_class=1)  # type: ignore[operator]
    print(
        f"Heatmap shape: {heatmap.shape}, min={heatmap.min():.3f}, max={heatmap.max():.3f}"
    )
    assert heatmap.shape == (
        7,
        7,
    ), "Para ResNet34 con entrada 224x224 se espera un mapa 7x7"
    print("OK: Grad-CAM produce un mapa del tamaño esperado (7x7 para ResNet34/224px).")
