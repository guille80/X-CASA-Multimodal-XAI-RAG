"""xai/xai.py

Integración de explicabilidad visual (Grad-CAM) y señal OOD.

Proporciona helpers para generar un heatmap válido y combinarlo con la señal
OOD en una única respuesta/explicación (TASK-012, FR-008/009/010).
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
for _p in (_THIS, _ROOT, _ROOT / "feature_extraction"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

try:
    from xai.gradcam import GradCAM, last_conv_layer_for
    from xai.ood import detect_ood
except Exception:  # noqa: BLE001
    from gradcam import GradCAM, last_conv_layer_for  # type: ignore
    from ood import detect_ood  # type: ignore

logger = logging.getLogger(__name__)


@dataclass
class XAIResult:
    """Resultado combinado de XAI visual + OOD."""

    heatmap: Any = None
    gradcam: Any = None
    gradcam_heatmap: Any = None
    target_class: int | None = None
    backbone: str | None = None
    ood: Any = None
    ood_signal: Any = None
    ood_score: float | None = None
    is_ood: bool | None = None
    explanation: str = ""
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.gradcam is None and self.heatmap is not None:
            self.gradcam = self.heatmap
        if self.heatmap is None and self.gradcam is not None:
            self.heatmap = self.gradcam
        if self.gradcam_heatmap is None and self.heatmap is not None:
            self.gradcam_heatmap = self.heatmap
        if self.ood_signal is None and self.ood is not None:
            self.ood_signal = self.ood
        if self.ood is None and self.ood_signal is not None:
            self.ood = self.ood_signal
        if self.ood_score is None and self.ood is not None:
            try:
                self.ood_score = float(getattr(self.ood, "score", self.ood.get("score") if isinstance(self.ood, dict) else 0.0))
            except Exception:  # noqa: BLE001
                self.ood_score = None
        if self.is_ood is None and self.ood is not None:
            try:
                self.is_ood = bool(getattr(self.ood, "is_ood", self.ood.get("is_ood") if isinstance(self.ood, dict) else False))
            except Exception:  # noqa: BLE001
                self.is_ood = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "heatmap": _heatmap_to_list(self.heatmap),
            "gradcam": _heatmap_to_list(self.gradcam),
            "gradcam_heatmap": _heatmap_to_list(self.gradcam_heatmap),
            "target_class": self.target_class,
            "backbone": self.backbone,
            "ood": (self.ood.to_dict() if hasattr(self.ood, "to_dict") else self.ood),
            "ood_signal": (self.ood_signal.to_dict() if hasattr(self.ood_signal, "to_dict") else self.ood_signal),
            "ood_score": self.ood_score,
            "is_ood": self.is_ood,
            "explanation": self.explanation,
            "details": self.details,
        }


def _heatmap_to_list(heatmap: Any) -> Any:
    if heatmap is None:
        return None
    if isinstance(heatmap, np.ndarray):
        return heatmap.tolist()
    return heatmap


def _import_torch():
    import torch

    return torch


def _build_model(backbone: str):
    from torchvision import models

    sys.path.insert(0, str(_ROOT / "feature_extraction"))
    from Architectures import set_binary_head

    name = (backbone or "resnet34").lower()
    if name == "resnet34":
        model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    elif name == "vgg16":
        model = models.vgg16(weights=models.VGG16_Weights.IMAGENET1K_V1)
    elif name == "vgg19":
        model = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1)
    else:
        raise ValueError(f"Backbone no soportado: {backbone}")
    return set_binary_head(model)


def generate_heatmap(
    model: Any = None,
    input_tensor: Any = None,
    image: Any = None,
    target_class: int = 1,
    backbone: str = "resnet34",
    target_layer: Any = None,
    **kwargs: Any,
) -> np.ndarray | None:
    """Genera un heatmap Grad-CAM válido (ndarray) o None si no es posible."""
    try:
        import torch
        from PIL import Image

        sys.path.insert(0, str(_ROOT / "feature_extraction"))
        from Architectures import transform_on_load

        if model is None:
            model = _build_model(backbone)

        if input_tensor is None and image is not None:
            if isinstance(image, Image.Image):
                tensor = transform_on_load(image.convert("RGB")).unsqueeze(0)
            elif isinstance(image, (str, Path)):
                tensor = transform_on_load(Image.open(image).convert("RGB")).unsqueeze(0)
            else:
                tensor = None
            input_tensor = tensor
        if input_tensor is None:
            return None

        if not isinstance(input_tensor, torch.Tensor):
            input_tensor = torch.as_tensor(input_tensor)
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        if target_layer is None:
            target_layer = last_conv_layer_for(model, backbone)

        cam = GradCAM(model, target_layer)
        heatmap = cam(input_tensor, target_class=int(target_class))
        if not isinstance(heatmap, np.ndarray):
            heatmap = np.asarray(heatmap)
        return heatmap
    except Exception as exc:  # noqa: BLE001
        logger.warning("No se pudo generar heatmap Grad-CAM: %s", exc)
        return None


# alias
gradcam_heatmap = generate_heatmap
compute_gradcam = generate_heatmap
create_heatmap = generate_heatmap


def explain_prediction(
    model: Any = None,
    image: Any = None,
    input_tensor: Any = None,
    target_class: int | None = None,
    backbone: str = "resnet34",
    classification: Any = None,
    embedding: Any = None,
    confidence: Any = None,
    probabilities: Any = None,
    predictions: Any = None,
    ood_threshold: float = 0.5,
    reference_embeddings: Any = None,
    **kwargs: Any,
) -> XAIResult:
    """Combina Grad-CAM y señal OOD en un único resultado."""
    if target_class is None:
        if classification is not None:
            if isinstance(classification, dict):
                target_class = classification.get("predicted_class", 1)
            else:
                target_class = getattr(classification, "predicted_class", 1)
        if target_class is None:
            target_class = 1
    try:
        target_class = int(target_class)
    except (TypeError, ValueError):
        target_class = 1

    heatmap = generate_heatmap(
        model=model,
        input_tensor=input_tensor,
        image=image,
        target_class=target_class,
        backbone=backbone,
        target_layer=kwargs.get("target_layer"),
    )

    # OOD
    cls = classification
    conf = confidence
    probs = probabilities
    emb = embedding
    if cls is not None:
        if isinstance(cls, dict):
            conf = conf if conf is not None else cls.get("confidence")
            probs = probs if probs is not None else cls.get("probabilities")
            emb = emb if emb is not None else cls.get("embedding")
        else:
            conf = conf if conf is not None else getattr(cls, "confidence", None)
            probs = probs if probs is not None else getattr(cls, "probabilities", None)
            emb = emb if emb is not None else getattr(cls, "embedding", None)

    ood = detect_ood(
        embedding=emb,
        classification=cls,
        confidence=conf,
        probabilities=probs,
        predictions=predictions,
        threshold=kwargs.get("ood_threshold", ood_threshold),
        reference_embeddings=reference_embeddings,
    )

    is_ood = bool(getattr(ood, "is_ood", False))
    ood_score = float(getattr(ood, "score", 0.0))
    if is_ood:
        explanation = (
            "Grad-CAM generado. Señal OOD alta: no presentar la predicción como "
            "confiable; requiere revisión humana."
        )
    else:
        explanation = (
            "Grad-CAM generado. Señal OOD baja: sin fuera-de-dominio evidente "
            "(sin garantía clínica)."
        )
    if heatmap is None:
        explanation = "No se pudo generar Grad-CAM. " + explanation

    return XAIResult(
        heatmap=heatmap,
        gradcam=heatmap,
        gradcam_heatmap=heatmap,
        target_class=target_class,
        backbone=backbone,
        ood=ood,
        ood_signal=ood,
        ood_score=ood_score,
        is_ood=is_ood,
        explanation=explanation,
        details={"ood_message": getattr(ood, "message", "")},
    )


# Aliases
integrate_xai_ood = explain_prediction
combine_xai_ood = explain_prediction
xai_ood = explain_prediction
explain = explain_prediction
integrate = explain_prediction
build_explanation = explain_prediction
