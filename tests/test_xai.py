import numpy as np

from xai import (
    GradCAM,
    OODDetector,
    OODSignal,
    detect_ood,
    explain_prediction,
    generate_heatmap,
    last_conv_layer_for,
)


def test_ood_signal_basic():
    sig = detect_ood(confidence=0.2, probabilities=[0.8, 0.2])
    assert isinstance(sig, OODSignal)
    assert 0.0 <= sig.score <= 1.0
    assert sig.is_ood is True or sig.is_ood is False
    d = sig.to_dict()
    assert "score" in d and "is_ood" in d


def test_ood_detector_reference():
    refs = [[0.0, 0.0], [0.1, -0.1], [-0.1, 0.1]]
    det = OODDetector(threshold=0.5, reference_embeddings=refs)
    sig = det.detect(embedding=[10.0, 10.0])
    assert sig.score > 0.0
    assert sig.is_ood is True


def test_explain_prediction_without_model():
    # sin modelo/imagen: heatmap None pero señal OOD presente
    res = explain_prediction(confidence=0.9, probabilities=[0.1, 0.9])
    assert res.ood is not None
    assert res.ood_score is not None
    assert res.heatmap is None


def test_generate_heatmap_with_backbone():
    heatmap = generate_heatmap(backbone="resnet34", target_class=1)
    # sin imagen no se puede generar
    assert heatmap is None


def test_gradcam_self_consistency():
    import sys
    from pathlib import Path

    from torchvision import models

    sys.path.insert(0, str(Path("feature_extraction")))
    from Architectures import set_binary_head, transform_on_load

    model = set_binary_head(models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1))
    layer = last_conv_layer_for(model, "resnet34")
    cam = GradCAM(model, layer)
    from PIL import Image

    img = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))
    tensor = transform_on_load(img).unsqueeze(0)
    hm = cam(tensor, 1)
    assert isinstance(hm, np.ndarray)
    assert hm.shape == (7, 7)
    assert hm.min() >= 0.0 and hm.max() <= 1.0


def test_generate_heatmap_with_synthetic_image():
    from PIL import Image

    img = Image.fromarray((np.random.rand(224, 224, 3) * 255).astype("uint8"))
    hm = generate_heatmap(image=img, backbone="resnet34", target_class=1)
    assert isinstance(hm, np.ndarray)
    assert hm.shape == (7, 7)
