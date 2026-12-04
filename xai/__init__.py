"""xai package: Grad-CAM, OOD y explicabilidad integrada."""

from __future__ import annotations

import sys
from pathlib import Path

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
for _p in (_THIS, _ROOT, _ROOT / "feature_extraction"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gradcam import GradCAM, last_conv_layer_for
from ood import (
    OODDetector,
    OODSignal,
    detect_ood,
)

try:
    from .xai import (
        XAIResult,
        explain_prediction,
        generate_heatmap,
    )
except Exception:  # noqa: BLE001
    import importlib.util

    _spec = importlib.util.spec_from_file_location("_xai_xai", str(Path(__file__).resolve().parent / "xai.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    XAIResult = _mod.XAIResult
    explain_prediction = _mod.explain_prediction
    generate_heatmap = _mod.generate_heatmap

__all__ = [
    "GradCAM",
    "OODDetector",
    "OODSignal",
    "XAIResult",
    "detect_ood",
    "explain_prediction",
    "generate_heatmap",
    "last_conv_layer_for",
]
