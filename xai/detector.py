"""Alias de compatibilidad para xai/."""
from __future__ import annotations

import sys
from pathlib import Path

_p = Path(__file__).resolve().parent
if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))

from gradcam import *
from ood import *

try:
    import importlib.util

    _spec = importlib.util.spec_from_file_location("_xai_xai_alias", str(_p / "xai.py"))
    _mod = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_mod)
    for _name in dir(_mod):
        if not _name.startswith("__"):
            globals()[_name] = getattr(_mod, _name)
except Exception:  # noqa: BLE001, S110
    pass
