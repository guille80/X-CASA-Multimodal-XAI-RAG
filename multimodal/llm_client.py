"""Alias de compatibilidad para multimodal/orchestrator.py."""
from __future__ import annotations

import sys
from pathlib import Path

_p = Path(__file__).resolve().parent
if str(_p) not in sys.path:
    sys.path.insert(0, str(_p))
from orchestrator import *
