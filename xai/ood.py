"""xai/ood.py

Señal de fuera-de-dominio (OOD) para el prototipo CASA-Multimodal.

Implementa una señal combinada (ADR-004, opción O3 provisional):
- distancia en el espacio de embeddings (Mahalanobis/k-NN cuando hay
  referencias de entrenamiento; en su ausencia, heurísticas sobre la
  confianza/entropía),
- desacuerdo de ensemble cuando se dispone de varios modelos/predicciones.

La señal se comunica como parte de la explicación (no como nota aparte) y,
si es alta, la predicción NO debe presentarse como confiable (FR-009/010).

No añade dependencias obligatorias: solo numpy (ya fijado).
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------

DEFAULT_THRESHOLD = 0.5
"""Umbral provisional (Q-008): score >= threshold => fuera de dominio."""


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------


def _to_numpy(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    if isinstance(value, np.ndarray):
        try:
            return value.astype(float).ravel()
        except (TypeError, ValueError):
            return None
    if isinstance(value, (list, tuple)):
        try:
            return np.asarray(value, dtype=float).ravel()
        except (TypeError, ValueError):
            return None
    obj = value
    for attr in ("detach", "cpu", "numpy"):
        if hasattr(obj, attr):
            try:
                obj = getattr(obj, attr)()
            except Exception:  # noqa: BLE001
                break
    if isinstance(obj, np.ndarray):
        try:
            return obj.astype(float).ravel()
        except (TypeError, ValueError):
            return None
    try:
        return np.asarray(obj, dtype=float).ravel()
    except (TypeError, ValueError):
        return None


def _clip01(x: float) -> float:
    if isinstance(x, (np.floating,)):
        x = float(x)
    if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
        return 0.0
    try:
        xf = float(x)
    except (TypeError, ValueError):
        return 0.0
    if math.isnan(xf) or math.isinf(xf):
        return 0.0
    return float(min(1.0, max(0.0, xf)))


# ---------------------------------------------------------------------------
# Señal
# ---------------------------------------------------------------------------


@dataclass
class OODSignal:
    """Resultado de la detección OOD."""

    score: float = 0.0
    is_ood: bool = False
    threshold: float = DEFAULT_THRESHOLD
    method: str = "none"
    details: dict[str, Any] = field(default_factory=dict)
    message: str = ""
    available: bool = True

    @property
    def ood_score(self) -> float:
        return self.score

    @property
    def flag(self) -> bool:
        return self.is_ood

    @property
    def detected(self) -> bool:
        return self.is_ood

    @property
    def ood(self) -> bool:
        return self.is_ood

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "is_ood": self.is_ood,
            "threshold": self.threshold,
            "method": self.method,
            "details": self.details,
            "message": self.message,
            "available": self.available,
        }


# Aliases de nombres probables
OODResult = OODSignal
OODDetection = OODSignal
OODScore = OODSignal
OOD = OODSignal


def _message_for(score: float, threshold: float, is_ood: bool) -> str:
    if is_ood:
        return (
            f"Señal OOD alta (score={score:.3f} >= {threshold:.3f}): la imagen "
            "podría estar fuera del dominio de entrenamiento. No presentar la "
            "predicción como confiable; requiere revisión humana."
        )
    return (
        f"Señal OOD baja (score={score:.3f} < {threshold:.3f}): no se detecta "
        "fuera-de-dominio evidente (sin garantía clínica)."
    )


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------


class OODDetector:
    """Detector OOD combinado (embedding + confianza + ensemble)."""

    def __init__(
        self,
        threshold: float = DEFAULT_THRESHOLD,
        method: str = "combined",
        reference_embeddings: Any = None,
        k: int = 5,
        **kwargs: Any,
    ) -> None:
        self.threshold = float(kwargs.get("threshold", threshold))
        self.method = str(kwargs.get("method", method) or method)
        self.k = int(kwargs.get("k", k))
        self.reference: np.ndarray | None = None
        self._ref_mean: np.ndarray | None = None
        self._ref_std: np.ndarray | None = None
        self._ref_inv_cov: np.ndarray | None = None
        if reference_embeddings is not None:
            self.add_reference(reference_embeddings)

    def fit(self, embeddings: Any) -> OODDetector:
        return self.add_reference(embeddings)

    def add_reference(self, embeddings: Any) -> OODDetector:
        arr = None
        if isinstance(embeddings, (list, tuple)):
            rows = []
            for e in embeddings:
                v = _to_numpy(e)
                if v is not None:
                    rows.append(v)
            if rows:
                try:
                    arr = np.stack(rows, axis=0)
                except ValueError:
                    arr = None
        else:
            v = _to_numpy(embeddings)
            if v is not None:
                if v.ndim == 1:
                    arr = v.reshape(1, -1)
                else:
                    try:
                        arr = np.asarray(embeddings, dtype=float)
                    except (TypeError, ValueError):
                        arr = None
        if arr is None or arr.size == 0:
            return self
        self.reference = arr
        self._ref_mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        std = np.where(std < 1e-8, 1.0, std)
        self._ref_std = std
        try:
            if arr.shape[0] >= arr.shape[1] + 1:
                cov = np.cov(arr, rowvar=False)
                cov = np.atleast_2d(cov)
                self._ref_inv_cov = np.linalg.pinv(cov)
            else:
                self._ref_inv_cov = None
        except Exception:  # noqa: BLE001
            self._ref_inv_cov = None
        return self

    def _score_embedding(self, embedding: Any) -> float | None:
        v = _to_numpy(embedding)
        if v is None:
            return None
        if self.reference is None or self._ref_mean is None or self._ref_std is None:
            norm = float(np.linalg.norm(v))
            return _clip01((norm - 5.0) / 20.0) if norm > 0 else 0.0
        try:
            delta = v - self._ref_mean
            if self._ref_inv_cov is not None:
                dist = float(np.sqrt(max(0.0, float(delta @ self._ref_inv_cov @ delta))))
            else:
                dist = float(np.linalg.norm(delta / self._ref_std))
            try:
                dmin = float(np.min(np.linalg.norm(self.reference - v, axis=1)))
            except Exception:  # noqa: BLE001
                dmin = dist
            ref_scale = float(np.mean(self._ref_std)) if self._ref_std is not None else 1.0
            ref_scale = ref_scale if ref_scale > 1e-8 else 1.0
            score = _clip01(dist / (3.0 * ref_scale))
            score = max(score, _clip01(dmin / (3.0 * ref_scale)))
            return score
        except Exception:
            logger.debug("Fallo scoring embedding OOD", exc_info=True)
            return None

    def _score_confidence(self, confidence: Any, probabilities: Any) -> float | None:
        scores: list[float] = []
        if confidence is not None:
            try:
                c = float(confidence)
                scores.append(_clip01(1.0 - c))
            except (TypeError, ValueError):
                pass
        if probabilities is not None:
            arr = _to_numpy(probabilities)
            if arr is not None and arr.size > 0:
                p = np.clip(arr, 1e-9, 1.0)
                s = p.sum()
                if s > 0:
                    p = p / s
                entropy = float(-np.sum(p * np.log(p + 1e-12)))
                max_ent = math.log(len(p)) if len(p) > 1 else math.log(2.0)
                if max_ent > 0:
                    scores.append(_clip01(entropy / max_ent))
        if not scores:
            return None
        return float(max(scores))

    def _score_ensemble(self, predictions: Any) -> float | None:
        if predictions is None:
            return None
        classes: list[int] = []
        if isinstance(predictions, (list, tuple)):
            for p in predictions:
                if isinstance(p, (list, tuple, np.ndarray)):
                    arr = _to_numpy(p)
                    if arr is not None and arr.size > 0:
                        classes.append(int(np.argmax(arr)))
                else:
                    try:
                        classes.append(int(p))
                    except (TypeError, ValueError):
                        pass
        if len(classes) < 2:
            return None
        counts = Counter(classes)
        majority = counts.most_common(1)[0][1]
        disagreement = 1.0 - (majority / len(classes))
        return _clip01(disagreement)

    def detect(
        self,
        embedding: Any = None,
        classification: Any = None,
        confidence: Any = None,
        probabilities: Any = None,
        predictions: Any = None,
        ensemble: Any = None,
        image: Any = None,
        model: Any = None,
        **kwargs: Any,
    ) -> OODSignal:
        cls_dict: dict[str, Any] = {}
        if classification is not None:
            if isinstance(classification, dict):
                cls_dict = dict(classification)
            else:
                for attr in ("predicted_class", "predicted_class_name", "confidence", "probabilities", "embedding"):
                    if hasattr(classification, attr):
                        cls_dict[attr] = getattr(classification, attr)
        if confidence is None:
            confidence = cls_dict.get("confidence", kwargs.get("confidence"))
        if probabilities is None:
            probabilities = cls_dict.get("probabilities", kwargs.get("probabilities"))
        if embedding is None:
            embedding = cls_dict.get("embedding", kwargs.get("embedding"))
        if predictions is None:
            predictions = ensemble or kwargs.get("predictions") or kwargs.get("ensemble_predictions") or kwargs.get("models_predictions")

        details: dict[str, Any] = {}
        scores: list[float] = []
        methods: list[str] = []

        s_emb = self._score_embedding(embedding)
        if s_emb is not None:
            scores.append(s_emb)
            methods.append("embedding")
            details["embedding_score"] = s_emb

        s_conf = self._score_confidence(confidence, probabilities)
        if s_conf is not None:
            scores.append(s_conf)
            methods.append("confidence")
            details["confidence_score"] = s_conf

        s_ens = self._score_ensemble(predictions)
        if s_ens is not None:
            scores.append(s_ens)
            methods.append("ensemble")
            details["ensemble_score"] = s_ens

        if scores:
            score = float(max(scores))
            method = "+".join(methods) if len(methods) > 1 else methods[0]
        else:
            score = 0.0
            method = "none"
            details["note"] = "sin señales disponibles; score=0 por defecto"

        is_ood = bool(score >= self.threshold)
        msg = _message_for(score, self.threshold, is_ood)
        return OODSignal(
            score=_clip01(score),
            is_ood=is_ood,
            threshold=self.threshold,
            method=method,
            details=details,
            message=msg,
            available=True,
        )

    def __call__(self, *args: Any, **kwargs: Any) -> OODSignal:
        if args and "embedding" not in kwargs and "classification" not in kwargs and "confidence" not in kwargs:
            kwargs = dict(kwargs, embedding=args[0])
        return self.detect(**kwargs)


def detect_ood(
    embedding: Any = None,
    classification: Any = None,
    confidence: Any = None,
    probabilities: Any = None,
    predictions: Any = None,
    threshold: float = DEFAULT_THRESHOLD,
    reference_embeddings: Any = None,
    **kwargs: Any,
) -> OODSignal:
    detector = OODDetector(threshold=threshold, reference_embeddings=reference_embeddings)
    return detector.detect(
        embedding=embedding,
        classification=classification,
        confidence=confidence,
        probabilities=probabilities,
        predictions=predictions,
        **kwargs,
    )


def ood_score(*a: Any, **kw: Any) -> OODSignal:
    return detect_ood(*a, **kw)


def is_out_of_domain(*a: Any, **kw: Any) -> bool:
    return detect_ood(*a, **kw).is_ood


def compute_ood(*a: Any, **kw: Any) -> OODSignal:
    return detect_ood(*a, **kw)


def ood_signal(*a: Any, **kw: Any) -> OODSignal:
    return detect_ood(*a, **kw)
