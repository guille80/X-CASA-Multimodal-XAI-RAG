"""CASA_Kinematics.py

Cálculo de los parámetros cinemáticos estándar de un sistema CASA (Computer-Assisted
Sperm Analysis), siguiendo las definiciones habituales en la literatura (WHO Laboratory
Manual; Mortimer, 1997; Amann & Waberski, 2014):

    VCL  - Curvilinear velocity   (velocidad a lo largo de la trayectoria real)
    VSL  - Straight-line velocity (velocidad en línea recta, origen -> destino)
    VAP  - Average path velocity  (velocidad a lo largo de la trayectoria suavizada)
    LIN  - Linearity  = VSL / VCL
    STR  - Straightness = VSL / VAP
    WOB  - Wobble = VAP / VCL
    ALH  - Amplitude of lateral head displacement (desviación lateral pico a pico)
    BCF  - Beat-cross frequency (cruces de la trayectoria real sobre la suavizada / s)

Este módulo EXTIENDE la lógica de `calculate_speed()` en Velocidades.ipynb, que
solo calculaba VCL (y de forma aproximada: promediaba las distancias entre
detecciones consecutivas del track y multiplicaba por fps al final, en vez de
dividir cada segmento por el tiempo realmente transcurrido). Aquí se corrige
ese punto: solo se usan segmentos con salto de un frame exacto (frame_idx
consecutivo) para las magnitudes de camino real, y se documenta cuántos
segmentos se han descartado por huecos de detección.

Entrada esperada — igual que la que ya produce `track_sperm()`:
    track: list[(frame_idx: int, bbox: array-like[4])]
           bbox = [x_center, y_center, width, height] en coordenadas YOLO
           normalizadas (0-1 respecto a la anchura/altura de la imagen), tal y
           como se guardan en los ficheros `labels_ftid` de VISEM-Tracking.

Calibración a unidades físicas (µm/s):
    VISEM-Tracking (Thambawita et al., 2023, Scientific Data,
    https://doi.org/10.1038/s41597-023-02173-4) documenta resolución 640x480 px,
    ~45-50 fps y objetivo 400x, pero NO publica el tamaño de píxel en µm. Por
    tanto, sin una calibración adicional (p. ej. con un micrómetro objeto o el
    dato de la cámara/óptica usada) los parámetros solo pueden expresarse en
    unidades normalizadas o en px/s, NO en µm/s. Esto es una limitación real del
    dataset, no del código: `compute_casa_parameters` acepta opcionalmente
    `um_per_px_x` / `um_per_px_y`; si no se proporcionan, se devuelven las
    magnitudes en unidades normalizadas por segundo y `calibrated=False`.
"""

from __future__ import annotations

# from typing import Optional, Tuple
from collections.abc import Sequence
from dataclasses import asdict, dataclass

# from typing import Optional, Sequence, Tuple
# from typing import Optional, Tuple
# from typing import Optional
import numpy as np


@dataclass
class CASAParameters:
    sperm_id: str
    n_frames_detected: int
    n_valid_segments: int
    n_gaps_discarded: int
    duration_s: float
    VCL: float
    VSL: float
    VAP: float
    # LIN: Optional[float]
    # STR: Optional[float]
    # WOB: Optional[float]
    LIN: float | None
    STR: float | None
    WOB: float | None
    ALH: float
    ALH_max: float
    BCF: float
    units: str
    calibrated: bool


def _sort_track(track: Sequence[tuple[int, np.ndarray]]) -> list:
    return sorted(track, key=lambda item: item[0])


def track_to_positions(
    track: Sequence[tuple[int, np.ndarray]],
    image_width_px: float = 640,
    image_height_px: float = 480,
    um_per_px_x: float | None = None,
    um_per_px_y: float | None = None,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Convierte un track (frame_idx, bbox normalizado) en posiciones ordenadas.

    Devuelve (frame_idxs, positions[N,2], calibrated). Las posiciones están en
    micrómetros si se dan los factores de calibración; si no, en píxeles.
    """
    track = _sort_track(track)
    frame_idxs = np.array([f for f, _ in track], dtype=np.int64)
    bboxes = np.array([np.asarray(b, dtype=np.float64) for _, b in track])

    x_px = bboxes[:, 0] * image_width_px
    y_px = bboxes[:, 1] * image_height_px

    calibrated = um_per_px_x is not None and um_per_px_y is not None
    if calibrated:
        x = x_px * um_per_px_x  # type: ignore[operator]
        y = y_px * um_per_px_y  # type: ignore[operator]
    else:
        x, y = x_px, y_px

    return frame_idxs, np.stack([x, y], axis=1), calibrated


def _consecutive_segments(frame_idxs: np.ndarray, positions: np.ndarray):
    """Solo segmentos entre detecciones en frames consecutivos (delta==1).

    Un salto (delta>1) implica que el espermatozoide no fue detectado en uno o
    más frames intermedios: incluir ese segmento en VCL infla artificialmente
    la longitud de camino real recorrida por frame, así que se descarta
    (limitación explícita del tracking, no interpolación silenciosa).
    """
    deltas = np.diff(frame_idxs)
    valid = deltas == 1
    seg_vectors = np.diff(positions, axis=0)[valid]
    seg_lengths = np.linalg.norm(seg_vectors, axis=1)
    return seg_lengths, int(valid.sum()), int((~valid).sum())


def _moving_average(positions: np.ndarray, window: int) -> np.ndarray:
    """Suavizado por media móvil centrada (usado para VAP/ALH/BCF), con
    reflexión en los bordes para no perder muestras en los extremos del track."""
    if window <= 1 or len(positions) < 3:
        return positions.copy()
    window = min(
        window, len(positions) if len(positions) % 2 == 1 else len(positions) - 1
    )
    if window < 3:
        return positions.copy()
    pad = window // 2
    padded = np.pad(positions, ((pad, pad), (0, 0)), mode="reflect")
    kernel = np.ones(window) / window
    smoothed = np.stack(
        [
            np.convolve(padded[:, dim], kernel, mode="valid")
            for dim in range(positions.shape[1])
        ],
        axis=1,
    )
    return smoothed


def compute_casa_parameters(
    sperm_id: str,
    track: Sequence[tuple[int, np.ndarray]],
    fps: float,
    image_width_px: float = 640,
    image_height_px: float = 480,
    um_per_px_x: float | None = None,  # type: ignore[operator]
    um_per_px_y: float | None = None,  # type: ignore[operator]
    smooth_window: int = 5,
) -> CASAParameters:
    """Calcula el conjunto completo de parámetros cinemáticos CASA para un track.

    Sustituye/extiende a `calculate_speed()` (que solo devolvía un VCL
    aproximado). Requiere >=3 detecciones para poder suavizar la trayectoria;
    con menos, VAP/LIN/STR/WOB/ALH/BCF se devuelven como NaN/0 y solo se
    informa VCL/VSL.
    """
    frame_idxs, positions, calibrated = track_to_positions(
        track, image_width_px, image_height_px, um_per_px_x, um_per_px_y
    )
    n = len(frame_idxs)
    units = "um/s" if calibrated else "px/s"

    if n < 2:
        return CASAParameters(
            sperm_id,
            n,
            0,
            0,
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            units,
            calibrated,
        )

    seg_lengths, n_valid, n_gaps = _consecutive_segments(frame_idxs, positions)
    duration_s = (
        (frame_idxs[-1] - frame_idxs[0]) / fps
        if frame_idxs[-1] > frame_idxs[0]
        else 1.0 / fps
    )

    vcl = float(seg_lengths.sum() / duration_s) if n_valid > 0 else 0.0
    vsl = float(np.linalg.norm(positions[-1] - positions[0]) / duration_s)

    if n < 3:
        return CASAParameters(
            sperm_id,
            n,
            n_valid,
            n_gaps,
            duration_s,
            vcl,
            vsl,
            vcl,
            None,
            None,
            None,
            0.0,
            0.0,
            0.0,
            units,
            calibrated,
        )

    smoothed = _moving_average(positions, smooth_window)
    smooth_seg_vectors = np.diff(smoothed, axis=0)
    smooth_path_length = float(np.linalg.norm(smooth_seg_vectors, axis=1).sum())
    vap = smooth_path_length / duration_s

    lin = vsl / vcl if vcl > 0 else None
    str_ = vsl / vap if vap > 0 else None
    wob = vap / vcl if vcl > 0 else None

    lateral_dev = np.linalg.norm(positions - smoothed, axis=1)
    # Convención habitual: ALH pico a pico ~ 2 x desviación lateral media
    alh_mean = float(2 * lateral_dev.mean())
    alh_max = float(2 * lateral_dev.max())

    # BCF: cruces de signo de la desviación lateral (proyectada sobre un eje
    # perpendicular local aproximado por la componente ortogonal al segmento
    # suavizado) dividido por la duración total.
    # GBR: Se cambia la forma de calcular el productor cruzado para evitar el uso de np.cross,
    # que quedó obsoleto a partir de NumPy 2.5 que puede ser menos eficiente y más propenso
    # a errores de forma en arrays 2D.
    # La nueva implementación calcula el producto cruzado de manera explícita para cada
    # par de vectores.
    # perp_signed = np.cross(
    #     np.diff(smoothed, axis=0, prepend=smoothed[:1]), positions - smoothed
    # )

    a = np.diff(smoothed, axis=0, prepend=smoothed[:1])  # vector de dirección
    b = positions - smoothed  # vector de desplazamiento
    perp_signed = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]

    sign_changes = np.sum(np.diff(np.sign(perp_signed)) != 0)
    bcf = float(sign_changes / duration_s)

    return CASAParameters(
        sperm_id=sperm_id,
        n_frames_detected=n,
        n_valid_segments=n_valid,
        n_gaps_discarded=n_gaps,
        duration_s=float(duration_s),
        VCL=vcl,
        VSL=vsl,
        VAP=vap,
        LIN=lin,
        STR=str_,
        WOB=wob,
        ALH=alh_mean,
        ALH_max=alh_max,
        BCF=bcf,
        units=units,
        calibrated=calibrated,
    )


# ---------------------------------------------------------------------------
# Autovalidación con una trayectoria sintética (sin datos reales necesarios).
# Un espermatozoide idealizado con progresión rectilínea + oscilación lateral
# senoidal es el caso de prueba estándar para verificar implementaciones CASA:
# se conocen de antemano el orden de magnitud de ALH (amplitud de la senoide)
# y de BCF (frecuencia de oscilación), y las desigualdades VCL >= VAP >= VSL,
# 0 <= LIN <= STR <= 1 <= 1/WOB deben cumplirse siempre.
# ---------------------------------------------------------------------------
def _self_test(verbose: bool = True):
    fps = 50.0
    n_frames = 150
    forward_speed_px_s = 40.0  # avance neto a lo largo del eje X
    lateral_amplitude_px = 6.0
    oscillation_freq_hz = 4.0

    t = np.arange(n_frames) / fps
    x = forward_speed_px_s * t
    y = lateral_amplitude_px * np.sin(2 * np.pi * oscillation_freq_hz * t)
    track = [
        (i, np.array([x[i] / 640.0, y[i] / 480.0 + 0.5, 0.02, 0.02]))
        for i in range(n_frames)
    ]

    params = compute_casa_parameters(
        "synthetic_test",
        track,
        fps=fps,
        image_width_px=640,
        image_height_px=480,
        smooth_window=9,
    )

    checks = {
        "VCL > 0": params.VCL > 0,
        "VSL <= VCL": params.VSL <= params.VCL * 1.02,
        "VAP <= VCL": params.VAP <= params.VCL * 1.02,
        "VSL <= VAP (aprox, con margen)": params.VSL <= params.VAP * 1.05,
        "0 <= LIN <= 1": params.LIN is not None and 0 <= params.LIN <= 1,
        "0 <= STR <= 1": params.STR is not None and 0 <= params.STR <= 1,
        "0 <= WOB <= 1": params.WOB is not None and 0 <= params.WOB <= 1,
        "LIN <= STR": params.LIN <= params.STR + 1e-6,  # type: ignore[operator]
        f"ALH ~ amplitud senoide ({lateral_amplitude_px} px, orden de magnitud)": 0.3
        * lateral_amplitude_px
        <= params.ALH
        <= 3 * lateral_amplitude_px,
        f"BCF ~ frecuencia oscilación ({oscillation_freq_hz} Hz, orden de magnitud)": 0.3
        * oscillation_freq_hz
        <= params.BCF
        <= 3 * oscillation_freq_hz,
    }

    if verbose:
        print("=== CASA_Kinematics: autovalidación con trayectoria sintética ===")
        print(f"Parámetros calculados: {asdict(params)}")
        print()
        all_ok = True
        for check, ok in checks.items():
            print(f"  [{'OK' if ok else 'FALLO'}] {check}")
            all_ok = all_ok and ok
        print()
        print(
            "RESULTADO GLOBAL:",
            "OK - todas las comprobaciones pasan" if all_ok else "FALLO",
        )
    return params, checks


if __name__ == "__main__":
    _self_test()
