#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Buscador y diagnostico visual de la clasificacion GIWAXS 1.1 no_evaluada.

Uso en terminal (cada filtro es COLUMNA=VALOR):
    python diagnostico_visual_v1_1.py --n 5 --semilla 42 A3_presencia=indeterminado
    python diagnostico_visual_v1_1.py --n 5 --semilla 17 A3_presencia=indeterminado A5_orientacion=ecuatorial
    python diagnostico_visual_v1_1.py --n 3 --semilla 42 --csv /ruta/clasificacion_familias_radiales.csv A4_distribucion=no_evaluada
    python diagnostico_visual_v1_1.py --archivos d1620_3_10_000_0004 d2420_10_1_000_0003 --fondo-angular

Uso desde una consola Python o un notebook:
    from diagnostico_visual_v1_1 import mostrar_diagnosticos
    figuras = mostrar_diagnosticos(
        n=5, semilla=42,
        A3_presencia="indeterminado",
        A5_orientacion="ecuatorial",
    )

Uso con Run de PyCharm:
    Editar CSV_PATH, N, SEMILLA y FILTROS en CONFIGURACION PRINCIPAL.
    Para nombres concretos, rellenar ARCHIVOS. Se aceptan nombres con o sin
    rayonix_ y .edf. Se muestran todos, en el orden indicado; N y SEMILLA
    solo controlan el modo aleatorio. ARCHIVOS ignora los FILTROS por defecto.
    FONDO_ANGULAR=True abre una figura adicional por EDF con banda, fondo local
    por angulo y diferencia, manteniendo el diagnostico habitual.
    Los filtros escritos en terminal reemplazan FILTROS; no se mezclan con ellos.
    --sin-filtros permite seleccionar al azar entre todo el CSV.

Comportamiento:
- TODOS los filtros se combinan mediante AND, sin relajarlos nunca.
- No se consulta el CSV de estadisticos: se necesita el CSV por imagen.
- El muestreo es sin reemplazo, ordenado de forma estable antes de usar la semilla.
  La misma semilla, los mismos filtros y los mismos datos dan la misma seleccion.
- Sin coincidencias: ValueError. Columna, valor o sintaxis erroneos: ValueError.
- Un nombre solicitado inexistente, ambiguo o repetido produce ValueError.
  Los filtros de terminal explicitos tambien se exigen a todos los archivos
  pedidos; nunca se sustituyen por otras imagenes.
- Si hay menos de n coincidencias: se avisa y se muestran todas, sin repetir.
- Las rutas se leen de 'ruta'. --raw-dir permite localizar EDF trasladados a otra
  carpeta RAW, conservando la estructura de subcarpetas o colocandolos directamente.
- Se muestran las cinco familias de cada EDF: imagen con bandas, tabla de
  etiquetas del CSV y tres perfiles por familia: radial global, radial del
  sector con mayor SNR y angular corregido, todos calculados con la 1.1.
- El perfil sectorial incluye sus limites angulares, SNR y contraste. Se usa
  el mismo sector que interviene en el veto de no_detectado; no necesariamente
  coincide con el sector que confirma una deteccion. El contraste se muestra
  en porcentaje en los dos perfiles radiales, sin cambiar su calculo.
- La cabecera tiene una imagen EDF ampliada, una tabla de celdas y una zona
  independiente para notas y avisos; no se superponen con las clasificaciones.
- Los perfiles se recalculan solo para los EDF seleccionados, con una copia de
  las funciones y constantes de la 1.1 no_evaluada. No requiere importar otro .py.
- Si una etiqueta recalculada difiere del CSV se avisa en consola y en la figura.
  La seleccion y las etiquetas de la tabla siguen siendo las del CSV.
- Se abren n figuras y plt.show(block=True) mantiene las ventanas abiertas.
  --una-a-una permite cerrar cada figura para pasar a la siguiente.
- NO guarda PNG, PDF, nuevos CSV ni cambios en el CSV original.
- Requiere una sesion grafica de escritorio, PyCharm o un notebook. Si Matplotlib
  usa un backend sin visualizacion, lanza RuntimeError en lugar de guardar imagenes.

Dependencias: fabio, numpy, scipy, pandas y matplotlib (entorno giwaxs-workflow).
"""
from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from numbers import Integral
from typing import Mapping

import matplotlib

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
# =============================================================================
# CONFIGURACION PRINCIPAL
# =============================================================================

RAW_DIR = Path("/home/mgarcia/2026-Aurora_IA_Scattering/RAW")
CSV_PATH = (
    RAW_DIR / "clasificacion_familias_radiales_v1_1_no_evaluada"
    / "clasificacion_familias_radiales.csv"
)
# Valores usados al pulsar Run en PyCharm sin argumentos de terminal.
N = 100
SEMILLA = 42
FILTROS = {}
# Todos los filtros de este diccionario deben cumplirse simultaneamente.
# A1_presencia=indeterminado no tiene coincidencias en el lote actual.

# Dejar [] para buscar al azar. Para los dos ejemplos actuales:
# ARCHIVOS = ["d1620_3_10_000_0004", "d2420_10_1_000_0003"]
ARCHIVOS = ["d2420_10_1_002_0002", "d2420_03_1_002_0004"]
ARCHIVOS = [
    "d2405_01_3_003_0002",
    "d0820_10_10_002_0001",
    "d0805_5_03_002_0003",
    "d2420_10_1_002_0002",
    "d1605_01_1_003_0002",
    "d0820_5_3_001_0001",
    "d0805_10_01_000_0000",
    "d1605_01_1_003_0001",
    "d1605_01_03_002_0003",
    "d2405_5_1_001_0004",
    "d2420_003_03_003_0002",
    "d2412_03_10_003_0002",
    "d0805_3_3_000_0004",
    "d2412_3_01_003_0004",
    "d0820_3_1_001_0001",
]
ARCHIVOS = [
    "d1605_3_5_003_0002",       # 9 etiquetas discrepantes
    "d0812_3_3_002_0002",       # 7
    "d0805_03_10_000_0004",     # 6
    "d1612_03_1_002_0002",      # 6
    "d0805_03_10_003_0002",     # 6
    "d1612_03_1_000_0000",      # 6
    "d2412_01_3_001_0003",      # 5
    "d0820_1_10_001_0000",      # 5
    "d0820_1_03_001_0001",      # 5
    "d0812_3_03_002_0003",      # 3
    "d1605_3_1_003_0002",       # 3
    "d0812_01_01_001_0002",     # 3
    "d0805_03_5_000_0004",      # 3
    "d0820_03_5_003_0001",      # 3
    "d1605_3_3_001_0002",       # 3
]
FONDO_ANGULAR = False

BACKEND = None  # automatico; se puede elegir "TkAgg" o "QtAgg"
UNA_A_UNA = False  # True: cerrar la figura actual para abrir la siguiente
SCRIPT_VERSION = "1.1"

CENTER_X = 119.0
CENTER_Y = 2702.0

RING_FAMILIES = {
    "A1": (119.9, 146.5),
    "A2": (251.3, 282.1),
    "A3": (388.7, 421.2),
    "A4": (485.7, 516.8),
    "A5": (574.0, 603.9),
}

# chi = 0: vertical hacia abajo; chi = 90: horizontal hacia la derecha.
ANGLE_MIN = 0.0
ANGLE_MAX = 88.0
ANGLE_BIN_WIDTH = 1.0

# Fondo radial local: a cada lado de la familia se deja un hueco y se toma una
# franja de control. No se elimina la componente isotropica dentro de la banda.
BACKGROUND_GAP_PX = 4.0
BACKGROUND_WIDTH_PX = 14.0

# Imagen usada solo para detectar estructura radial. La cuantificacion angular
# se hace con los datos originales tras sustituir exclusivamente picos aislados.
MEDIAN_FILTER_SIZE = 3
HOT_PIXEL_RATIO = 5.0
HOT_PIXEL_OFFSET = 20.0

# Deteccion de anillo. Se exigen simultaneamente significacion frente al ruido
# radial y contraste frente al fondo local.
DETECTED_GLOBAL_SNR = 6.0
DETECTED_SECTOR_SNR = 7.0
DETECTED_MIN_CONTRAST = 0.06
DETECTED_MIN_SECTOR_FRACTION = 1.0 / 22.0  # al menos un sector de 4 grados

COARSE_ANGLE_WIDTH_DEG = 4.0

# Isotropia aparente. Los dos indicadores evitan declarar anisotropia por una
# variacion estadisticamente detectable pero despreciable, o por una variacion
# grande en un perfil demasiado ruidoso.
ANISOTROPY_MIN_SNR = 8.0
ANISOTROPY_MIN_INDEX = 1
ISOTROPY_MAX_INDEX = 0.6

# Orientacion de un maximo angular.
MERIDIONAL_MAX_DEG = 20.0
EQUATORIAL_MIN_DEG = 68.0
PEAK_MIN_SEPARATION_DEG = 15.0
SECONDARY_PEAK_MIN_RATIO = 0.35
PEAK_MIN_PROMINENCE_FRACTION = 0.15
PEAK_MIN_PROMINENCE_SNR = 3.0

# Escala de color identica a la figura de referencia.
DISPLAY_PERCENTILE = 99.7

# Columnas categoricas que se pueden utilizar como filtros exactos.
VARIABLES_CATEGORICAS = (
    "presencia", "distribucion", "orientacion", "motivo_indeterminacion"
)


@dataclass(frozen=True)
class Geometry:
    """Geometria polar precalculada para una forma de imagen concreta."""

    image_shape: tuple[int, int]
    row_slice: slice
    col_slice: slice
    radius: np.ndarray
    angle_deg: np.ndarray
    radial_index: np.ndarray
    angular_index: np.ndarray
    geometry_mask: np.ndarray
    n_radial_bins: int
    n_angular_bins: int


@dataclass
class PolarData:
    """Sumas, cuadrados y recuentos por celda de 1 px x 1 grado."""

    sums: np.ndarray
    sums_sq: np.ndarray
    counts: np.ndarray


# =============================================================================
# ARCHIVOS Y CARGA
# =============================================================================


def load_edf(edf_path: Path) -> tuple[np.ndarray, dict]:
    """Carga un EDF bidimensional como float32 y devuelve tambien su header."""
    edf = fabio.open(str(edf_path))
    image = np.asarray(edf.data, dtype=np.float32)
    if image.ndim != 2:
        raise ValueError(f"{edf_path.name}: shape no bidimensional {image.shape}")
    return image, dict(edf.header)


def header_float(header: dict, key: str) -> float:
    """Convierte un campo del header a float; devuelve NaN si no es posible."""
    try:
        return float(header[key])
    except (KeyError, TypeError, ValueError):
        return float("nan")


# =============================================================================
# GEOMETRIA Y LIMPIEZA MINIMA
# =============================================================================


def build_geometry(image_shape: tuple[int, int]) -> Geometry:
    """Precalcula la porcion del detector que contiene las cinco familias."""
    height, width = image_shape
    if not (0 <= CENTER_X < width and 0 <= CENTER_Y < height):
        raise ValueError(
            f"Centro ({CENTER_X}, {CENTER_Y}) fuera de una imagen {image_shape}."
        )

    maximum_radius = (
        max(r_max for _, r_max in RING_FAMILIES.values())
        + BACKGROUND_GAP_PX
        + BACKGROUND_WIDTH_PX
        + 3.0
    )
    minimum_radius = max(
        0.0,
        min(r_min for r_min, _ in RING_FAMILIES.values())
        - BACKGROUND_GAP_PX
        - BACKGROUND_WIDTH_PX
        - 3.0,
    )

    row_start = max(0, int(math.floor(CENTER_Y - maximum_radius)))
    row_stop = min(height, int(math.ceil(CENTER_Y + 2.0)))
    col_start = max(0, int(math.floor(CENTER_X - 2.0)))
    col_stop = min(width, int(math.ceil(CENTER_X + maximum_radius)))

    row_slice = slice(row_start, row_stop)
    col_slice = slice(col_start, col_stop)
    yy, xx = np.indices(
        (row_stop - row_start, col_stop - col_start), dtype=np.float32
    )
    yy += np.float32(row_start)
    xx += np.float32(col_start)

    dx = xx - np.float32(CENTER_X)
    dy = np.float32(CENTER_Y) - yy
    radius = np.sqrt(dx * dx + dy * dy)
    angle_deg = np.degrees(np.arctan2(dx, dy))

    n_radial_bins = int(math.ceil(maximum_radius)) + 1
    n_angular_bins = int(round((ANGLE_MAX - ANGLE_MIN) / ANGLE_BIN_WIDTH))
    radial_index = np.floor(radius).astype(np.int32)
    angular_index = np.floor((angle_deg - ANGLE_MIN) / ANGLE_BIN_WIDTH).astype(
        np.int16
    )

    geometry_mask = (
        (radius >= minimum_radius)
        & (radius < maximum_radius)
        & (angle_deg >= ANGLE_MIN)
        & (angle_deg < ANGLE_MAX)
        & (radial_index >= 0)
        & (radial_index < n_radial_bins)
        & (angular_index >= 0)
        & (angular_index < n_angular_bins)
    )
    return Geometry(
        image_shape=image_shape,
        row_slice=row_slice,
        col_slice=col_slice,
        radius=radius,
        angle_deg=angle_deg,
        radial_index=radial_index,
        angular_index=angular_index,
        geometry_mask=geometry_mask,
        n_radial_bins=n_radial_bins,
        n_angular_bins=n_angular_bins,
    )


def replace_isolated_hot_pixels(
    image_roi: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Sustituye valores extremos por la mediana local 3x3."""
    local_median = median_filter(
        image_roi, size=3, mode="nearest"
    )

    relative_limit = (
        HOT_PIXEL_RATIO * local_median + HOT_PIXEL_OFFSET
    )

    hot_mask = (
        np.isfinite(image_roi)
        & (image_roi > relative_limit)
    )

    cleaned = image_roi.copy()
    cleaned[hot_mask] = local_median[hot_mask]

    return cleaned, int(hot_mask.sum())

def polar_bin(image_roi: np.ndarray, valid_mask: np.ndarray, geom: Geometry) -> PolarData:
    """Acumula una ROI en una malla polar sin remuestrear la imagen completa."""
    use = geom.geometry_mask & valid_mask & np.isfinite(image_roi)
    flat_index = (
        geom.radial_index[use] * geom.n_angular_bins + geom.angular_index[use]
    )
    values = image_roi[use].astype(np.float64, copy=False)
    size = geom.n_radial_bins * geom.n_angular_bins
    sums = np.bincount(flat_index, weights=values, minlength=size)
    sums_sq = np.bincount(flat_index, weights=values * values, minlength=size)
    counts = np.bincount(flat_index, minlength=size)
    shape = (geom.n_radial_bins, geom.n_angular_bins)
    return PolarData(
        sums=sums.reshape(shape),
        sums_sq=sums_sq.reshape(shape),
        counts=counts.reshape(shape),
    )


def safe_divide(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    result = np.full(np.broadcast_shapes(numerator.shape, denominator.shape), np.nan)
    np.divide(numerator, denominator, out=result, where=denominator > 0)
    return result


def robust_mad(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return float("nan")
    median = np.median(values)
    return float(1.4826 * np.median(np.abs(values - median)))


def radial_indices(r_min: float, r_max: float, n_bins: int) -> np.ndarray:
    centers = np.arange(n_bins, dtype=np.float64) + 0.5
    return np.flatnonzero((centers >= r_min) & (centers <= r_max))


def range_stats_by_angle(
    polar: PolarData, r_min: float, r_max: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Media, error estandar y numero de pixeles por angulo en una franja."""
    index = radial_indices(r_min, r_max, polar.sums.shape[0])
    sums = np.sum(polar.sums[index], axis=0)
    sums_sq = np.sum(polar.sums_sq[index], axis=0)
    counts = np.sum(polar.counts[index], axis=0)
    mean = safe_divide(sums, counts)
    variance = safe_divide(sums_sq, counts) - mean * mean
    variance = np.maximum(variance, 0.0)
    standard_error = np.sqrt(safe_divide(variance, counts))
    return mean, standard_error, counts


def radial_mean(polar: PolarData, angle_start: int = 0, angle_stop: int | None = None):
    """Perfil radial medio por pixel en un intervalo de bins angulares."""
    if angle_stop is None:
        angle_stop = polar.sums.shape[1]
    sums = np.sum(polar.sums[:, angle_start:angle_stop], axis=1)
    counts = np.sum(polar.counts[:, angle_start:angle_stop], axis=1)
    return safe_divide(sums, counts), counts


# =============================================================================
# FONDO LOCAL Y DETECCION RADIAL
# =============================================================================


def control_ranges(r_min: float, r_max: float) -> tuple[tuple[float, float], tuple[float, float]]:
    inner = (
        r_min - BACKGROUND_GAP_PX - BACKGROUND_WIDTH_PX,
        r_min - BACKGROUND_GAP_PX,
    )
    outer = (
        r_max + BACKGROUND_GAP_PX,
        r_max + BACKGROUND_GAP_PX + BACKGROUND_WIDTH_PX,
    )
    return inner, outer


def robust_linear_background(
    radii: np.ndarray,
    profile: np.ndarray,
    inner: tuple[float, float],
    outer: tuple[float, float],
) -> np.ndarray:
    """Ajusta fondo lineal a las franjas laterales con sigma clipping robusto."""
    side_mask = (
        ((radii >= inner[0]) & (radii <= inner[1]))
        | ((radii >= outer[0]) & (radii <= outer[1]))
    ) & np.isfinite(profile)
    x = radii[side_mask]
    y = profile[side_mask]
    if x.size < 4:
        return np.full_like(radii, np.nan)

    keep = np.ones(x.size, dtype=bool)
    for _ in range(4):
        coefficients = np.polyfit(x[keep], y[keep], deg=1)
        residual = y - np.polyval(coefficients, x)
        scale = robust_mad(residual[keep])
        if not np.isfinite(scale) or scale <= 0:
            break
        new_keep = np.abs(residual) <= 3.5 * scale
        if new_keep.sum() < 4 or np.array_equal(new_keep, keep):
            break
        keep = new_keep
    coefficients = np.polyfit(x[keep], y[keep], deg=1)
    return np.polyval(coefficients, radii)


def radial_detection_metrics(
    polar: PolarData, r_min: float, r_max: float
) -> dict:
    """Busca un pico radial global y picos locales en sectores de 4 grados."""
    radii = np.arange(polar.sums.shape[0], dtype=np.float64) + 0.5
    inner, outer = control_ranges(r_min, r_max)
    target_mask = (radii >= r_min) & (radii <= r_max)
    side_mask = (
        ((radii >= inner[0]) & (radii <= inner[1]))
        | ((radii >= outer[0]) & (radii <= outer[1]))
    )

    def metrics_for_angles(start: int, stop: int) -> dict:
        profile, _ = radial_mean(polar, start, stop)
        background = robust_linear_background(radii, profile, inner, outer)
        residual = profile - background
        finite_residual = np.where(np.isfinite(residual), residual, 0.0)
        smoothed = gaussian_filter1d(finite_residual, sigma=1.2, mode="nearest")
        noise = robust_mad(residual[side_mask])
        if not np.isfinite(noise) or noise <= 1e-12:
            noise = float(np.nanstd(residual[side_mask]))
        noise = max(noise, 1e-12)

        target_indices = np.flatnonzero(target_mask)
        local_index = target_indices[int(np.argmax(smoothed[target_indices]))]
        amplitude = float(smoothed[local_index])
        local_background = float(background[local_index])
        contrast = amplitude / max(abs(local_background), 1.0)
        return {
            "snr": amplitude / noise,
            "contrast": contrast,
            "peak_r": float(radii[local_index]),
            "amplitude": amplitude,
            "noise": noise,
            "profile": profile,
            "background": background,
            "residual": residual,
            "smoothed": smoothed,
            # Metadatos de visualizacion; no intervienen en las decisiones.
            "angle_min_deg": ANGLE_MIN + start * ANGLE_BIN_WIDTH,
            "angle_max_deg": ANGLE_MIN + stop * ANGLE_BIN_WIDTH,
        }

    global_metrics = metrics_for_angles(0, polar.sums.shape[1])
    coarse_width = max(1, int(round(COARSE_ANGLE_WIDTH_DEG / ANGLE_BIN_WIDTH)))
    sector_metrics = []
    for start in range(0, polar.sums.shape[1], coarse_width):
        stop = min(start + coarse_width, polar.sums.shape[1])
        sector_metrics.append(metrics_for_angles(start, stop))

    sector_snr = np.array([item["snr"] for item in sector_metrics])
    sector_contrast = np.array([item["contrast"] for item in sector_metrics])
    sector_detected = (
        (sector_snr >= DETECTED_SECTOR_SNR)
        & (sector_contrast >= DETECTED_MIN_CONTRAST)
    )
    detected_fraction = float(np.mean(sector_detected))
    sector_best = sector_metrics[int(np.nanargmax(sector_snr))]

    global_detected = (
        global_metrics["snr"] >= DETECTED_GLOBAL_SNR
        and global_metrics["contrast"] >= DETECTED_MIN_CONTRAST
    )
    # El sector con mayor SNR puede tener poco contraste, mientras otro sector
    # cumple ambos criterios. La decision debe considerar TODOS los sectores.
    local_detected = bool(
        np.any(sector_detected)
        and detected_fraction >= DETECTED_MIN_SECTOR_FRACTION
    )
    if global_detected or local_detected:
        presence = "detectado"
    else:
        presence = "no_detectado"

    return {
        "presence": presence,
        "global": global_metrics,
        "best_sector": sector_best,
        "sector_fraction": detected_fraction,
    }


# =============================================================================
# PERFIL ANGULAR, ISOTROPIA Y ORIENTACION
# =============================================================================


def angular_signal_profile(
    polar: PolarData, r_min: float, r_max: float
) -> dict:
    """Resta por angulo un fondo interpolado desde las dos franjas laterales."""
    inner, outer = control_ranges(r_min, r_max)
    target_mean, target_se, target_count = range_stats_by_angle(polar, r_min, r_max)
    inner_mean, inner_se, _ = range_stats_by_angle(polar, *inner)
    outer_mean, outer_se, _ = range_stats_by_angle(polar, *outer)

    target_center = 0.5 * (r_min + r_max)
    inner_center = 0.5 * (inner[0] + inner[1])
    outer_center = 0.5 * (outer[0] + outer[1])
    outer_weight = (target_center - inner_center) / (outer_center - inner_center)
    inner_weight = 1.0 - outer_weight
    background = inner_weight * inner_mean + outer_weight * outer_mean
    background_se = np.sqrt(
        (inner_weight * inner_se) ** 2 + (outer_weight * outer_se) ** 2
    )
    signal = target_mean - background
    signal_se = np.sqrt(target_se * target_se + background_se * background_se)

    finite = np.isfinite(signal)
    if finite.sum() < 5:
        raise ValueError("Cobertura angular insuficiente para analizar la familia.")
    filled = signal.copy()
    filled[~finite] = np.interp(
        np.flatnonzero(~finite), np.flatnonzero(finite), signal[finite]
    )
    smooth = gaussian_filter1d(filled, sigma=2.0, mode="nearest")

    high_frequency_noise = robust_mad(filled - smooth)
    # La dispersion de todos los pixeles dentro de la banda incluye la propia
    # forma radial del pico y no debe interpretarse entera como ruido. Para la
    # media angular usamos el error de las franjas de fondo y una aproximacion
    # Poisson de la señal de la banda, ademas del ruido de alta frecuencia.
    poisson_like_se = np.sqrt(
        safe_divide(np.maximum(target_mean, 0.0), target_count)
    )
    propagated_noise = float(
        np.nanmedian(np.sqrt(background_se * background_se + poisson_like_se**2))
    )
    noise = max(
        high_frequency_noise if np.isfinite(high_frequency_noise) else 0.0,
        propagated_noise if np.isfinite(propagated_noise) else 0.0,
        1e-12,
    )

    p10, p90 = np.nanpercentile(smooth, [10.0, 90.0])
    robust_range = float(p90 - p10)
    positive_scale = max(float(np.nanmean(np.maximum(smooth, 0.0))), noise)
    anisotropy_index = robust_range / positive_scale
    anisotropy_snr = robust_range / noise

    return {
        "signal": signal,
        "smooth": smooth,
        "signal_se": signal_se,
        "noise": noise,
        "background": background,
        "target_count": target_count,
        "mean_signal": float(np.nanmean(signal)),
        "mean_background": float(np.nanmean(background)),
        "anisotropy_index": float(anisotropy_index),
        "anisotropy_snr": float(anisotropy_snr),
    }


def classify_distribution(profile_info: dict) -> str:
    if profile_info["anisotropy_index"] >= ANISOTROPY_MIN_INDEX:
        return "anisotropica"
    return "isotropica"


def peak_fwhm(
    smooth: np.ndarray, peak_index: int, baseline: float
) -> tuple[float, bool]:
    """Anchura a media altura; indica si queda cortada por 0 o 88 grados."""
    half_height = baseline + 0.5 * (smooth[peak_index] - baseline)
    left = peak_index
    while left > 0 and smooth[left] >= half_height:
        left -= 1
    right = peak_index
    while right < smooth.size - 1 and smooth[right] >= half_height:
        right += 1
    censored = left == 0 or right == smooth.size - 1
    width = max(0.0, (right - left) * ANGLE_BIN_WIDTH)
    return float(width), bool(censored)


def angular_peak_metrics(profile_info: dict) -> dict:
    smooth = np.asarray(profile_info["smooth"], dtype=np.float64)
    angles = ANGLE_MIN + (np.arange(smooth.size) + 0.5) * ANGLE_BIN_WIDTH
    baseline = float(np.nanpercentile(smooth, 10.0))
    excess = np.maximum(smooth - baseline, 0.0)
    maximum = float(np.max(excess))
    if maximum <= 0:
        return {
            "orientation": "indeterminada",
            "primary_angle": float("nan"),
            "peak_angles": [],
            "n_peaks": 0,
            "fwhm": float("nan"),
            "fwhm_censored": False,
            "detector_order": float("nan"),
        }

    prominence = max(
        PEAK_MIN_PROMINENCE_FRACTION * maximum,
        PEAK_MIN_PROMINENCE_SNR * profile_info["noise"],
    )
    # El padding permite detectar maximos situados en los extremos del arco.
    padded = np.concatenate(([0.0], excess, [0.0]))
    peaks_padded, properties = find_peaks(
        padded,
        prominence=prominence,
        distance=max(1, int(round(PEAK_MIN_SEPARATION_DEG / ANGLE_BIN_WIDTH))),
    )
    keep = (peaks_padded >= 1) & (peaks_padded <= excess.size)
    peaks = peaks_padded[keep] - 1
    prominences = properties["prominences"][keep]

    if peaks.size == 0:
        peaks = np.array([int(np.argmax(excess))])
        prominences = np.array([maximum])

    heights = excess[peaks]
    primary_pos = int(np.argmax(heights))
    primary_index = int(peaks[primary_pos])
    primary_height = float(heights[primary_pos])

    relevant = heights >= SECONDARY_PEAK_MIN_RATIO * primary_height
    relevant &= prominences >= prominence
    relevant_peaks = np.sort(peaks[relevant])
    peak_angles = [float(angles[index]) for index in relevant_peaks]

    is_mixed = False
    if relevant_peaks.size >= 2:
        separations = np.diff(relevant_peaks) * ANGLE_BIN_WIDTH
        is_mixed = bool(np.any(separations >= PEAK_MIN_SEPARATION_DEG))

    primary_angle = float(angles[primary_index])
    if is_mixed:
        orientation = "mixta"
    elif primary_angle <= MERIDIONAL_MAX_DEG:
        orientation = "meridional"
    elif primary_angle >= EQUATORIAL_MIN_DEG:
        orientation = "ecuatorial"
    else:
        orientation = "inclinada"

    fwhm, censored = peak_fwhm(smooth, primary_index, baseline)
    weights = excess
    if weights.sum() > 0:
        moment = 0.5 * (3.0 * np.cos(np.deg2rad(angles)) ** 2 - 1.0)
        detector_order = float(np.sum(weights * moment) / np.sum(weights))
    else:
        detector_order = float("nan")

    return {
        "orientation": orientation,
        "primary_angle": primary_angle,
        "peak_angles": peak_angles,
        "n_peaks": int(len(peak_angles)),
        "fwhm": fwhm,
        "fwhm_censored": censored,
        "detector_order": detector_order,
    }


# =============================================================================
# ANALISIS DE UNA IMAGEN Y TABLA ANCHA
# =============================================================================


def analyze_family(
    family: str,
    r_min: float,
    r_max: float,
    detection_polar: PolarData,
    quantification_polar: PolarData,
) -> tuple[dict, dict]:
    radial = radial_detection_metrics(detection_polar, r_min, r_max)
    angular = angular_signal_profile(quantification_polar, r_min, r_max)

    presence = radial["presence"]
    if presence == "detectado":
        distribution = classify_distribution(angular)
    else:
        distribution = "no_aplica" if presence == "no_detectado" else "no_evaluada"

    if distribution == "anisotropica":
        peaks = angular_peak_metrics(angular)
    else:
        peaks = {
            "orientation": (
                "no_evaluada"
                if distribution in ("indeterminada", "no_evaluada")
                else "no_aplica"
            ),
            "primary_angle": float("nan"),
            "peak_angles": [],
            "n_peaks": 0,
            "fwhm": float("nan"),
            "fwhm_censored": False,
            "detector_order": float("nan"),
        }

    # La causa se conserva en su etapa de origen; no_evaluada no crea un nuevo
    # motivo de indeterminacion ni borra el que bloqueo la clasificacion.
    reasons = []
    if presence == "indeterminado":
        reasons.append("presencia_no_concluyente")
    elif distribution == "indeterminada":
        if angular["anisotropy_snr"] < ANISOTROPY_MIN_SNR:
            reasons.append("snr_angular_bajo")
        if ISOTROPY_MAX_INDEX < angular["anisotropy_index"] < ANISOTROPY_MIN_INDEX:
            reasons.append("indice_en_zona_intermedia")
    elif peaks["orientation"] == "indeterminada":
        reasons.append("picos_angulares_no_resueltos")

    result = {
        f"{family}_presencia": presence,
        f"{family}_distribucion": distribution,
        f"{family}_orientacion": peaks["orientation"],
        f"{family}_motivo_indeterminacion": ";".join(reasons),
        f"{family}_r_pico_px": radial["global"]["peak_r"],
        f"{family}_snr_radial_global": radial["global"]["snr"],
        f"{family}_snr_radial_sector_max": radial["best_sector"]["snr"],
        f"{family}_contraste_radial": radial["global"]["contrast"],
        f"{family}_fraccion_angular_detectada": radial["sector_fraction"],
        f"{family}_indice_anisotropia": angular["anisotropy_index"],
        f"{family}_snr_anisotropia": angular["anisotropy_snr"],
        f"{family}_angulo_principal_deg": peaks["primary_angle"],
        f"{family}_angulos_picos_deg": ";".join(
            f"{angle:.1f}" for angle in peaks["peak_angles"]
        ),
        f"{family}_numero_picos_angulares": peaks["n_peaks"],
        f"{family}_fwhm_angular_deg": peaks["fwhm"],
        f"{family}_fwhm_censurada": peaks["fwhm_censored"],
        f"{family}_orden_detector": peaks["detector_order"],
        f"{family}_senal_media_corregida": angular["mean_signal"],
        f"{family}_fondo_medio": angular["mean_background"],
    }
    detail = {
        "family": family,
        "r_min": r_min,
        "r_max": r_max,
        "radial": radial,
        "angular": angular,
        "peaks": peaks,
        "result": result,
    }
    return result, detail


def analyze_edf(edf_path: Path, geometry: Geometry | None = None) -> tuple[dict, dict]:
    image, header = load_edf(edf_path)
    if geometry is None or image.shape != geometry.image_shape:
        geometry = build_geometry(image.shape)

    roi = image[geometry.row_slice, geometry.col_slice]
    valid = np.isfinite(roi) & (roi > 0)
    cleaned, n_hot = replace_isolated_hot_pixels(roi)
    detection_image = median_filter(cleaned, size=MEDIAN_FILTER_SIZE, mode="nearest")

    detection_polar = polar_bin(detection_image, valid, geometry)
    quantification_polar = polar_bin(cleaned, valid, geometry)

    row = {
        "archivo": edf_path.name,
        "ruta": str(edf_path),
        "monitor": header_float(header, "Monitor"),
        "exposure": header_float(header, "exposure"),
        "pixeles_calientes_sustituidos": n_hot,
        "estado_umbrales": "provisionales",
        "version_clasificador": SCRIPT_VERSION,
    }
    details = {}
    for family, (r_min, r_max) in RING_FAMILIES.items():
        family_result, family_detail = analyze_family(
            family,
            r_min,
            r_max,
            detection_polar,
            quantification_polar,
        )
        row.update(family_result)
        details[family] = family_detail

    return row, {
        "path": edf_path,
        "image": image,
        "roi": roi,
        "geometry": geometry,
        "families": details,
    }


# =============================================================================
# DIAGNOSTICOS
# =============================================================================


def add_ring_boundaries(axis, family: str, r_min: float, r_max: float) -> None:
    angles = np.deg2rad(np.linspace(ANGLE_MIN, ANGLE_MAX, 250))
    for radius, line_style in ((r_min, "--"), (r_max, "-")):
        x = CENTER_X + radius * np.sin(angles)
        y = CENTER_Y - radius * np.cos(angles)
        axis.plot(x, y, line_style, linewidth=0.8, label=None)
    mid = 0.5 * (r_min + r_max)
    label_angle = math.radians(45.0)
    axis.text(
        CENTER_X + mid * math.sin(label_angle),
        CENTER_Y - mid * math.cos(label_angle),
        family,
        fontsize=7,
        color="white",
        ha="center",
        va="center",
    )


def crear_figura_diagnostico(
    detail: dict,
    fila_csv: Mapping,
    titulo: str,
    *,
    aviso_diferencias: bool = False,
):
    """Construye en memoria el diagnostico completo A1-A5, sin escribir archivos."""
    image = detail["image"]
    geom: Geometry = detail["geometry"]
    roi = detail["roi"]
    positive = roi[np.isfinite(roi) & (roi >= 0)]
    vmax = float(np.percentile(positive, DISPLAY_PERCENTILE))
    linthresh = max(1.0, float(np.percentile(positive, 50.0)))

    # Una cabecera alta permite ampliar el EDF manteniendo la proporcion de
    # sus pixeles. La tabla y las notas tienen ejes distintos para que el
    # gestor de layout reserve espacio real a cada bloque al redimensionar.
    figure = plt.figure(figsize=(18, 15), constrained_layout=True)
    grid = figure.add_gridspec(6, 3, height_ratios=[4.8, 1, 1, 1, 1, 1])
    # La tabla y las notas comparten las dos columnas a la derecha del EDF.
    image_axis = figure.add_subplot(grid[0, 0])
    header_grid = grid[0, 1:].subgridspec(
        2, 1, height_ratios=[2.2, 1], hspace=0.08,
    )
    table_axis = figure.add_subplot(header_grid[0])
    notes_axis = figure.add_subplot(header_grid[1])

    image_axis.imshow(
        image,
        origin="lower",
        aspect="equal",
        cmap="inferno",
        norm=SymLogNorm(linthresh=linthresh, vmin=0.0, vmax=vmax),
    )
    for family, (r_min, r_max) in RING_FAMILIES.items():
        add_ring_boundaries(image_axis, family, r_min, r_max)
    image_axis.set_xlim(geom.col_slice.start, geom.col_slice.stop)
    image_axis.set_ylim(geom.row_slice.start, geom.row_slice.stop)
    image_axis.set_title("EDF y cinco bandas radiales", fontsize=11, pad=8)
    image_axis.set_xlabel("x [px]")
    image_axis.set_ylabel("y [px]")

    table_axis.axis("off")
    table_axis.set_title(
        "Clasificaciones del CSV", loc="left", fontsize=11,
        fontweight="bold", pad=8,
    )
    rows = []
    for family, item in detail["families"].items():
        result = {
            key: fila_csv.get(key, value)
            for key, value in item["result"].items()
        }
        rows.append([
            family,
            str(result[f"{family}_presencia"]),
            str(result[f"{family}_distribucion"]),
            str(result[f"{family}_orientacion"]),
        ])
    table = table_axis.table(
        cellText=rows,
        colLabels=["Familia", "Presencia", "Distribucion", "Orientacion"],
        colWidths=[0.12, 0.30, 0.30, 0.28],
        cellLoc="center",
        bbox=[0.0, 0.0, 1.0, 0.98],
    )
    table.set_fontsize(10)
    table.auto_set_font_size(True)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#d8dfe7")
        cell.set_linewidth(0.6)
        cell.PAD = 0.06
        if row == 0:
            cell.set_facecolor("#24364b")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor("#f0f4f8" if row % 2 else "white")
            cell.set_text_props(color="#24364b", weight="bold" if column == 0 else "normal")

    notes_axis.axis("off")
    notes = (
        "0 grados: meridional; 90 grados: ecuatorial.\n"
        "Sector: SNR maximo; puede diferir del que confirma presencia.\n"
        "Etiquetas: CSV; perfiles: 1.1. Umbrales provisionales. Sin guardar figuras."
    )
    if aviso_diferencias:
        notes += "\nAVISO: CSV y recalculo difieren; ver consola."
    notes_axis.text(
        0.0, 1.0, notes,
        transform=notes_axis.transAxes,
        fontsize=9,
        linespacing=1.35,
        va="top",
        color="darkred" if aviso_diferencias else "#465365",
    )

    angles = ANGLE_MIN + (
        np.arange(geom.n_angular_bins, dtype=np.float64) + 0.5
    ) * ANGLE_BIN_WIDTH
    radii = np.arange(geom.n_radial_bins, dtype=np.float64) + 0.5
    for row_index, (family, item) in enumerate(detail["families"].items(), start=1):
        radial_axis = figure.add_subplot(grid[row_index, 0])
        sector_axis = figure.add_subplot(grid[row_index, 1], sharex=radial_axis)
        angular_axis = figure.add_subplot(grid[row_index, 2])
        radial = item["radial"]["global"]
        sector = item["radial"]["best_sector"]
        inner, outer = control_ranges(item["r_min"], item["r_max"])
        view = (
            (radii >= inner[0] - 2.0)
            & (radii <= outer[1] + 2.0)
        )
        # Ambos perfiles usan los mismos limites radiales y sus respectivos
        # fondos. La escala vertical se ajusta a cada perfil para ver su forma.
        sector_title = (
            f"sector [{sector['angle_min_deg']:g}, {sector['angle_max_deg']:g}) "
            "grados (SNR max.)"
        )
        for axis, metrics, label in (
            (radial_axis, radial, "radial global"),
            (sector_axis, sector, sector_title),
        ):
            axis.plot(radii[view], metrics["profile"][view], label="perfil", lw=1.1)
            axis.plot(
                radii[view], metrics["background"][view], label="fondo local", lw=1.0,
            )
            axis.axvspan(item["r_min"], item["r_max"], alpha=0.18, color="C2")
            axis.axvspan(*inner, alpha=0.10, color="gray")
            axis.axvspan(*outer, alpha=0.10, color="gray")
            axis.set_title(
                f"{family}: {label}\nSNR={metrics['snr']:.2f}; "
                f"contraste={metrics['contrast']:.2%}",
                fontsize=9, pad=4,
            )
            axis.set_xlabel("radio [px]", fontsize=9)
            axis.set_ylabel("intensidad\nmedia", fontsize=9)
            axis.tick_params(labelsize=8)
            axis.legend(fontsize=7)

        angular = item["angular"]
        angular_axis.plot(angles, angular["signal"], alpha=0.45, lw=0.8, label="perfil")
        angular_axis.plot(angles, angular["smooth"], lw=1.5, label="suavizado")
        angle = item["peaks"]["primary_angle"]
        if np.isfinite(angle):
            angular_axis.axvline(
                angle, color="C3", ls="--", lw=1.0,
                label="maximo angular principal",
            )
        angular_axis.axhline(0.0, color="black", lw=0.6)
        angular_axis.set_xlim(ANGLE_MIN, ANGLE_MAX)
        angular_axis.set_title(
            f"{family}: perfil angular corregido\n"
            f"A={angular['anisotropy_index']:.2f}, "
            f"SNR_A={angular['anisotropy_snr']:.1f}",
            fontsize=9, pad=4,
        )
        angular_axis.set_xlabel("angulo del detector [grados]", fontsize=9)
        angular_axis.set_ylabel("exceso sobre\nfondo", fontsize=9)
        angular_axis.tick_params(labelsize=8)
        angular_axis.legend(fontsize=7)

    figure.suptitle(titulo, fontsize=12, fontweight="bold")
    figure.canvas.manager.set_window_title(titulo)
    return figure


def crear_figura_fondo_angular(detail: dict, titulo: str):
    """Expone el fondo que YA utiliza la 1.1, sin alterar sus estimadores."""
    geom: Geometry = detail["geometry"]
    angles = ANGLE_MIN + (
        np.arange(geom.n_angular_bins, dtype=np.float64) + 0.5
    ) * ANGLE_BIN_WIDTH
    figure, axes = plt.subplots(
        len(detail["families"]), 2, figsize=(14, 12),
        sharex=True, squeeze=False, constrained_layout=True,
    )
    for row, (family, item) in enumerate(detail["families"].items()):
        angular = item["angular"]
        signal = angular["signal"]
        background = angular["background"]
        # signal = media de banda - background. Esta suma recupera la media
        # utilizada, con correccion de extremos y sin mediana general 3x3.
        band_mean = signal + background
        band_axis, signal_axis = axes[row]
        band_axis.plot(angles, band_mean, color="C0", lw=1.3, label="Media en banda")
        band_axis.plot(
            angles, background, color="C1", ls="--", lw=1.3,
            label="Fondo local por angulo",
        )
        band_axis.set_title(f"{family}: intensidad de banda y fondo", fontsize=10)
        band_axis.set_ylabel("Intensidad media\n[unidades del EDF]", fontsize=9)
        signal_axis.plot(
            angles, signal, color="C0", lw=0.8, alpha=0.55,
            label="Banda - fondo",
        )
        signal_axis.plot(
            angles, angular["smooth"], color="C2", lw=1.5,
            label="Suavizado usado para A",
        )
        signal_axis.axhline(0.0, color="black", lw=0.6)
        signal_axis.set_title(
            f"{family}: diferencia | A={angular['anisotropy_index']:.3f}; "
            f"SNR angular={angular['anisotropy_snr']:.2f}", fontsize=10,
        )
        signal_axis.set_ylabel("Senal corregida\n[unidades del EDF]", fontsize=9)
        for axis in (band_axis, signal_axis):
            axis.set_xlim(ANGLE_MIN, ANGLE_MAX)
            axis.grid(alpha=0.18)
            axis.legend(fontsize=8, loc="best")
            axis.tick_params(labelsize=8)
            axis.set_xlabel("Angulo del detector [grados]", fontsize=9)
    figure.suptitle(
        f"{titulo}\nFondo angular 1.1 | 0 grados: meridional; 90 grados: ecuatorial\n"
        "Unidades originales; escalas verticales independientes por panel",
        fontsize=11, fontweight="bold",
    )
    figure.canvas.manager.set_window_title(f"Fondo angular | {titulo}")
    return figure


# =============================================================================
# BUSQUEDA EN EL CSV Y VISUALIZACION INTERACTIVA
# =============================================================================


def leer_clasificacion(csv_path: str | Path) -> pd.DataFrame:
    """Lee categorias como texto, detectando coma, punto y coma o tabulador."""
    path = Path(csv_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(
            f"No existe el CSV de clasificacion:\n{path}\n"
            "Configura CSV_PATH o utiliza --csv /ruta/al/archivo.csv."
        )
    dataframe = pd.read_csv(
        path, encoding="utf-8-sig", dtype=str, keep_default_na=False,
        sep=None, engine="python",
    )
    dataframe.columns = dataframe.columns.str.strip()
    if not dataframe.columns.is_unique:
        raise ValueError("El CSV contiene nombres de columna repetidos.")
    required = [
        f"{family}_{variable}"
        for family in RING_FAMILIES
        for variable in ("presencia", "distribucion", "orientacion")
    ]
    missing = [column for column in required if column not in dataframe]
    if missing or not any(column in dataframe for column in ("ruta", "archivo")):
        raise ValueError(
            "Se necesita clasificacion_familias_radiales.csv: una fila por EDF, "
            "columnas A1...A5 y 'ruta' o 'archivo'. "
            f"Columnas categoricas ausentes: {missing}. "
            "Los CSV de estadisticos no sirven para localizar imagenes."
        )
    if "version_clasificador" in dataframe:
        versions = set(dataframe["version_clasificador"].str.strip()) - {""}
        if versions - {"1.1"}:
            raise ValueError(
                f"Versiones del CSV: {sorted(versions)}. Este visor reproduce la 1.1."
            )
    return dataframe


def normalizar_nombre_edf(nombre: str) -> str:
    """Compara identificadores completos sin alterar sus ceros ni numeracion."""
    if not isinstance(nombre, str) or not nombre.strip():
        raise ValueError("Cada archivo debe tener un nombre no vacio.")
    key = Path(nombre.strip()).name.casefold()
    if key.endswith(".edf"):
        key = key[:-4]
    if key.startswith("rayonix_"):
        key = key[len("rayonix_"):]
    if not key:
        raise ValueError(f"Nombre de EDF no valido: {nombre!r}.")
    return key


def seleccionar_archivos_exactos(
    dataframe: pd.DataFrame, archivos: list[str],
) -> pd.DataFrame:
    """Resuelve todos los nombres antes de abrir ventanas, en el orden pedido."""
    empty = pd.Series("", index=dataframe.index, dtype=str)
    names = dataframe.get("archivo", empty).fillna("").astype(str).str.strip()
    paths = dataframe.get("ruta", empty).fillna("").astype(str).str.strip()
    names = names.where(names.ne(""), paths)
    lookup: dict[str, list[int]] = {}
    for position, name in enumerate(names):
        if name:
            lookup.setdefault(normalizar_nombre_edf(name), []).append(position)
    selected = []
    seen = set()
    for name in archivos:
        key = normalizar_nombre_edf(name)
        if key in seen:
            raise ValueError(f"Archivo solicitado mas de una vez: {name!r}.")
        seen.add(key)
        matches = lookup.get(key, [])
        if not matches:
            raise ValueError(f"El archivo {name!r} no aparece en el CSV.")
        if len(matches) != 1:
            raise ValueError(
                f"El nombre {name!r} corresponde a {len(matches)} filas del CSV; "
                "la seleccion es ambigua."
            )
        selected.append(matches[0])
    return dataframe.iloc[selected].copy()


def seleccionar_casos(
    dataframe: pd.DataFrame,
    n: int,
    semilla: int,
    filtros: Mapping[str, str] | None = None,
    archivos: list[str] | None = None,
) -> pd.DataFrame:
    """Seleccion exacta por nombres o muestreo con semilla y filtros AND."""
    if isinstance(n, bool) or not isinstance(n, Integral) or n <= 0:
        raise ValueError("n debe ser un numero entero mayor que cero.")
    if isinstance(semilla, bool) or not isinstance(semilla, Integral) or semilla < 0:
        raise ValueError("semilla debe ser un entero mayor o igual que cero.")

    if archivos:
        if isinstance(archivos, str):
            archivos = [archivos]
        dataframe = seleccionar_archivos_exactos(dataframe, archivos)
    filtros = dict(filtros or {})
    allowed = {
        f"{family}_{variable}"
        for family in RING_FAMILIES for variable in VARIABLES_CATEGORICAS
    }
    mask = pd.Series(True, index=dataframe.index)
    individual_counts = []
    for column, value in filtros.items():
        if column not in allowed:
            raise ValueError(
                f"Filtro no reconocido: {column!r}. Usa A1...A5 y "
                "presencia, distribucion, orientacion o motivo_indeterminacion."
            )
        if column not in dataframe:
            raise ValueError(f"El CSV no contiene la columna {column!r}.")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"El valor de {column} debe ser una categoria de texto.")
        # Coincidencia de la celda completa, no busqueda por subcadenas.
        values = dataframe[column].fillna("").astype(str).str.strip().str.casefold()
        condition = values.eq(value.strip().casefold())
        individual_counts.append(f"{column}={value}: {int(condition.sum())}")
        mask &= condition

    if archivos and not mask.all():
        rejected = dataframe.loc[~mask]
        names = rejected.get("archivo", rejected.get("ruta", rejected.index.to_series()))
        raise ValueError(
            "Estos archivos solicitados no cumplen TODOS los filtros: "
            + ", ".join(str(name) for name in names)
        )
    candidates = dataframe.loc[mask].copy()
    if candidates.empty:
        requested = ", ".join(f"{key}={value}" for key, value in filtros.items())
        detail = "\n".join(individual_counts) or "El CSV no contiene filas."
        raise ValueError(
            f"No hay imagenes que cumplan TODOS los filtros: {requested or '(ninguno)'}.\n"
            f"Coincidencias individuales (no se usan como alternativa):\n{detail}\n"
            "No se han relajado los filtros ni se han seleccionado otras imagenes."
        )

    # Un mismo EDF no puede aparecer dos veces en la seleccion.
    empty = pd.Series("", index=candidates.index, dtype=str)
    paths = candidates.get("ruta", empty).fillna("").astype(str).str.strip()
    names = candidates.get("archivo", empty).fillna("").astype(str).str.strip()
    identities = paths.where(paths.ne(""), names)
    if identities.eq("").any():
        raise ValueError("Hay filas seleccionables sin 'ruta' ni 'archivo'.")
    if identities.duplicated().any():
        raise ValueError(
            "Hay EDF duplicados entre las coincidencias del CSV. "
            "Revisa sus filas antes de seleccionar una muestra sin repetir imagenes."
        )
    if archivos:
        return candidates.copy()
    stable_order = sorted(range(len(candidates)), key=lambda idx: identities.iloc[idx])
    candidates = candidates.iloc[stable_order]
    count = min(int(n), len(candidates))
    if count < n:
        print(
            f"Solo hay {count} imagenes que cumplen todos los filtros; "
            f"se mostraran {count} de las {n} solicitadas, sin repetir."
        )
    indices = random.Random(int(semilla)).sample(range(len(candidates)), count)
    return candidates.iloc[indices].copy()


def resolver_ruta_edf(
    row: Mapping,
    csv_path: str | Path,
    raw_dir: str | Path | None,
) -> Path:
    """Localiza el EDF guardado en el CSV o su equivalente bajo otra RAW."""
    raw_text = str(row.get("ruta", "")).strip()
    stored = Path(raw_text).expanduser() if raw_text else None
    name = str(row.get("archivo", "")).strip()
    if not name and stored is not None:
        name = stored.name
    name = Path(name).name
    root = Path(raw_dir).expanduser() if raw_dir is not None else None
    csv_parent = Path(csv_path).expanduser().resolve().parent
    candidates = []
    if root is not None:
        if stored is not None:
            raw_positions = [
                index for index, part in enumerate(stored.parts)
                if part.casefold() == "raw"
            ]
            if raw_positions and raw_positions[-1] + 1 < len(stored.parts):
                candidates.append(root.joinpath(*stored.parts[raw_positions[-1] + 1:]))
            if not stored.is_absolute():
                candidates.append(root / stored)
            candidates.append(root / stored.parent.name / name)
        candidates.append(root / name)
    if stored is not None:
        candidates.append(stored if stored.is_absolute() else csv_parent / stored)
    candidates.append(csv_parent / name)

    tried = []
    for candidate in candidates:
        absolute = candidate.resolve()
        if absolute in tried:
            continue
        tried.append(absolute)
        if absolute.is_file():
            return absolute
    raise FileNotFoundError(
        f"No se encuentra el EDF {name!r}.\n"
        "Comprueba su columna 'ruta' o indica --raw-dir /ruta/a/RAW.\n"
        "Rutas comprobadas:\n" + "\n".join(str(path) for path in tried)
    )


def comprobar_visualizacion(backend: str | None = None) -> None:
    """Evita que plt.show termine silenciosamente con un backend de archivos."""
    if backend:
        try:
            plt.switch_backend(backend)
        except (ImportError, RuntimeError, ValueError) as error:
            raise RuntimeError(
                f"No se puede activar el backend grafico {backend!r}: {error}"
            ) from error
    current = str(matplotlib.get_backend())
    if current.casefold() in {"agg", "cairo", "pdf", "pgf", "ps", "svg", "template"}:
        raise RuntimeError(
            f"Matplotlib usa {current!r}, que no muestra ventanas. "
            "Ejecuta el visor en una sesion grafica de escritorio o en PyCharm. "
            "Si tienes el soporte instalado, usa --backend TkAgg o --backend QtAgg. "
            "No se guardaran figuras como alternativa."
        )


def mostrar_diagnosticos(
    n: int = N,
    semilla: int = SEMILLA,
    csv_path: str | Path = CSV_PATH,
    raw_dir: str | Path | None = RAW_DIR,
    backend: str | None = BACKEND,
    una_a_una: bool = UNA_A_UNA,
    archivos: list[str] | None = None,
    fondo_angular: bool = FONDO_ANGULAR,
    **filtros: str,
) -> list:
    """Muestra los diagnosticos seleccionados y devuelve sus objetos Figure.

    Los filtros de esta funcion son los recibidos como palabras clave:
        mostrar_diagnosticos(n=5, semilla=42, A3_presencia="indeterminado")
    Una llamada sin filtros selecciona entre todas las filas.
    El diccionario FILTROS se utiliza solo en la ejecucion del script sin filtros
    de terminal, para poder configurar la busqueda desde PyCharm.
    archivos=["d1620_3_10_000_0004", ...] muestra exactamente esos EDF,
    sin muestreo. fondo_angular=True anade una ventana por EDF.
    """
    dataframe = leer_clasificacion(csv_path)
    selected = seleccionar_casos(dataframe, n, semilla, filtros, archivos=archivos)
    paths = [resolver_ruta_edf(row, csv_path, raw_dir) for _, row in selected.iterrows()]
    if len(set(paths)) != len(paths):
        raise ValueError("Varias filas seleccionadas apuntan al mismo archivo EDF.")
    comprobar_visualizacion(backend)
    print(f"CSV: {Path(csv_path).expanduser()}")
    print(f"Filtros (AND): {filtros or '(ninguno)'}")
    if archivos:
        print(f"Seleccion exacta por nombres | EDF: {len(selected)}")
    else:
        print(f"Semilla: {semilla} | EDF: {len(selected)}")
    print(f"Figuras: {len(selected) * (2 if fondo_angular else 1)}")
    print("Cierra las ventanas para terminar. No se guardan figuras ni CSV.")

    figures = []
    geometry = None
    try:
        for number, ((_, csv_row), path) in enumerate(
            zip(selected.iterrows(), paths), start=1
        ):
            print(f"[{number}/{len(selected)}] {path.name}", flush=True)
            recalculated, detail = analyze_edf(path, geometry)
            geometry = detail["geometry"]
            differences = []
            for family in RING_FAMILIES:
                for variable in ("presencia", "distribucion", "orientacion"):
                    column = f"{family}_{variable}"
                    csv_value = str(csv_row[column]).strip()
                    if csv_value.casefold() != str(recalculated[column]).casefold():
                        differences.append(
                            f"{column}: CSV={csv_value}; recalculo={recalculated[column]}"
                        )
            mode = "seleccion exacta" if archivos else f"semilla={semilla}"
            title = f"[{number}/{len(selected)}] {path.name} | {mode}"
            figure = crear_figura_diagnostico(
                detail, csv_row, title, aviso_diferencias=bool(differences),
            )
            if differences:
                print(
                    "AVISO: las siguientes etiquetas del CSV difieren del recalculo "
                    "1.1 no_evaluada:\n  " + "\n  ".join(differences),
                    flush=True,
                )
            figures.append(figure)
            current_figures = [figure]
            if fondo_angular:
                extra = crear_figura_fondo_angular(detail, title)
                figures.append(extra)
                current_figures.append(extra)
            if una_a_una:
                plt.show(block=True)
                for current in current_figures:
                    plt.close(current)
        if not una_a_una:
            plt.show(block=True)
    except BaseException:
        # Solo cierra las figuras creadas por esta llamada, sin tocar las ajenas.
        for figure in figures:
            plt.close(figure)
        raise
    return figures


def parsear_filtros(expressions: list[str]) -> dict[str, str]:
    """Interpreta COLUMNA=VALOR de forma literal; no evalua codigo."""
    result = {}
    for expression in expressions:
        if "=" not in expression:
            raise ValueError(
                f"Filtro incorrecto: {expression!r}. Ejemplo: A3_presencia=indeterminado"
            )
        column, value = (part.strip() for part in expression.split("=", 1))
        if not column or not value:
            raise ValueError(f"Filtro incompleto: {expression!r}. Usa COLUMNA=VALOR.")
        if column in result:
            raise ValueError(
                f"Columna repetida: {column}. Cada categoria admite un unico valor "
                "y todos los filtros se combinan con AND."
            )
        result[column] = value
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Selecciona EDF por nombre o al azar con semilla y filtros AND desde el CSV de la "
            "1.1, y muestra sus diagnosticos completos sin guardar figuras."
        ),
        epilog=(
            "Ejemplo: python diagnostico_visual_v1_1.py --n 5 --semilla 42 "
            "A3_presencia=indeterminado A5_orientacion=ecuatorial"
        ),
    )
    parser.add_argument("-n", "--n", type=int, default=N, help="Numero de imagenes.")
    parser.add_argument(
        "--semilla", "--seed", type=int, default=SEMILLA, help="Semilla del muestreo."
    )
    parser.add_argument("--csv", type=Path, default=CSV_PATH, help="CSV por imagen.")
    parser.add_argument(
        "--archivos", "--archivo", nargs="+", default=None, metavar="NOMBRE",
        help="EDF concretos, con o sin rayonix_ y .edf; se muestran todos en ese orden.",
    )
    parser.add_argument(
        "--fondo-angular", action="store_true", default=FONDO_ANGULAR,
        help="Anade una figura por EDF con banda, fondo angular y senal corregida.",
    )
    parser.add_argument(
        "--raw-dir", type=Path, default=RAW_DIR,
        help="Carpeta de los EDF; permite localizar las rutas si se han trasladado.",
    )
    parser.add_argument(
        "--backend", default=BACKEND,
        help="Backend de Matplotlib opcional (por ejemplo TkAgg o QtAgg).",
    )
    parser.add_argument(
        "--una-a-una", action="store_true", default=UNA_A_UNA,
        help="Muestra la siguiente figura cuando cierres la anterior.",
    )
    parser.add_argument(
        "--sin-filtros", action="store_true",
        help="Selecciona entre todo el CSV, ignorando el diccionario FILTROS.",
    )
    parser.add_argument(
        "filtros", nargs="*", metavar="COLUMNA=VALOR",
        help="Filtros exactos sobre A1...A5; todos deben cumplirse (AND).",
    )
    args = parser.parse_args(argv)
    if args.sin_filtros and args.filtros:
        raise ValueError("No combines --sin-filtros con condiciones COLUMNA=VALOR.")
    filenames = (
        args.archivos if args.archivos is not None
        else [] if args.filtros or args.sin_filtros
        else list(ARCHIVOS)
    )
    filters = (
        {} if args.sin_filtros
        else parsear_filtros(args.filtros) if args.filtros
        else {} if filenames
        else dict(FILTROS)
    )
    mostrar_diagnosticos(
        n=args.n, semilla=args.semilla, csv_path=args.csv, raw_dir=args.raw_dir,
        backend=args.backend, una_a_una=args.una_a_una,
        archivos=filenames, fondo_angular=args.fondo_angular, **filters,
    )


if __name__ == "__main__":
    main()
