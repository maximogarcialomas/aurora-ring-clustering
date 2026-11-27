"""
Clasificacion interpretable de cinco familias radiales en imagenes GIWAXS.

La unidad de salida es la imagen: una fila del CSV por EDF. Dentro de la fila
se concatenan cinco bloques de resultados independientes (A1...A5). Cada
familia se clasifica jerarquicamente:

    presencia -> isotropia/anisotropia aparente -> orientacion aparente

El analisis se realiza en coordenadas de pixel, no en espacio reciproco. Por
ello, "meridional", "ecuatorial" e "inclinada" describen la posicion de la
intensidad sobre el detector; no son por si solas una asignacion molecular.

Convencion angular conservada de los scripts anteriores:

    chi = 0 grados  -> vertical hacia abajo desde el centro (meridional)
    chi = 90 grados -> horizontal hacia la derecha (ecuatorial)

Los perfiles angulares se calculan internamente, pero no se guardan en el CSV.
Los umbrales incluidos son iniciales y deben validarse con una muestra revisada
visualmente antes de interpretar como definitiva la clasificacion completa.

Revision 1.1: deteccion local a partir de cualquier sector que cumpla ambos
criterios; motivo de indeterminacion por familia; diagnosticos aleatorios
reproducibles sobre la lista completa de imagenes que se va a procesar.

Ampliacion de etiquetas y salidas (sin cambios de umbrales ni estimadores):
- Presencia indeterminada: distribucion y orientacion = no_evaluada.
- Distribucion indeterminada: orientacion = no_evaluada.
- Se conserva indeterminada cuando la incertidumbre es propia de la etapa.
- Se conserva no_aplica para ausencia detectada por el metodo, y en orientacion
  para distribuciones isotropicas.

no_evaluada se refiere a la CLASIFICACION bloqueada por una etapa anterior.
Los perfiles e indicadores angulares siguen calculandose para diagnostico,
igual que en la 1.1. El campo motivo_indeterminacion conserva la causa original,
tambien cuando esta provoca etiquetas no_evaluada en etapas posteriores.

Ademas del CSV por imagen, el CSV de errores y los diagnosticos, se guardan:
    estadisticos_presencia.csv
    estadisticos_distribucion.csv
    estadisticos_orientacion.csv
    estadisticos_motivos_indeterminacion.csv
Las tres primeras tablas tienen una fila por categoria (incluidos ceros),
columnas de casos y porcentaje para A1...A5, y el denominador explicito.
La cuarta tiene una fila por familia y combinacion de motivos observada;
no divide los motivos separados por ';' ni cuenta dos veces la misma imagen.
Todos los porcentajes usan el total de imagenes clasificadas de cada familia,
NO solo las detectadas o evaluadas. Los errores de clasificacion se excluyen.
Un fallo al guardar un PNG no elimina una clasificacion ya calculada.
Si no hay imagenes clasificadas, los porcentajes quedan vacios (no son 0 %).
Estas tablas describen frecuencias de salida, no tasas de acierto.

Por defecto se utiliza una carpeta de salida distinta para conservar el lote
anterior: RAW/clasificacion_familias_radiales_v1_1_no_evaluada/.
"""

from __future__ import annotations

import argparse
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import find_peaks
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable, **_kwargs):
        """Fallback silencioso si tqdm no esta instalado."""
        return iterable


# =============================================================================
# CONFIGURACION PRINCIPAL
# =============================================================================

RAW_DIR = Path("/home/mgarcia/2026-Aurora_IA_Scattering/RAW")
OUTPUT_DIR = RAW_DIR / "clasificacion_familias_radiales_v1_1_no_evaluada"
SCRIPT_VERSION = "1.1"

FOLDER_REGEX = re.compile(r"^d[0-9]{4}_[0-9]{1,3}_[0-9]{1,3}$")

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

# Diagnosticos visuales. Se escriben en OUTPUT_DIR / "diagnosticos".
SAVE_DIAGNOSTICS = True
N_DIAGNOSTIC_IMAGES = 18
DIAGNOSTIC_SEED = 42
DISPLAY_PERCENTILE = 99.7

# Categorias de las tablas: siempre se escriben, incluso si tienen cero casos.
STATISTICS_CATEGORIES = {
    "presencia": ("detectado", "no_detectado"),
    "distribucion": (
        "anisotropica", "isotropica", "indeterminada", "no_evaluada", "no_aplica"
    ),
    "orientacion": (
        "meridional", "ecuatorial", "inclinada", "mixta",
        "indeterminada", "no_evaluada", "no_aplica"
    ),
}
STATISTICS_FILENAMES = {
    "presencia": "estadisticos_presencia.csv",
    "distribucion": "estadisticos_distribucion.csv",
    "orientacion": "estadisticos_orientacion.csv",
    "motivos": "estadisticos_motivos_indeterminacion.csv",
}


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


def find_edf_paths(raw_dir: Path, experimental_only: bool = True) -> list[Path]:
    """Localiza EDF directos y, opcionalmente, solo carpetas experimentales."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta:\n{raw_dir}")

    direct = sorted(raw_dir.glob("*.edf"))
    if direct:
        return direct

    if experimental_only:
        folders = sorted(
            folder
            for folder in raw_dir.iterdir()
            if folder.is_dir() and FOLDER_REGEX.fullmatch(folder.name)
        )
        paths = sorted(path for folder in folders for path in folder.glob("*.edf"))
    else:
        paths = sorted(raw_dir.rglob("*.edf"))

    if not paths:
        raise FileNotFoundError(f"No se encontraron EDF en:\n{raw_dir}")
    return paths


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
    # Presencia binaria: se acepta o se rechaza la deteccion.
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
        "noise_hf": float(high_frequency_noise),
        "noise_prop": float(propagated_noise),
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
        f"{family}_sigma_angular_hf": angular["noise_hf"],
        f"{family}_sigma_angular_prop": angular["noise_prop"],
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


def analyze_edf(edf_path: Path, geometry: Geometry) -> tuple[dict, dict]:
    image, header = load_edf(edf_path)
    if image.shape != geometry.image_shape:
        raise ValueError(
            f"{edf_path.name}: shape {image.shape}; se esperaba {geometry.image_shape}."
        )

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


def save_diagnostic(detail: dict, output_path: Path) -> None:
    """Guarda imagen con bandas y perfiles usados para cada decision."""
    image = detail["image"]
    geom: Geometry = detail["geometry"]
    roi = detail["roi"]
    positive = roi[np.isfinite(roi) & (roi >= 0)]
    vmax = float(np.percentile(positive, DISPLAY_PERCENTILE))
    linthresh = max(1.0, float(np.percentile(positive, 50.0)))

    figure = plt.figure(figsize=(13, 16), constrained_layout=True)
    grid = figure.add_gridspec(6, 2, height_ratios=[1.25, 1, 1, 1, 1, 1])
    image_axis = figure.add_subplot(grid[0, 0])
    table_axis = figure.add_subplot(grid[0, 1])

    image_axis.imshow(
        image,
        origin="lower",
        cmap="inferno",
        norm=SymLogNorm(linthresh=linthresh, vmin=0.0, vmax=vmax),
    )
    for family, (r_min, r_max) in RING_FAMILIES.items():
        add_ring_boundaries(image_axis, family, r_min, r_max)
    image_axis.set_xlim(geom.col_slice.start, geom.col_slice.stop)
    image_axis.set_ylim(geom.row_slice.start, geom.row_slice.stop)
    image_axis.set_title("EDF y cinco bandas radiales")
    image_axis.set_xlabel("x [px]")
    image_axis.set_ylabel("y [px]")

    table_axis.axis("off")
    lines = ["Familia | presencia | distribucion | orientacion"]
    for family, item in detail["families"].items():
        result = item["result"]
        lines.append(
            f"{family:>3} | {result[f'{family}_presencia']:<13} | "
            f"{result[f'{family}_distribucion']:<13} | "
            f"{result[f'{family}_orientacion']}"
        )
    table_axis.text(
        0.01,
        0.95,
        "\n".join(lines),
        family="monospace",
        fontsize=10,
        va="top",
    )
    table_axis.text(
        0.01,
        0.05,
        "0 grados = vertical/meridional\n90 grados = horizontal/ecuatorial\n"
        "Umbrales provisionales",
        fontsize=9,
        va="bottom",
        color="darkred",
    )

    angles = ANGLE_MIN + (
        np.arange(geom.n_angular_bins, dtype=np.float64) + 0.5
    ) * ANGLE_BIN_WIDTH
    radii = np.arange(geom.n_radial_bins, dtype=np.float64) + 0.5
    for row_index, (family, item) in enumerate(detail["families"].items(), start=1):
        radial_axis = figure.add_subplot(grid[row_index, 0])
        angular_axis = figure.add_subplot(grid[row_index, 1])
        radial = item["radial"]["global"]
        inner, outer = control_ranges(item["r_min"], item["r_max"])
        view = (
            (radii >= inner[0] - 2.0)
            & (radii <= outer[1] + 2.0)
        )
        radial_axis.plot(radii[view], radial["profile"][view], label="perfil", lw=1.1)
        radial_axis.plot(
            radii[view], radial["background"][view], label="fondo local", lw=1.0
        )
        radial_axis.axvspan(item["r_min"], item["r_max"], alpha=0.18, color="C2")
        radial_axis.axvspan(*inner, alpha=0.10, color="gray")
        radial_axis.axvspan(*outer, alpha=0.10, color="gray")
        radial_axis.set_title(
            f"{family}: perfil radial; SNR={radial['snr']:.1f}, "
            f"contraste={radial['contrast']:.2f}",
            fontsize=9,
        )
        radial_axis.set_xlabel("radio [px]")
        radial_axis.set_ylabel("intensidad media")
        radial_axis.legend(fontsize=7)

        angular = item["angular"]
        angular_axis.plot(angles, angular["signal"], alpha=0.45, lw=0.8, label="perfil")
        angular_axis.plot(angles, angular["smooth"], lw=1.5, label="suavizado")
        angle = item["peaks"]["primary_angle"]
        if np.isfinite(angle):
            angular_axis.axvline(angle, color="C3", ls="--", lw=1.0)
        angular_axis.axhline(0.0, color="black", lw=0.6)
        angular_axis.set_xlim(ANGLE_MIN, ANGLE_MAX)
        angular_axis.set_title(
            f"{family}: perfil angular corregido; "
            f"A={angular['anisotropy_index']:.2f}, "
            f"SNR_A={angular['anisotropy_snr']:.1f}",
            fontsize=9,
        )
        angular_axis.set_xlabel("angulo del detector [grados]")
        angular_axis.set_ylabel("exceso sobre fondo")
        angular_axis.legend(fontsize=7)

    figure.suptitle(detail["path"].name, fontsize=13, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


# =============================================================================
# PIPELINE DEL CONJUNTO
# =============================================================================


def build_statistics_tables(dataframe: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Construye las cuatro tablas sobre el lote clasificado, no sobre errores.

    Porcentaje = 100 * casos / total_imagenes_familia.
    'casos' es el numero de imagenes de la categoria o combinacion de motivos.
    'total_imagenes_familia' es el numero de filas del CSV de clasificacion:
    cada fila contiene las cinco familias, incluido no_evaluada y no_aplica.
    El denominador se muestra en cada tabla y nunca se fija a 6740 en el codigo.
    Los motivos combinados se conservan como una sola categoria para evitar
    duplicar casos. Su tabla no suma 100 %: omite las imagenes sin motivos.
    """
    total = len(dataframe)
    tables = {}
    for variable, categories in STATISTICS_CATEGORIES.items():
        table = pd.DataFrame(
            {"categoria": categories, "total_imagenes_por_familia": total}
        )
        for family in RING_FAMILIES:
            if total:
                column = f"{family}_{variable}"
                counts = dataframe[column].value_counts(dropna=False)
                unexpected = [label for label in counts.index if label not in categories]
                if unexpected:
                    raise ValueError(f"Etiquetas no reconocidas en {column}: {unexpected}")
                counts = counts.reindex(categories, fill_value=0)
            else:
                counts = pd.Series(0, index=categories, dtype="int64")
            table[f"{family}_casos"] = counts.to_numpy(dtype=np.int64)
            table[f"{family}_porcentaje"] = (
                100.0 * table[f"{family}_casos"] / total
                if total else float("nan")
            )
        tables[variable] = table

    reason_rows = []
    if total:
        for family in RING_FAMILIES:
            # La causa heredada se cuenta una vez en esta tabla, no una vez
            # por cada etapa posterior bloqueada. No se separan los ';'.
            reasons = dataframe[f"{family}_motivo_indeterminacion"].fillna("")
            counts = reasons[reasons != ""].value_counts()
            for reason, count in counts.items():
                reason_rows.append(
                    {
                        "familia": family,
                        "motivo": reason,
                        "casos": int(count),
                        "porcentaje": 100.0 * int(count) / total,
                        "total_imagenes_familia": total,
                    }
                )
    tables["motivos"] = pd.DataFrame(
        reason_rows,
        columns=["familia", "motivo", "casos", "porcentaje", "total_imagenes_familia"],
    )
    return tables


def save_statistics_tables(dataframe: pd.DataFrame, output_dir: Path) -> None:
    """Exporta cuatro CSV con recuentos y porcentajes en columnas numericas.

    Porcentajes en escala 0--100 y con seis decimales; las pequenas diferencias
    respecto a una suma de 100 se deben al redondeo de escritura. Si la muestra
    esta vacia, los tres CSV de categorias incluyen ceros y porcentajes vacios;
    el CSV de motivos contiene solo su cabecera.
    """
    tables = build_statistics_tables(dataframe)
    output_dir.mkdir(parents=True, exist_ok=True)
    for variable, table in tables.items():
        table.to_csv(
            output_dir / STATISTICS_FILENAMES[variable],
            index=False,
            encoding="utf-8-sig",
            float_format="%.6f",
        )


def process_dataset(
    edf_paths: Iterable[Path],
    output_dir: Path,
    diagnostic_limit: int,
    diagnostic_seed: int = DIAGNOSTIC_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    paths = list(edf_paths)
    if not paths:
        raise ValueError("La lista de EDF esta vacia.")

    first_image, _ = load_edf(paths[0])
    geometry = build_geometry(first_image.shape)
    rows = []
    errors = []
    diagnostic_dir = output_dir / "diagnosticos" / f"semilla_{diagnostic_seed}"
    n_diagnostics = min(max(0, diagnostic_limit), len(paths)) if SAVE_DIAGNOSTICS else 0
    diagnostic_indices = set(
        random.Random(diagnostic_seed).sample(range(len(paths)), n_diagnostics)
    )
    print(f"Diagnosticos seleccionados al azar: {n_diagnostics}; semilla={diagnostic_seed}")

    for index, path in enumerate(tqdm(paths, desc="Clasificando EDF")):
        try:
            row, detail = analyze_edf(path, geometry)
            rows.append(row)
            if index in diagnostic_indices:
                save_diagnostic(detail, diagnostic_dir / f"{path.stem}.png")
        except Exception as error:  # conserva el resto del lote y registra el fallo
            errors.append(
                {
                    "archivo": path.name,
                    "ruta": str(path),
                    "tipo_error": type(error).__name__,
                    "mensaje": str(error),
                }
            )

    dataframe = pd.DataFrame(rows)
    error_dataframe = pd.DataFrame(
        errors, columns=["archivo", "ruta", "tipo_error", "mensaje"]
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(output_dir / "clasificacion_familias_radiales.csv", index=False)
    error_dataframe.to_csv(output_dir / "errores_clasificacion.csv", index=False)
    save_statistics_tables(dataframe, output_dir)
    return dataframe, error_dataframe


def print_summary(dataframe: pd.DataFrame, errors: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("RESUMEN")
    print("=" * 78)
    print(f"Imagenes clasificadas: {len(dataframe)}")
    print(f"Errores: {len(errors)}")
    if dataframe.empty:
        print("Ninguna imagen clasificada; consulte errores_clasificacion.csv.")
        return
    for family in RING_FAMILIES:
        print(f"\n{family} - presencia")
        print(dataframe[f"{family}_presencia"].value_counts(dropna=False).to_string())
        print(f"{family} - distribucion")
        print(dataframe[f"{family}_distribucion"].value_counts(dropna=False).to_string())
        print(f"{family} - orientacion")
        print(dataframe[f"{family}_orientacion"].value_counts(dropna=False).to_string())
        reasons = dataframe[f"{family}_motivo_indeterminacion"]
        reasons = reasons[reasons != ""]
        if not reasons.empty:
            print(f"{family} - motivos de indeterminacion en la etapa de origen")
            print(reasons.value_counts().to_string())


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Clasifica presencia y orientacion aparente por familia radial."
    )
    parser.add_argument("--input-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--all-folders",
        action="store_true",
        help="Busca EDF recursivamente sin filtrar nombres de carpetas.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Limita el numero de EDF para pruebas.",
    )
    parser.add_argument(
        "--diagnostics",
        type=int,
        default=N_DIAGNOSTIC_IMAGES,
        help="Numero de imagenes seleccionadas al azar para guardar diagnostico PNG.",
    )
    parser.add_argument(
        "--diagnostic-seed",
        type=int,
        default=DIAGNOSTIC_SEED,
        help="Semilla de la seleccion aleatoria de diagnosticos (por defecto: 42).",
    )
    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()
    paths = find_edf_paths(
        arguments.input_dir, experimental_only=not arguments.all_folders
    )
    if arguments.max_images is not None:
        if arguments.max_images < 1:
            raise ValueError("--max-images debe ser positivo.")
        paths = paths[: arguments.max_images]

    print(f"Version del clasificador: {SCRIPT_VERSION}")
    print(f"EDF encontrados: {len(paths)}")
    print(f"Centro: ({CENTER_X:.1f}, {CENTER_Y:.1f})")
    print("Convencion: 0 grados=vertical/meridional; 90=horizontal/ecuatorial")
    print("Aviso: los umbrales de decision son provisionales.")
    dataframe, errors = process_dataset(
        paths,
        arguments.output_dir,
        max(0, arguments.diagnostics),
        arguments.diagnostic_seed,
    )
    print_summary(dataframe, errors)
    print(f"\nCSV: {arguments.output_dir / 'clasificacion_familias_radiales.csv'}")
    print(f"Errores: {arguments.output_dir / 'errores_clasificacion.csv'}")
    print("Estadisticos (porcentajes sobre el total clasificado de cada familia):")
    for filename in STATISTICS_FILENAMES.values():
        print(f"  {arguments.output_dir / filename}")


if __name__ == "__main__":
    main()
