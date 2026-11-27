"""
Detección automática de anillos + estimación global de familias radiales.

OBJETIVOS
---------
1. VALIDACIÓN VISUAL
   - Seleccionar siempre N_VISUAL imágenes.
   - Mostrar exactamente las visualizaciones actuales:
       * imagen con radio y banda de cada anillo
       * perfil radial
   - Sirve para comprobar visualmente que el detector funciona.

2. ANÁLISIS GLOBAL
   - Seleccionar N_ANALYSIS imágenes.
   - Detectar todos sus anillos SIN generar figuras.
   - Agrupar automáticamente radios similares.
   - Estimar las familias de anillos recurrentes del experimento.
   - Para cada familia calcular:
       * radio robusto
       * dispersión radial
       * banda radial común
       * número de imágenes donde se detecta
       * porcentaje de imágenes

IMPORTANTE
----------
No se impone que existan 3, 4, 5... anillos.

Las familias aparecen automáticamente a partir de los radios
detectados en muchas imágenes.

NO guarda archivos.
"""


# ============================================================
# IMPORTS
# ============================================================

from pathlib import Path
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import PowerNorm

from scipy.stats import binned_statistic_2d

from scipy.ndimage import (
    median_filter,
    gaussian_filter1d,
)

from scipy.signal import (
    find_peaks,
    peak_widths,
)

from sklearn.cluster import DBSCAN

from tqdm import tqdm


# ============================================================
# CONFIGURACIÓN
# ============================================================

ROOT = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW"
)


# ============================================================
# VALIDACIÓN VISUAL
# ============================================================

# Número de imágenes que queremos VER.

N_VISUAL = 5

# Manteniendo 42 obtendrás siempre el mismo conjunto
# de validación visual.

VISUAL_RANDOM_SEED = 42


# ============================================================
# ANÁLISIS GLOBAL DE ANILLOS
# ============================================================

# Número de imágenes sobre las que queremos estimar
# las familias radiales comunes.
#
# Ejemplos:
#
# N_ANALYSIS = 100
# N_ANALYSIS = 500
# N_ANALYSIS = 1000
# N_ANALYSIS = 5000
#
# Si quieres analizar las 6740:
#
# N_ANALYSIS = None

N_ANALYSIS = None

ANALYSIS_RANDOM_SEED = 123


# ============================================================
# CARPETAS EXPERIMENTALES VÁLIDAS
# ============================================================

FOLDER_REGEX = re.compile(
    r"^d[0-9]{4}_[0-9]{1,3}_[0-9]{1,3}$"
)


# ============================================================
# CENTRO FIJO
# ============================================================

CENTER_X = 119.0
CENTER_Y = 2702.0


# ============================================================
# REGIÓN RADIAL
# ============================================================

R_MIN = 80.0
R_MAX = 700.0


# ============================================================
# REGIÓN ANGULAR
# ============================================================

# theta = 0°  -> vertical hacia arriba
# theta = 90° -> horizontal hacia la derecha

THETA_MIN = 0.0
THETA_MAX = 88.0


# ============================================================
# RESOLUCIÓN POLAR
# ============================================================

RADIAL_BIN_PX = 2.0

ANGULAR_BIN_DEG = 1.0


# ============================================================
# ROBUSTEZ POR CELDA
# ============================================================

MIN_PIXELS_PER_CELL = 3


# ============================================================
# PERFIL RADIAL
# ============================================================

# Para cada radio usamos el 15 % de sectores
# angulares más intensos.

TOP_ANGLE_FRACTION = 0.15


# ============================================================
# CORRECCIÓN DEL FONDO
# ============================================================

BASELINE_WINDOW_PX = 70.0


# ============================================================
# SUAVIZADO
# ============================================================

PROFILE_SMOOTH_SIGMA = 1.0


# ============================================================
# DETECCIÓN DE PICOS
# ============================================================

PEAK_PROMINENCE_SIGMA = 3.0

MIN_RING_DISTANCE_PX = 10.0


# ============================================================
# VALIDACIÓN ANGULAR
# ============================================================

MIN_CONSECUTIVE_ANGLE_DEG = 8.0

SECTOR_Z_THRESHOLD = 3.0


# ============================================================
# BANDA RADIAL
# ============================================================

BAND_REL_HEIGHT = 0.80


# ============================================================
# AGRUPAMIENTO GLOBAL DE RADIOS
# ============================================================

# Dos detecciones separadas menos de ~10 px pueden
# pertenecer a la misma familia radial.
#
# Ejemplo:
# 265, 267, 269 -> misma familia
#
# Mientras:
# 269 y 405 -> familias distintas.

RING_FAMILY_EPS_PX = 10.0


# Para aceptar una familia como recurrente exigimos
# un mínimo absoluto de detecciones.

MIN_FAMILY_IMAGES = 5


# Y además un porcentaje mínimo de las imágenes analizadas.
#
# 0.02 = 2 %
#
# No significa que el anillo exista únicamente en ese
# porcentaje. Es únicamente frecuencia de DETECCIÓN.

MIN_FAMILY_IMAGE_FRACTION = 0.02


# ============================================================
# PERFILES ANGULARES OPCIONALES
# ============================================================

SHOW_ANGULAR_PROFILES = False


# ============================================================
# BUSCAR TODOS LOS EDF VÁLIDOS
# ============================================================

def find_valid_edfs(root):

    root = Path(root)

    files = sorted(
        p
        for p in root.rglob("*.edf")
        if (
            p.is_file()
            and FOLDER_REGEX.fullmatch(
                p.parent.name
            )
        )
    )

    if not files:

        raise RuntimeError(
            f"No se encontraron EDF válidos en {root}"
        )

    return files


# ============================================================
# SELECCIONAR SUBCONJUNTO ALEATORIO
# ============================================================

def choose_subset(
    files,
    n,
    seed
):

    # None significa usar todas las imágenes.

    if n is None:

        return list(files)

    n = min(
        n,
        len(files)
    )

    rng = np.random.default_rng(
        seed
    )

    indices = rng.choice(
        len(files),
        size=n,
        replace=False
    )

    return [
        files[i]
        for i in indices
    ]


# ============================================================
# LECTURA EDF
# ============================================================

def _get_header_value(
    header,
    key
):

    match = re.search(
        rf"{re.escape(key)}\s*=\s*([^;]+)\s*;",
        header
    )

    if not match:

        raise ValueError(
            f"No se encontró '{key}' "
            f"en la cabecera EDF."
        )

    return match.group(1).strip()


def read_edf(path):

    path = Path(path)

    with open(
        path,
        "rb"
    ) as f:

        header_bytes = f.read(
            min(
                16384,
                path.stat().st_size
            )
        )

    header = header_bytes.decode(
        "latin1",
        errors="ignore"
    )

    dim1 = int(
        _get_header_value(
            header,
            "Dim_1"
        )
    )

    dim2 = int(
        _get_header_value(
            header,
            "Dim_2"
        )
    )

    data_type = _get_header_value(
        header,
        "DataType"
    )

    byte_order = _get_header_value(
        header,
        "ByteOrder"
    )

    dtype_map = {

        "UnsignedByte":
            np.uint8,

        "SignedByte":
            np.int8,

        "UnsignedShort":
            np.uint16,

        "SignedShort":
            np.int16,

        "UnsignedInteger":
            np.uint32,

        "SignedInteger":
            np.int32,

        "FloatValue":
            np.float32,

        "DoubleValue":
            np.float64,
    }

    if data_type not in dtype_map:

        raise ValueError(
            f"DataType EDF no soportado: "
            f"{data_type}"
        )

    base_dtype = np.dtype(
        dtype_map[data_type]
    )

    if byte_order == "LowByteFirst":

        dtype = base_dtype.newbyteorder(
            "<"
        )

    elif byte_order == "HighByteFirst":

        dtype = base_dtype.newbyteorder(
            ">"
        )

    else:

        dtype = base_dtype

    n_pixels = (
        dim1 *
        dim2
    )

    payload_bytes = (
        n_pixels *
        dtype.itemsize
    )

    header_size = (
        path.stat().st_size
        -
        payload_bytes
    )

    if header_size < 0:

        raise ValueError(
            "El tamaño del archivo no es compatible "
            "con la cabecera EDF."
        )

    with open(
        path,
        "rb"
    ) as f:

        f.seek(
            header_size
        )

        image = np.fromfile(
            f,
            dtype=dtype,
            count=n_pixels
        )

    if image.size != n_pixels:

        raise ValueError(
            f"Se esperaban {n_pixels} píxeles "
            f"y se leyeron {image.size}."
        )

    return image.reshape(
        dim2,
        dim1
    ).astype(
        np.float32
    )


# ============================================================
# TRANSFORMACIÓN A (r, theta)
# ============================================================

def image_to_polar_points(
    image,
    xc,
    yc
):

    yy, xx = np.indices(
        image.shape,
        dtype=np.float32
    )

    dx = (
        xx -
        xc
    )

    dy_up = (
        yc -
        yy
    )

    radius = np.sqrt(
        dx**2
        +
        dy_up**2
    )

    theta = np.degrees(
        np.arctan2(
            dx,
            dy_up
        )
    )

    valid = (

        (radius >= R_MIN)
        &
        (radius <= R_MAX)

        &

        (theta >= THETA_MIN)
        &
        (theta < THETA_MAX)

        &

        np.isfinite(
            image
        )
    )

    return (
        radius[valid],
        theta[valid],
        image[valid]
    )


# ============================================================
# MATRIZ I(r, theta)
# ============================================================

def build_polar_intensity_matrix(
    radius,
    theta,
    intensity
):

    radial_edges = np.arange(
        R_MIN,
        R_MAX + RADIAL_BIN_PX,
        RADIAL_BIN_PX
    )

    angular_edges = np.arange(
        THETA_MIN,
        THETA_MAX + ANGULAR_BIN_DEG,
        ANGULAR_BIN_DEG
    )

    # Mediana de intensidad por celda.

    matrix, _, _, _ = binned_statistic_2d(

        radius,
        theta,
        intensity,

        statistic="median",

        bins=[
            radial_edges,
            angular_edges
        ]
    )

    # Número de píxeles por celda.

    counts, _, _, _ = binned_statistic_2d(

        radius,
        theta,
        intensity,

        statistic="count",

        bins=[
            radial_edges,
            angular_edges
        ]
    )

    matrix[
        counts < MIN_PIXELS_PER_CELL
    ] = np.nan

    radial_centers = (
        radial_edges[:-1]
        +
        radial_edges[1:]
    ) / 2.0

    angular_centers = (
        angular_edges[:-1]
        +
        angular_edges[1:]
    ) / 2.0

    return (
        matrix,
        counts,
        radial_centers,
        angular_centers
    )


# ============================================================
# FUNCIONES AUXILIARES
# ============================================================

def fill_nan_1d(values):

    values = np.asarray(
        values,
        dtype=float
    )

    good = np.isfinite(
        values
    )

    if good.sum() < 2:

        return values.copy()

    filled = values.copy()

    x = np.arange(
        len(values)
    )

    filled[
        ~good
    ] = np.interp(

        x[~good],

        x[good],

        values[good]
    )

    return filled


def robust_sigma(values):

    values = np.asarray(
        values,
        dtype=float
    )

    values = values[
        np.isfinite(
            values
        )
    ]

    if len(values) == 0:

        return np.nan

    med = np.median(
        values
    )

    mad = np.median(
        np.abs(
            values -
            med
        )
    )

    sigma = (
        1.4826 *
        mad
    )

    if sigma < 1e-12:

        scale = np.median(
            np.abs(
                values
            )
        )

        sigma = max(
            scale * 1e-6,
            1e-6
        )

    return sigma


def odd_window_from_pixels(
    width_px,
    bin_px
):

    n = int(
        round(
            width_px /
            bin_px
        )
    )

    n = max(
        n,
        3
    )

    if n % 2 == 0:

        n += 1

    return n


def longest_true_run(mask):

    mask = np.asarray(
        mask,
        dtype=bool
    )

    best_length = 0
    best_start = None
    best_end = None

    current_length = 0
    current_start = None

    for i, value in enumerate(
        mask
    ):

        if value:

            if current_length == 0:

                current_start = i

            current_length += 1

            if current_length > best_length:

                best_length = current_length
                best_start = current_start
                best_end = i

        else:

            current_length = 0
            current_start = None

    return (
        best_length,
        best_start,
        best_end
    )


# ============================================================
# PERFIL RADIAL
# ============================================================

def build_radial_profile(
    matrix
):

    n_radii = matrix.shape[
        0
    ]

    profile = np.full(
        n_radii,
        np.nan,
        dtype=float
    )

    for i in range(
        n_radii
    ):

        values = matrix[
            i
        ]

        values = values[
            np.isfinite(
                values
            )
        ]

        if len(values) == 0:

            continue

        n_top = int(
            np.ceil(
                TOP_ANGLE_FRACTION
                *
                len(values)
            )
        )

        n_top = max(
            n_top,
            1
        )

        top_values = np.partition(
            values,
            -n_top
        )[-n_top:]

        profile[
            i
        ] = np.mean(
            top_values
        )

    return profile


# ============================================================
# CORRECCIÓN DEL FONDO RADIAL
# ============================================================

def correct_radial_background(
    profile
):

    profile_filled = fill_nan_1d(
        profile
    )

    window = odd_window_from_pixels(
        BASELINE_WINDOW_PX,
        RADIAL_BIN_PX
    )

    baseline = median_filter(
        profile_filled,
        size=window,
        mode="nearest"
    )

    corrected = (
        profile_filled
        -
        baseline
    )

    smooth = gaussian_filter1d(
        corrected,
        sigma=PROFILE_SMOOTH_SIGMA
    )

    return (
        profile_filled,
        baseline,
        corrected,
        smooth
    )


# ============================================================
# SOPORTE ANGULAR
# ============================================================

def calculate_sector_zscores(
    matrix
):

    n_radii, n_angles = (
        matrix.shape
    )

    z_matrix = np.full(
        matrix.shape,
        np.nan,
        dtype=float
    )

    baseline_window = (
        odd_window_from_pixels(
            BASELINE_WINDOW_PX,
            RADIAL_BIN_PX
        )
    )

    for j in range(
        n_angles
    ):

        column = matrix[
            :,
            j
        ]

        valid = np.isfinite(
            column
        )

        if valid.sum() < 5:

            continue

        filled = fill_nan_1d(
            column
        )

        baseline = median_filter(
            filled,
            size=baseline_window,
            mode="nearest"
        )

        residual = (
            filled
            -
            baseline
        )

        sigma = robust_sigma(
            residual[
                valid
            ]
        )

        if not np.isfinite(
            sigma
        ):

            continue

        z = (
            residual
            /
            sigma
        )

        z[
            ~valid
        ] = np.nan

        z_matrix[
            :,
            j
        ] = z

    return z_matrix


# ============================================================
# DETECCIÓN DE ANILLOS
# ============================================================

def detect_rings(
    radial_centers,
    smooth_profile,
    z_matrix
):

    radial_noise = robust_sigma(
        smooth_profile
    )

    min_prominence = (
        PEAK_PROMINENCE_SIGMA
        *
        radial_noise
    )

    min_distance_bins = int(
        round(
            MIN_RING_DISTANCE_PX
            /
            RADIAL_BIN_PX
        )
    )

    min_distance_bins = max(
        min_distance_bins,
        1
    )

    peaks, properties = find_peaks(

        smooth_profile,

        prominence=min_prominence,

        distance=min_distance_bins
    )

    if len(peaks) == 0:

        return (
            [],
            min_prominence
        )

    (
        widths,
        _,
        left_ips,
        right_ips

    ) = peak_widths(

        smooth_profile,

        peaks,

        rel_height=BAND_REL_HEIGHT
    )

    index_axis = np.arange(
        len(
            radial_centers
        )
    )

    rings = []

    for k, peak_idx in enumerate(
        peaks
    ):

        neighborhood = range(

            max(
                0,
                peak_idx - 1
            ),

            min(
                len(
                    radial_centers
                ),
                peak_idx + 2
            )
        )

        best_run = 0
        best_start = None
        best_end = None
        best_radial_idx = None

        for radial_idx in neighborhood:

            active_angles = (

                np.isfinite(
                    z_matrix[
                        radial_idx
                    ]
                )

                &

                (
                    z_matrix[
                        radial_idx
                    ]
                    >=
                    SECTOR_Z_THRESHOLD
                )
            )

            (
                run_length,
                run_start,
                run_end

            ) = longest_true_run(
                active_angles
            )

            if run_length > best_run:

                best_run = run_length
                best_start = run_start
                best_end = run_end
                best_radial_idx = radial_idx

        support_deg = (
            best_run
            *
            ANGULAR_BIN_DEG
        )

        if (
            support_deg
            <
            MIN_CONSECUTIVE_ANGLE_DEG
        ):

            continue

        theta_support_min = (
            THETA_MIN
            +
            best_start
            *
            ANGULAR_BIN_DEG
        )

        theta_support_max = (
            THETA_MIN
            +
            (best_end + 1)
            *
            ANGULAR_BIN_DEG
        )

        r_peak = float(
            radial_centers[
                peak_idx
            ]
        )

        r_left = float(
            np.interp(

                left_ips[k],

                index_axis,

                radial_centers
            )
        )

        r_right = float(
            np.interp(

                right_ips[k],

                index_axis,

                radial_centers
            )
        )

        r_left = max(
            r_left,
            R_MIN
        )

        r_right = min(
            r_right,
            R_MAX
        )

        rings.append(
            {
                "peak_index":
                    int(
                        peak_idx
                    ),

                "support_radial_index":
                    int(
                        best_radial_idx
                    ),

                "r":
                    r_peak,

                "r_min":
                    r_left,

                "r_max":
                    r_right,

                "width":
                    r_right
                    -
                    r_left,

                "prominence":
                    float(
                        properties[
                            "prominences"
                        ][k]
                    ),

                "support_deg":
                    float(
                        support_deg
                    ),

                "theta_support_min":
                    float(
                        theta_support_min
                    ),

                "theta_support_max":
                    float(
                        theta_support_max
                    ),

                "score":
                    float(
                        smooth_profile[
                            peak_idx
                        ]
                    ),
            }
        )

    rings.sort(
        key=lambda ring:
        ring["r"]
    )

    # Evitar bandas solapadas.

    for i in range(
        len(rings) - 1
    ):

        current = rings[
            i
        ]

        following = rings[
            i + 1
        ]

        if (
            current["r_max"]
            >
            following["r_min"]
        ):

            midpoint = (
                current["r"]
                +
                following["r"]
            ) / 2.0

            current[
                "r_max"
            ] = min(
                current["r_max"],
                midpoint
            )

            following[
                "r_min"
            ] = max(
                following["r_min"],
                midpoint
            )

            current[
                "width"
            ] = (
                current["r_max"]
                -
                current["r_min"]
            )

            following[
                "width"
            ] = (
                following["r_max"]
                -
                following["r_min"]
            )

    return (
        rings,
        min_prominence
    )


# ============================================================
# PROCESAR UNA IMAGEN
# ============================================================

def process_image(
    path
):

    image = read_edf(
        path
    )

    radius, theta, intensity = (
        image_to_polar_points(

            image,

            CENTER_X,
            CENTER_Y
        )
    )

    (
        matrix,
        counts,
        radial_centers,
        angular_centers

    ) = build_polar_intensity_matrix(

        radius,
        theta,
        intensity
    )

    radial_profile = build_radial_profile(
        matrix
    )

    (
        raw_profile,
        baseline,
        corrected_profile,
        smooth_profile

    ) = correct_radial_background(
        radial_profile
    )

    z_matrix = (
        calculate_sector_zscores(
            matrix
        )
    )

    (
        rings,
        min_prominence

    ) = detect_rings(

        radial_centers,
        smooth_profile,
        z_matrix
    )

    return {

        "image":
            image,

        "matrix":
            matrix,

        "z_matrix":
            z_matrix,

        "radial_centers":
            radial_centers,

        "angular_centers":
            angular_centers,

        "raw_profile":
            raw_profile,

        "baseline":
            baseline,

        "corrected_profile":
            corrected_profile,

        "smooth_profile":
            smooth_profile,

        "rings":
            rings,

        "min_prominence":
            min_prominence,
    }


# ============================================================
# CÍRCULOS
# ============================================================

def circle_coordinates(
    xc,
    yc,
    r
):

    theta = np.linspace(
        0,
        2 * np.pi,
        3000
    )

    x = (
        xc
        +
        r * np.cos(
            theta
        )
    )

    y = (
        yc
        +
        r * np.sin(
            theta
        )
    )

    return (
        x,
        y
    )


# ============================================================
# VISUALIZACIÓN PRINCIPAL
#
# NO SE MODIFICA RESPECTO A LA VERSIÓN ACTUAL.
# ============================================================

def show_detection(
    image,
    path,
    radial_centers,
    raw_profile,
    baseline,
    smooth_profile,
    rings,
    min_prominence
):

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(16, 7)
    )

    ax_image = axes[
        0
    ]

    ax_profile = axes[
        1
    ]

    # ========================================================
    # IMAGEN
    # ========================================================

    x_min = max(
        0,
        int(
            CENTER_X - 20
        )
    )

    x_max = min(
        image.shape[1],
        int(
            CENTER_X
            +
            R_MAX
            +
            30
        )
    )

    y_min = max(
        0,
        int(
            CENTER_Y
            -
            R_MAX
            -
            30
        )
    )

    y_max = min(
        image.shape[0],
        int(
            CENTER_Y
            +
            30
        )
    )

    display = image[
        y_min:y_max,
        x_min:x_max
    ]

    vmin = np.percentile(
        display,
        1
    )

    vmax = np.percentile(
        display,
        99.5
    )

    ax_image.imshow(

        image,

        cmap="inferno",

        origin="upper",

        norm=PowerNorm(
            gamma=0.5,
            vmin=vmin,
            vmax=vmax
        )
    )

    ax_image.plot(

        CENTER_X,
        CENTER_Y,

        marker="+",

        markersize=15,

        markeredgewidth=2.5,

        color="red",

        linestyle="None",

        zorder=20,

        label="Centro fijo"
    )

    # --------------------------------------------------------
    # Anillos
    # --------------------------------------------------------

    for i, ring in enumerate(
        rings,
        start=1
    ):

        # Radio central.

        x, y = circle_coordinates(

            CENTER_X,
            CENTER_Y,

            ring["r"]
        )

        central_line, = ax_image.plot(

            x,
            y,

            linewidth=2,

            label=(
                f"Anillo {i}: "
                f"r={ring['r']:.1f}px"
            )
        )

        ring_color = (
            central_line.get_color()
        )

        # r_min

        x, y = circle_coordinates(

            CENTER_X,
            CENTER_Y,

            ring["r_min"]
        )

        ax_image.plot(

            x,
            y,

            linestyle="--",

            linewidth=1.2,

            color=ring_color,

            alpha=0.8
        )

        # r_max

        x, y = circle_coordinates(

            CENTER_X,
            CENTER_Y,

            ring["r_max"]
        )

        ax_image.plot(

            x,
            y,

            linestyle="--",

            linewidth=1.2,

            color=ring_color,

            alpha=0.8
        )

    ax_image.set_xlim(
        x_min,
        x_max
    )

    ax_image.set_ylim(
        y_max,
        y_min
    )

    ax_image.set_xlabel(
        "x [px]"
    )

    ax_image.set_ylabel(
        "y [px]"
    )

    ax_image.set_title(
        "Anillos detectados"
    )

    ax_image.legend(
        fontsize=8
    )

    # ========================================================
    # PERFIL RADIAL
    # ========================================================

    ax_profile.plot(

        radial_centers,
        raw_profile,

        linewidth=1,

        alpha=0.45,

        label="Perfil radial bruto"
    )

    ax_profile.plot(

        radial_centers,
        baseline,

        linestyle="--",

        linewidth=1.2,

        label="Fondo radial"
    )

    ax_corrected = (
        ax_profile.twinx()
    )

    ax_corrected.plot(

        radial_centers,
        smooth_profile,

        linewidth=1.7,

        color="black",

        label="Perfil corregido"
    )

    for i, ring in enumerate(
        rings,
        start=1
    ):

        line = ax_corrected.axvline(

            ring["r"],

            linewidth=1.8,

            label=(
                f"Anillo {i}"
            )
        )

        color = line.get_color()

        ax_corrected.axvspan(

            ring["r_min"],
            ring["r_max"],

            alpha=0.15,

            color=color
        )

    ax_profile.set_xlabel(
        "Radio [px]"
    )

    ax_profile.set_ylabel(
        "Intensidad"
    )

    ax_corrected.set_ylabel(
        "Intensidad corregida"
    )

    ax_profile.set_title(
        "Perfil radial y bandas detectadas"
    )

    ax_profile.grid(
        alpha=0.25
    )

    handles1, labels1 = (
        ax_profile.get_legend_handles_labels()
    )

    handles2, labels2 = (
        ax_corrected.get_legend_handles_labels()
    )

    ax_profile.legend(

        handles1 + handles2,

        labels1 + labels2,

        fontsize=8,

        loc="upper right"
    )

    fig.suptitle(

        f"{path.name}\n"
        f"Centro fijo = "
        f"({CENTER_X:.1f}, {CENTER_Y:.1f})"
        f"   |   "
        f"Anillos detectados = "
        f"{len(rings)}",

        fontsize=13
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# RESULTADOS INDIVIDUALES EN TERMINAL
# ============================================================

def print_results(
    rings,
    min_prominence
):

    print()

    if len(rings) == 0:

        print(
            "No se detectaron anillos válidos."
        )

        return

    print(
        f"Anillos detectados: "
        f"{len(rings)}"
    )

    print(
        f"Prominencia mínima automática: "
        f"{min_prominence:.3f}"
    )

    print()

    print(
        f"{'#':>3}  "
        f"{'radio':>9}  "
        f"{'r_min':>9}  "
        f"{'r_max':>9}  "
        f"{'ancho':>9}  "
        f"{'prom.':>10}  "
        f"{'soporte':>10}  "
        f"{'intervalo θ':>17}"
    )

    for i, ring in enumerate(
        rings,
        start=1
    ):

        print(

            f"{i:3d}  "

            f"{ring['r']:9.2f}  "

            f"{ring['r_min']:9.2f}  "

            f"{ring['r_max']:9.2f}  "

            f"{ring['width']:9.2f}  "

            f"{ring['prominence']:10.3f}  "

            f"{ring['support_deg']:8.1f}°  "

            f"{ring['theta_support_min']:5.1f}°-"
            f"{ring['theta_support_max']:5.1f}°"
        )


# ============================================================
# ANALIZAR MUCHAS IMÁGENES SIN VISUALIZAR
# ============================================================

def analyze_many_images(
    paths
):

    records = []

    errors = []

    print(
        "\n" +
        "=" * 78
    )

    print(
        "ANÁLISIS GLOBAL DE ANILLOS"
    )

    print(
        "=" * 78
    )

    print(
        f"Imágenes a procesar: "
        f"{len(paths)}"
    )

    print()

    for path in tqdm(
        paths,
        desc="Detectando anillos"
    ):

        try:

            result = process_image(
                path
            )

        except Exception as exc:

            errors.append(
                (
                    str(path),
                    str(exc)
                )
            )

            continue

        for ring in result[
            "rings"
        ]:

            records.append(
                {
                    "path":
                        str(path),

                    "folder":
                        path.parent.name,

                    "filename":
                        path.name,

                    "r":
                        ring["r"],

                    "r_min":
                        ring["r_min"],

                    "r_max":
                        ring["r_max"],

                    "width":
                        ring["width"],

                    "prominence":
                        ring[
                            "prominence"
                        ],

                    "support_deg":
                        ring[
                            "support_deg"
                        ],

                    "theta_min":
                        ring[
                            "theta_support_min"
                        ],

                    "theta_max":
                        ring[
                            "theta_support_max"
                        ],
                }
            )

    detections = pd.DataFrame(
        records
    )

    n_ok = (
        len(paths)
        -
        len(errors)
    )

    print()

    print(
        f"Procesadas correctamente: "
        f"{n_ok}"
    )

    print(
        f"Errores: "
        f"{len(errors)}"
    )

    print(
        f"Detecciones totales de anillos: "
        f"{len(detections)}"
    )

    return (
        detections,
        n_ok,
        errors
    )


# ============================================================
# AGRUPAR DETECCIONES EN FAMILIAS RADIALES
# ============================================================

def build_ring_family_table(
    detections,
    n_images
):
    """
    Agrupa radios similares mediante DBSCAN 1D.

    Ejemplo:

        131, 133, 135
                ↓
              familia 1

        265, 267, 269
                ↓
              familia 2

    etc.

    No se especifica previamente cuántas familias existen.
    """

    if detections.empty:

        return (
            pd.DataFrame(),
            detections.copy()
        )

    # --------------------------------------------------------
    # Número mínimo de observaciones para considerar
    # una familia recurrente.
    # --------------------------------------------------------

    minimum_from_fraction = int(
        np.ceil(
            MIN_FAMILY_IMAGE_FRACTION
            *
            n_images
        )
    )

    min_samples = max(
        MIN_FAMILY_IMAGES,
        minimum_from_fraction
    )

    # --------------------------------------------------------
    # DBSCAN sobre una única dimensión: radio.
    # --------------------------------------------------------

    X = detections[
        ["r"]
    ].to_numpy()

    clustering = DBSCAN(

        eps=RING_FAMILY_EPS_PX,

        min_samples=min_samples
    )

    labels = clustering.fit_predict(
        X
    )

    detections = detections.copy()

    detections[
        "family_raw"
    ] = labels

    # --------------------------------------------------------
    # Construir tabla de familias.
    # --------------------------------------------------------

    rows = []

    valid_labels = [
        label
        for label in np.unique(labels)
        if label != -1
    ]

    for label in valid_labels:

        group = detections[
            detections[
                "family_raw"
            ]
            ==
            label
        ]

        # ----------------------------------------------------
        # Radio robusto
        # ----------------------------------------------------

        r_median = np.median(
            group["r"]
        )

        r_mean = np.mean(
            group["r"]
        )

        r_std = np.std(
            group["r"]
        )

        r_mad = np.median(
            np.abs(
                group["r"]
                -
                r_median
            )
        )

        r_sigma_robust = (
            1.4826 *
            r_mad
        )

        # ----------------------------------------------------
        # Rango robusto 10-90 %
        # ----------------------------------------------------

        r_q10 = np.percentile(
            group["r"],
            10
        )

        r_q90 = np.percentile(
            group["r"],
            90
        )

        # ----------------------------------------------------
        # Banda radial típica
        #
        # Utilizamos las MEDIANAS de los bordes obtenidos
        # independientemente en cada imagen.
        # ----------------------------------------------------

        common_r_min = np.median(
            group["r_min"]
        )

        common_r_max = np.median(
            group["r_max"]
        )

        common_width = (
            common_r_max
            -
            common_r_min
        )

        # ----------------------------------------------------
        # Frecuencia de detección
        # ----------------------------------------------------

        n_detections = len(
            group
        )

        n_unique_images = group[
            "path"
        ].nunique()

        percentage = (
            100.0
            *
            n_unique_images
            /
            n_images
        )

        # ----------------------------------------------------
        # Diagnósticos adicionales
        # ----------------------------------------------------

        prominence_median = np.median(
            group[
                "prominence"
            ]
        )

        support_median = np.median(
            group[
                "support_deg"
            ]
        )

        rows.append(
            {
                "family_raw":
                    label,

                "radio":
                    r_median,

                "radio_mean":
                    r_mean,

                "radio_std":
                    r_std,

                "radio_sigma_robust":
                    r_sigma_robust,

                "r_q10":
                    r_q10,

                "r_q90":
                    r_q90,

                "band_min":
                    common_r_min,

                "band_max":
                    common_r_max,

                "band_width":
                    common_width,

                "detections":
                    n_detections,

                "images":
                    n_unique_images,

                "percentage":
                    percentage,

                "prominence_median":
                    prominence_median,

                "support_median":
                    support_median,
            }
        )

    family_table = pd.DataFrame(
        rows
    )

    if family_table.empty:

        return (
            family_table,
            detections
        )

    # --------------------------------------------------------
    # Ordenar físicamente de dentro hacia fuera.
    # --------------------------------------------------------

    family_table = (
        family_table
        .sort_values(
            "radio"
        )
        .reset_index(
            drop=True
        )
    )

    family_table[
        "anillo"
    ] = np.arange(
        1,
        len(
            family_table
        ) + 1
    )

    # --------------------------------------------------------
    # Sustituir labels de DBSCAN por Anillo 1, 2...
    # --------------------------------------------------------

    label_to_ring = dict(
        zip(
            family_table[
                "family_raw"
            ],
            family_table[
                "anillo"
            ]
        )
    )

    detections[
        "family"
    ] = detections[
        "family_raw"
    ].map(
        label_to_ring
    )

    return (
        family_table,
        detections
    )


# ============================================================
# MOSTRAR TABLA GLOBAL
# ============================================================

def print_family_table(
    family_table,
    detections,
    n_images
):

    print(
        "\n" +
        "=" * 105
    )

    print(
        "FAMILIAS RADIALES RECURRENTES"
    )

    print(
        "=" * 105
    )

    print(
        f"Imágenes analizadas correctamente: "
        f"{n_images}"
    )

    if family_table.empty:

        print(
            "\nNo se encontraron familias radiales recurrentes."
        )

        return

    noise_count = int(
        (
            detections[
                "family_raw"
            ]
            ==
            -1
        ).sum()
    )

    print(
        f"Familias encontradas: "
        f"{len(family_table)}"
    )

    print(
        f"Detecciones no asignadas a una familia: "
        f"{noise_count}"
    )

    print()

    print(
        f"{'Anillo':>7}  "
        f"{'Radio':>9}  "
        f"{'r 10-90%':>15}  "
        f"{'Banda común':>20}  "
        f"{'Ancho':>8}  "
        f"{'Imgs':>7}  "
        f"{'% imgs':>8}  "
        f"{'σrob r':>9}"
    )

    print(
        "-" * 105
    )

    for _, row in family_table.iterrows():

        r_range = (
            f"{row['r_q10']:.1f}-"
            f"{row['r_q90']:.1f}"
        )

        band = (
            f"[{row['band_min']:.1f}, "
            f"{row['band_max']:.1f}]"
        )

        print(

            f"{int(row['anillo']):7d}  "

            f"{row['radio']:9.2f}  "

            f"{r_range:>15}  "

            f"{band:>20}  "

            f"{row['band_width']:8.2f}  "

            f"{int(row['images']):7d}  "

            f"{row['percentage']:7.1f}%  "

            f"{row['radio_sigma_robust']:9.2f}"
        )

    print()

    print(
        "NOTA:"
    )

    print(
        "El porcentaje indica en cuántas imágenes se DETECTA "
        "el anillo, no en cuántas imágenes existe físicamente."
    )

    print(
        "Un anillo puede existir pero ser demasiado débil "
        "para superar los criterios de detección."
    )


# ============================================================
# VALIDACIÓN VISUAL DE 15 IMÁGENES
# ============================================================

def run_visual_validation(
    paths
):

    print(
        "\n\n" +
        "=" * 78
    )

    print(
        "VALIDACIÓN VISUAL"
    )

    print(
        "=" * 78
    )

    print(
        f"Imágenes visualizadas: "
        f"{len(paths)}"
    )

    print(
        f"Semilla: "
        f"{VISUAL_RANDOM_SEED}"
    )

    for image_number, path in enumerate(
        paths,
        start=1
    ):

        print(
            "\n\n" +
            "=" * 90
        )

        print(
            f"IMAGEN "
            f"{image_number}/"
            f"{len(paths)}"
        )

        print(
            path
        )

        print(
            "=" * 90
        )

        try:

            result = process_image(
                path
            )

        except Exception as exc:

            print(
                f"ERROR: {exc}"
            )

            continue

        print_results(

            result[
                "rings"
            ],

            result[
                "min_prominence"
            ]
        )

        show_detection(

            result[
                "image"
            ],

            path,

            result[
                "radial_centers"
            ],

            result[
                "raw_profile"
            ],

            result[
                "baseline"
            ],

            result[
                "smooth_profile"
            ],

            result[
                "rings"
            ],

            result[
                "min_prominence"
            ]
        )


# ============================================================
# MAIN
# ============================================================

def main():

    # ========================================================
    # 1. Encontrar dataset
    # ========================================================

    files = find_valid_edfs(
        ROOT
    )

    valid_folders = {
        p.parent
        for p in files
    }

    print(
        "\n" +
        "=" * 78
    )

    print(
        "DATASET"
    )

    print(
        "=" * 78
    )

    print(
        f"Carpetas experimentales válidas: "
        f"{len(valid_folders)}"
    )

    print(
        f"EDF válidos encontrados: "
        f"{len(files)}"
    )

    print(
        f"Centro fijo: "
        f"({CENTER_X:.1f}, {CENTER_Y:.1f})"
    )

    # ========================================================
    # 2. Seleccionar muestra GLOBAL
    # ========================================================

    analysis_paths = choose_subset(

        files,

        N_ANALYSIS,

        ANALYSIS_RANDOM_SEED
    )

    # ========================================================
    # 3. Analizar N imágenes SIN figuras
    # ========================================================

    (
        detections,
        n_images_ok,
        errors

    ) = analyze_many_images(
        analysis_paths
    )

    # ========================================================
    # 4. Encontrar familias radiales automáticamente
    # ========================================================

    (
        family_table,
        detections_with_family

    ) = build_ring_family_table(

        detections,

        n_images_ok
    )

    # ========================================================
    # 5. Mostrar tabla global
    # ========================================================

    print_family_table(

        family_table,

        detections_with_family,

        n_images_ok
    )

    # ========================================================
    # 6. Seleccionar SIEMPRE 15 imágenes para visualización
    #
    # Esta selección es independiente de N_ANALYSIS.
    # ========================================================

    visual_paths = choose_subset(

        files,

        N_VISUAL,

        VISUAL_RANDOM_SEED
    )

    # ========================================================
    # 7. Mostrar las visualizaciones actuales
    # ========================================================

    run_visual_validation(
        visual_paths
    )


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":
    main()