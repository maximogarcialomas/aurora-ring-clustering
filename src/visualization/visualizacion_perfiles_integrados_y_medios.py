

from pathlib import Path

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import SymLogNorm


# ============================================================
# CONFIGURACIÓN
# ============================================================

# ------------------------------------------------------------
# IMÁGENES A ANALIZAR
# ------------------------------------------------------------
#
# Una imagen:
#
# IMAGE_PATHS = [
#     Path("/ruta/a/imagen_1.edf"),
# ]
#
# Dos imágenes:
#
# IMAGE_PATHS = [
#     Path("/ruta/a/imagen_1.edf"),
#     Path("/ruta/a/imagen_2.edf"),
# ]
#
IMAGE_PATHS = [
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_1_10/rayonix_d0805_1_10_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_01_10/rayonix_d0805_01_10_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_3_10/rayonix_d0805_3_10_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_03_10/rayonix_d0805_03_10_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_5_10/rayonix_d0805_5_10_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_10_10/rayonix_d0805_10_10_000_0004.edf"
    ),
]

IMAGE_PATHS = [
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d2420_10_1/rayonix_d2420_10_1_002_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d2420_03_1/rayonix_d2420_03_1_002_0004.edf"
    ),
]
from pathlib import Path

IMAGE_PATHS = [
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d1605_3_5/rayonix_d1605_3_5_003_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0812_3_3/rayonix_d0812_3_3_002_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_03_10/rayonix_d0805_03_10_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d1612_03_1/rayonix_d1612_03_1_002_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_03_10/rayonix_d0805_03_10_003_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d1612_03_1/rayonix_d1612_03_1_000_0000.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d2412_01_3/rayonix_d2412_01_3_001_0003.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0820_1_10/rayonix_d0820_1_10_001_0000.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0820_1_03/rayonix_d0820_1_03_001_0001.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0812_3_03/rayonix_d0812_3_03_002_0003.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d1605_3_1/rayonix_d1605_3_1_003_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0812_01_01/rayonix_d0812_01_01_001_0002.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0805_03_5/rayonix_d0805_03_5_000_0004.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d0820_03_5/rayonix_d0820_03_5_003_0001.edf"
    ),
    Path(
        "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
        "d1605_3_3/rayonix_d1605_3_3_001_0002.edf"
    ),
]


# Guardado opcional de los perfiles.
SAVE_PROFILES_CSV = False

PROFILES_OUTPUT_DIR = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
    "a_visualizaciones/perfiles"
)

# ------------------------------------------------------------
# PREPROCESAMIENTO
# ------------------------------------------------------------

TOP_CROP_PIXELS = 175

NORMALIZATION_PERCENTILE = 99.5
NORMALIZATION_MAX = 1.0

# Fondo mediante moda aproximada del histograma.
HISTOGRAM_BINS = 512
BACKGROUND_PERCENTILE_LOW = 1.0
BACKGROUND_PERCENTILE_HIGH = 99.0

# Tras restar el fondo, los valores negativos se ponen a cero.
CLIP_NEGATIVE_VALUES = True

# ------------------------------------------------------------
# GEOMETRÍA
# ------------------------------------------------------------

# Centro global en coordenadas del EDF original:
# x = columna, y = fila.
#
# Quitar la banda superior visible elimina las últimas filas del array
# porque se representa con origin="lower". Por tanto, CENTER_X y CENTER_Y
# no cambian al eliminar los 175 píxeles superiores.
CENTER_X = 119.0
CENTER_Y = 2702.0

# Familias radiales detectadas previamente.
RING_FAMILIES = {
    "A1": (119.9, 146.5),
    "A2": (251.3, 282.1),
    "A3": (388.7, 421.2),
    "A4": (485.7, 516.8),
    "A5": (574.0, 603.9),
}

# ------------------------------------------------------------
# PERFIL ANGULAR
# ------------------------------------------------------------
#
# Convención:
#   chi = 0°  -> vertical hacia abajo desde el centro
#   chi = 90° -> horizontal hacia la derecha
#
ANGLE_MIN = 0.0
ANGLE_MAX = 88.0
ANGLE_BIN_WIDTH = 1.0

# ------------------------------------------------------------
# PERFIL RADIAL
# ------------------------------------------------------------

RADIAL_MIN = 0.0
RADIAL_MAX = 700.0
RADIAL_BIN_WIDTH = 1.0

# ------------------------------------------------------------
# VISUALIZACIÓN
# ------------------------------------------------------------

COLORMAP = "inferno"

# Percentil utilizado SOLO para fijar el máximo de las escalas
# de color comunes. No modifica los datos del pipeline.
DISPLAY_PERCENTILE = 99.5


# ============================================================
# CARGA
# ============================================================


def load_edf_image(
    edf_path: Path,
) -> np.ndarray:
    """Carga un EDF bidimensional como float32."""
    if not edf_path.exists():
        raise FileNotFoundError(
            f"No existe el EDF:\n{edf_path}"
        )

    edf = fabio.open(
        str(edf_path)
    )

    image = edf.data

    if image.ndim != 2:
        raise ValueError(
            f"La imagen debe ser 2D. Shape encontrada: {image.shape}"
        )

    image = image.astype(
        np.float32,
        copy=False,
    )

    if not np.all(
        np.isfinite(image)
    ):
        raise ValueError(
            "La imagen contiene NaN o infinitos."
        )

    return image


# ============================================================
# PREPROCESAMIENTO
# ============================================================


def crop_visible_top_band(
    image: np.ndarray,
    crop_pixels: int = TOP_CROP_PIXELS,
) -> np.ndarray:
    """
    Elimina la banda superior visible.

    Como la imagen se representa con origin="lower",
    la parte superior visible corresponde a las últimas filas.
    """
    if crop_pixels < 0:
        raise ValueError(
            "crop_pixels no puede ser negativo."
        )

    if crop_pixels == 0:
        return image.copy()

    if crop_pixels >= image.shape[0]:
        raise ValueError(
            "El recorte es mayor o igual que la altura de la imagen."
        )

    return image[
        :-crop_pixels,
        :
    ].copy()


def normalize_by_percentile(
    image: np.ndarray,
    percentile: float = NORMALIZATION_PERCENTILE,
    output_max: float = NORMALIZATION_MAX,
) -> tuple[np.ndarray, float]:
    """
    Normaliza por P99.5 de CADA imagen:

        I_norm = I / P99.5

    Después se satura en [0, 1].

    IMPORTANTE:
    esta es una transformación real de los datos, no solo de visualización.
    """
    if not 0 < percentile <= 100:
        raise ValueError(
            "El percentil debe estar entre 0 y 100."
        )

    if output_max <= 0:
        raise ValueError(
            "output_max debe ser positivo."
        )

    valid_values = image[
        np.isfinite(image)
        & (image >= 0)
    ]

    if valid_values.size == 0:
        raise ValueError(
            "No hay intensidades válidas para normalizar."
        )

    scale_value = float(
        np.percentile(
            valid_values,
            percentile,
        )
    )

    if (
        not np.isfinite(scale_value)
        or scale_value <= 0
    ):
        raise ValueError(
            f"P{percentile} no es válido: {scale_value}"
        )

    normalized = (
        image
        / scale_value
    ) * output_max

    normalized = np.clip(
        normalized,
        0.0,
        output_max,
    )

    return (
        normalized.astype(
            np.float32,
            copy=False,
        ),
        scale_value,
    )


def get_valid_background_values(
    image: np.ndarray,
) -> np.ndarray:
    """Valores finitos y positivos usados para estimar el fondo."""
    values = np.asarray(
        image
    ).ravel()

    values = values[
        np.isfinite(values)
        & (values > 0)
    ]

    if values.size == 0:
        raise ValueError(
            "No hay valores válidos para estimar el fondo."
        )

    return values


def calculate_background_histogram(
    image: np.ndarray,
    number_of_bins: int = HISTOGRAM_BINS,
) -> dict:
    """
    Calcula el histograma robusto usado para estimar el fondo.

    Procedimiento:
      1. valores finitos y positivos;
      2. restringir a [P1, P99];
      3. construir histograma;
      4. fondo = centro del bin con mayor frecuencia.
    """
    if number_of_bins < 2:
        raise ValueError(
            "number_of_bins debe ser al menos 2."
        )

    values = get_valid_background_values(
        image
    )

    lower_limit, upper_limit = np.percentile(
        values,
        (
            BACKGROUND_PERCENTILE_LOW,
            BACKGROUND_PERCENTILE_HIGH,
        ),
    )

    if np.isclose(
        lower_limit,
        upper_limit,
    ):
        background_value = float(
            np.median(values)
        )

        return {
            "histogram": np.array(
                [values.size],
                dtype=np.int64,
            ),
            "bin_edges": np.array(
                [
                    background_value - 0.5,
                    background_value + 0.5,
                ],
                dtype=np.float64,
            ),
            "mode_index": 0,
            "background_value": background_value,
            "lower_limit": float(lower_limit),
            "upper_limit": float(upper_limit),
        }

    robust_values = values[
        (values >= lower_limit)
        & (values <= upper_limit)
    ]

    histogram, bin_edges = np.histogram(
        robust_values,
        bins=number_of_bins,
        range=(
            lower_limit,
            upper_limit,
        ),
    )

    mode_index = int(
        np.argmax(histogram)
    )

    background_value = float(
        (
            bin_edges[mode_index]
            + bin_edges[mode_index + 1]
        )
        / 2.0
    )

    return {
        "histogram": histogram,
        "bin_edges": bin_edges,
        "mode_index": mode_index,
        "background_value": background_value,
        "lower_limit": float(lower_limit),
        "upper_limit": float(upper_limit),
    }


def subtract_background(
    image: np.ndarray,
    background_value: float,
    clip_negative: bool = CLIP_NEGATIVE_VALUES,
) -> np.ndarray:
    """
    Resta el fondo escalar estimado mediante la moda.

    Si clip_negative=True:
        valores < 0 -> 0
    """
    corrected = (
        image.astype(
            np.float32,
            copy=False,
        )
        - np.float32(
            background_value
        )
    )

    if clip_negative:
        corrected = np.clip(
            corrected,
            0.0,
            None,
        )

    return corrected.astype(
        np.float32,
        copy=False,
    )


# ============================================================
# GEOMETRÍA POLAR
# ============================================================


def calculate_polar_geometry(
    image_shape: tuple[int, int],
    center_x: float = CENTER_X,
    center_y: float = CENTER_Y,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Calcula radio r y ángulo chi de cada píxel.

    Convención:
        chi = 0°  -> vertical hacia abajo
        chi = 90° -> horizontal hacia la derecha

    Con origin="lower":

        dx = x - center_x
        dy = center_y - y
        chi = atan2(dx, dy)
    """
    height, width = image_shape

    if not 0 <= center_x < width:
        raise ValueError(
            f"CENTER_X={center_x} fuera del ancho {width}."
        )

    if not 0 <= center_y < height:
        raise ValueError(
            f"CENTER_Y={center_y} fuera de la altura {height}."
        )

    yy, xx = np.indices(
        image_shape,
        dtype=np.float32,
    )

    dx = (
        xx
        - np.float32(center_x)
    )

    dy = (
        np.float32(center_y)
        - yy
    )

    radius = np.sqrt(
        dx * dx
        + dy * dy
    )

    angle_deg = np.degrees(
        np.arctan2(
            dx,
            dy,
        )
    )

    return (
        radius.astype(
            np.float32,
            copy=False,
        ),
        angle_deg.astype(
            np.float32,
            copy=False,
        ),
    )


def create_ring_family_masks(
    radius: np.ndarray,
) -> dict[str, np.ndarray]:
    """Crea una máscara booleana independiente para A1-A5."""
    masks = {}

    for family_name, (
        r_min,
        r_max,
    ) in RING_FAMILIES.items():

        masks[
            family_name
        ] = (
            (radius >= r_min)
            & (radius <= r_max)
        )

    return masks


def apply_all_ring_masks(
    image: np.ndarray,
    family_masks: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Conserva únicamente los píxeles pertenecientes a A1-A5."""
    total_mask = np.zeros(
        image.shape,
        dtype=bool,
    )

    for mask in family_masks.values():
        total_mask |= mask

    masked_image = np.where(
        total_mask,
        image,
        0.0,
    )

    return (
        masked_image.astype(
            np.float32,
            copy=False,
        ),
        total_mask,
    )


# ============================================================
# PERFIL ANGULAR INTEGRADO
# ============================================================


def build_angle_bins(
    angle_min: float = ANGLE_MIN,
    angle_max: float = ANGLE_MAX,
    bin_width: float = ANGLE_BIN_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye los bordes y centros de los sectores angulares."""
    if bin_width <= 0:
        raise ValueError(
            "ANGLE_BIN_WIDTH debe ser positivo."
        )

    if angle_max <= angle_min:
        raise ValueError(
            "ANGLE_MAX debe ser mayor que ANGLE_MIN."
        )

    edges = np.arange(
        angle_min,
        angle_max + bin_width,
        bin_width,
        dtype=np.float32,
    )

    if edges[-1] > angle_max:
        edges[-1] = angle_max

    centers = (
        edges[:-1]
        + edges[1:]
    ) / 2.0

    return edges, centers


def integrate_angular_profile(
    image: np.ndarray,
    family_mask: np.ndarray,
    angle_deg: np.ndarray,
    angle_edges: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Integra la intensidad de una familia radial en cada sector angular.

    Para cada sector:

        I(chi_i) = SUMA de intensidades de los píxeles

    NO se divide por el número de píxeles.
    """
    integrated_intensity = np.zeros(
        len(angle_edges) - 1,
        dtype=np.float64,
    )

    pixel_counts = np.zeros(
        len(angle_edges) - 1,
        dtype=np.int64,
    )

    for index in range(
        len(angle_edges) - 1
    ):
        chi_min = angle_edges[
            index
        ]

        chi_max = angle_edges[
            index + 1
        ]

        sector_mask = (
            family_mask
            & (angle_deg >= chi_min)
            & (angle_deg < chi_max)
        )

        sector_values = image[
            sector_mask
        ]

        if sector_values.size > 0:
            integrated_intensity[
                index
            ] = np.sum(
                sector_values,
                dtype=np.float64,
            )

            pixel_counts[
                index
            ] = sector_values.size

    return (
        integrated_intensity,
        pixel_counts,
    )


def calculate_all_angular_profiles(
    image: np.ndarray,
    family_masks: dict[str, np.ndarray],
    angle_deg: np.ndarray,
) -> tuple[
    np.ndarray,
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    """Calcula el perfil angular integrado para A1-A5."""
    angle_edges, angle_centers = build_angle_bins()

    profiles = {}
    pixel_counts = {}

    for (
        family_name,
        family_mask,
    ) in family_masks.items():

        profile, counts = integrate_angular_profile(
            image=image,
            family_mask=family_mask,
            angle_deg=angle_deg,
            angle_edges=angle_edges,
        )

        profiles[
            family_name
        ] = profile

        pixel_counts[
            family_name
        ] = counts

    return (
        angle_centers,
        profiles,
        pixel_counts,
    )


def calculate_mean_angular_profiles(
    profiles: dict[str, np.ndarray],
    pixel_counts: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """
    Calcula la intensidad media por píxel para cada familia angular.

    Para cada familia k y cada bin angular chi:

        I_mean_k(chi) = I_integrated_k(chi) / N_pix_k(chi)

    Esto permite comparar mejor la intensidad entre A1-A5,
    eliminando el efecto del distinto número de píxeles por sector.
    """
    mean_profiles = {}

    for family_name in RING_FAMILIES:
        integrated = np.asarray(
            profiles[family_name],
            dtype=np.float64,
        )

        counts = np.asarray(
            pixel_counts[family_name],
            dtype=np.int64,
        )

        mean_profile = np.zeros_like(
            integrated,
            dtype=np.float64,
        )

        valid = counts > 0

        mean_profile[valid] = (
            integrated[valid]
            / counts[valid]
        )

        mean_profiles[family_name] = mean_profile

    return mean_profiles


def angular_profiles_to_dataframe(
    angle_centers: np.ndarray,
    profiles: dict[str, np.ndarray],
    pixel_counts: dict[str, np.ndarray],
    mean_profiles: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Convierte los perfiles angulares a DataFrame.

    Para cada familia guarda:
      - I_A*: intensidad integrada
      - n_pix_A*: número de píxeles del sector
      - I_mean_A*: intensidad media por píxel
    """
    data = {
        "chi_deg": angle_centers,
    }

    for family_name in RING_FAMILIES:
        data[
            f"I_{family_name}"
        ] = profiles[
            family_name
        ]

        data[
            f"n_pix_{family_name}"
        ] = pixel_counts[
            family_name
        ]

        data[
            f"I_mean_{family_name}"
        ] = mean_profiles[
            family_name
        ]

    return pd.DataFrame(
        data
    )


# ============================================================
# PERFIL RADIAL INTEGRADO
# ============================================================


def build_radial_bins(
    radial_min: float = RADIAL_MIN,
    radial_max: float = RADIAL_MAX,
    bin_width: float = RADIAL_BIN_WIDTH,
) -> tuple[np.ndarray, np.ndarray]:
    """Construye los bins radiales."""
    if bin_width <= 0:
        raise ValueError(
            "RADIAL_BIN_WIDTH debe ser positivo."
        )

    if radial_max <= radial_min:
        raise ValueError(
            "RADIAL_MAX debe ser mayor que RADIAL_MIN."
        )

    edges = np.arange(
        radial_min,
        radial_max + bin_width,
        bin_width,
        dtype=np.float32,
    )

    if edges[-1] > radial_max:
        edges[-1] = radial_max

    centers = (
        edges[:-1]
        + edges[1:]
    ) / 2.0

    return edges, centers


def calculate_radial_profile(
    image: np.ndarray,
    radius: np.ndarray,
    angle_deg: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """
    Calcula I(r) integrado dentro del intervalo angular [0°, 88°).

    Para cada bin radial:

        I(r_i) = SUMA de intensidades

    NO se divide por el número de píxeles.
    """
    (
        radial_edges,
        radial_centers,
    ) = build_radial_bins()

    integrated_intensity = np.zeros(
        len(radial_edges) - 1,
        dtype=np.float64,
    )

    pixel_counts = np.zeros(
        len(radial_edges) - 1,
        dtype=np.int64,
    )

    angular_mask = (
        (angle_deg >= ANGLE_MIN)
        & (angle_deg < ANGLE_MAX)
    )

    for index in range(
        len(radial_edges) - 1
    ):
        r_min = radial_edges[
            index
        ]

        r_max = radial_edges[
            index + 1
        ]

        radial_mask = (
            angular_mask
            & (radius >= r_min)
            & (radius < r_max)
        )

        values = image[
            radial_mask
        ]

        if values.size > 0:
            integrated_intensity[
                index
            ] = np.sum(
                values,
                dtype=np.float64,
            )

            pixel_counts[
                index
            ] = values.size

    return (
        radial_centers,
        integrated_intensity,
        pixel_counts,
    )


def calculate_mean_radial_profile(
    radial_profile: np.ndarray,
    radial_pixel_counts: np.ndarray,
) -> np.ndarray:
    """
    Calcula la intensidad radial media por píxel.

    Para cada bin radial r:

        I_mean(r) = I_integrated(r) / N_pix(r)

    Esto elimina el efecto geométrico de que los bins a radios
    mayores contienen más píxeles.
    """
    integrated = np.asarray(
        radial_profile,
        dtype=np.float64,
    )

    counts = np.asarray(
        radial_pixel_counts,
        dtype=np.int64,
    )

    mean_profile = np.zeros_like(
        integrated,
        dtype=np.float64,
    )

    valid = counts > 0

    mean_profile[valid] = (
        integrated[valid]
        / counts[valid]
    )

    return mean_profile


def radial_profile_to_dataframe(
    radial_centers: np.ndarray,
    radial_profile: np.ndarray,
    radial_pixel_counts: np.ndarray,
    mean_radial_profile: np.ndarray,
) -> pd.DataFrame:
    """
    Convierte el perfil radial a DataFrame.

    Guarda:
      - I_radial: intensidad integrada
      - n_pix: número de píxeles del bin
      - I_radial_mean: intensidad media por píxel
    """
    return pd.DataFrame(
        {
            "r_px": radial_centers,
            "I_radial": radial_profile,
            "n_pix": radial_pixel_counts,
            "I_radial_mean": mean_radial_profile,
        }
    )


# ============================================================
# ESCALAS DE COLOR COMUNES
# ============================================================


def calculate_common_raw_norm(
    results: list[dict],
) -> SymLogNorm:
    """
    Calcula UNA escala de color para todos los EDF originales.

    Esa misma escala se reutiliza después en las imágenes
    sin los 175 píxeles superiores.

    Consecuencia:
        mismo valor de intensidad EDF -> mismo color
    entre imágenes y entre esas dos etapas.
    """
    all_values = np.concatenate(
        [
            result[
                "original"
            ].ravel()
            for result in results
        ]
    )

    valid_values = all_values[
        np.isfinite(all_values)
        & (all_values >= 0)
    ]

    if valid_values.size == 0:
        common_vmax = 1.0
    else:
        common_vmax = float(
            np.percentile(
                valid_values,
                DISPLAY_PERCENTILE,
            )
        )

        if (
            not np.isfinite(common_vmax)
            or common_vmax <= 0
        ):
            common_vmax = float(
                np.max(valid_values)
            )

        if (
            not np.isfinite(common_vmax)
            or common_vmax <= 0
        ):
            common_vmax = 1.0

    return SymLogNorm(
        linthresh=1.0,
        base=10,
        vmin=0.0,
        vmax=common_vmax,
    )


def calculate_common_processed_vmax(
    results: list[dict],
) -> float:
    """
    Calcula UN vmax común usando las imágenes sin fondo.

    Este mismo vmax se reutiliza para:
      - background_corrected
      - masked_image_full

    Por tanto, aplicar la máscara no cambia el color
    de los píxeles que se conservan.
    """
    all_values = np.concatenate(
        [
            result[
                "background_corrected"
            ].ravel()
            for result in results
        ]
    )

    valid_values = all_values[
        np.isfinite(all_values)
        & (all_values > 0)
    ]

    if valid_values.size == 0:
        return 1.0

    common_vmax = float(
        np.percentile(
            valid_values,
            DISPLAY_PERCENTILE,
        )
    )

    if (
        not np.isfinite(common_vmax)
        or common_vmax <= 0
    ):
        common_vmax = float(
            np.max(valid_values)
        )

    if (
        not np.isfinite(common_vmax)
        or common_vmax <= 0
    ):
        common_vmax = 1.0

    return common_vmax


# ============================================================
# VISUALIZACIÓN DE IMÁGENES
# ============================================================


def create_grid_axes(
    n_items: int,
    figure_title: str,
    max_columns: int = 4,
    item_width: float = 4.5,
    item_height: float = 4.5,
):
    """
    Crea un grid:

      - 1 imagen -> un panel
      - varias   -> grid automático
    """
    if n_items < 1:
        raise ValueError(
            "n_items debe ser al menos 1."
        )

    n_columns = min(
        max_columns,
        n_items,
    )

    n_rows = int(
        np.ceil(
            n_items
            / n_columns
        )
    )

    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(
            item_width
            * n_columns,
            item_height
            * n_rows,
        ),
        constrained_layout=True,
    )

    axes = np.atleast_1d(
        axes
    ).ravel()

    figure.suptitle(
        figure_title,
        fontsize=15,
        fontweight="bold",
    )

    return (
        figure,
        axes,
    )


def hide_unused_axes(
    axes,
    n_used: int,
) -> None:
    """Oculta los paneles sobrantes de un grid."""
    for axis in axes[
        n_used:
    ]:
        axis.axis(
            "off"
        )


def show_image_stage(
    results: list[dict],
    image_key: str,
    figure_title: str,
    title_builder,
    display_mode: str,
    common_raw_norm: SymLogNorm | None = None,
    common_processed_vmax: float | None = None,
    center_key: tuple[str, str] | None = None,
) -> None:
    """
    Muestra una etapa en una figura independiente.

    Escalas:
      raw:
        usa common_raw_norm.

      normalized:
        usa siempre [0, 1].

      processed:
        usa [0, common_processed_vmax].
    """
    (
        figure,
        axes,
    ) = create_grid_axes(
        n_items=len(results),
        figure_title=figure_title,
    )

    last_mappable = None

    for axis, result in zip(
        axes,
        results,
    ):
        image = result[
            image_key
        ]

        if display_mode == "raw":
            if common_raw_norm is None:
                raise ValueError(
                    "Falta common_raw_norm."
                )

            last_mappable = axis.imshow(
                image,
                origin="lower",
                cmap=COLORMAP,
                norm=common_raw_norm,
                aspect="equal",
            )

            colorbar_label = (
                "Intensidad EDF"
            )

        elif display_mode == "normalized":
            last_mappable = axis.imshow(
                image,
                origin="lower",
                cmap=COLORMAP,
                vmin=0.0,
                vmax=NORMALIZATION_MAX,
                aspect="equal",
            )

            colorbar_label = (
                "Intensidad normalizada"
            )

        elif display_mode == "processed":
            if common_processed_vmax is None:
                raise ValueError(
                    "Falta common_processed_vmax."
                )

            last_mappable = axis.imshow(
                image,
                origin="lower",
                cmap=COLORMAP,
                vmin=0.0,
                vmax=common_processed_vmax,
                aspect="equal",
            )

            colorbar_label = (
                "Intensidad normalizada sin fondo"
            )

        else:
            raise ValueError(
                f"display_mode desconocido: {display_mode}"
            )

        if center_key is not None:
            center_x = result[
                center_key[0]
            ]

            center_y = result[
                center_key[1]
            ]

            axis.scatter(
                center_x,
                center_y,
                marker="+",
                s=90,
                linewidths=1.5,
            )

        axis.set_title(
            title_builder(
                result
            ),
            fontsize=9,
        )

        axis.set_xlabel(
            "x [px]"
        )

        axis.set_ylabel(
            "y [px]"
        )

    hide_unused_axes(
        axes,
        len(results),
    )

    if last_mappable is not None:
        figure.colorbar(
            last_mappable,
            ax=list(
                axes[
                    :len(results)
                ]
            ),
            shrink=0.85,
            pad=0.02,
            label=colorbar_label,
        )

    plt.show()


def show_histogram_stage(
    results: list[dict],
) -> None:
    """
    Muestra los histogramas usados para estimar el fondo.

    Todos los histogramas comparten el mismo rango X
    para que una misma intensidad normalizada ocupe
    la misma posición horizontal.
    """
    (
        figure,
        axes,
    ) = create_grid_axes(
        n_items=len(results),
        figure_title=(
            "Histograma de intensidad y estimación del fondo por la moda"
        ),
        item_width=5.5,
        item_height=4.5,
    )

    common_xmax = max(
        float(
            result[
                "histogram_info"
            ][
                "upper_limit"
            ]
        )
        for result in results
    )

    if (
        not np.isfinite(common_xmax)
        or common_xmax <= 0
    ):
        common_xmax = 1.0

    for axis, result in zip(
        axes,
        results,
    ):
        histogram_info = result[
            "histogram_info"
        ]

        histogram = histogram_info[
            "histogram"
        ]

        bin_edges = histogram_info[
            "bin_edges"
        ]

        mode_index = histogram_info[
            "mode_index"
        ]

        background_value = histogram_info[
            "background_value"
        ]

        bin_centers = (
            bin_edges[:-1]
            + bin_edges[1:]
        ) / 2.0

        bin_widths = np.diff(
            bin_edges
        )

        axis.bar(
            bin_centers,
            histogram,
            width=bin_widths,
            alpha=0.75,
            linewidth=0,
        )

        axis.axvline(
            background_value,
            linestyle="--",
            linewidth=2,
            label=(
                f"Moda = "
                f"{background_value:.6g}"
            ),
        )

        if histogram.size > mode_index:
            axis.scatter(
                [
                    bin_centers[
                        mode_index
                    ]
                ],
                [
                    histogram[
                        mode_index
                    ]
                ],
                zorder=3,
            )

        axis.set_title(
            result[
                "name"
            ],
            fontsize=9,
        )

        axis.set_xlabel(
            (
                f"Intensidad normalizada "
                f"por P{NORMALIZATION_PERCENTILE}"
            )
        )

        axis.set_ylabel(
            "Número de píxeles"
        )

        axis.set_xlim(
            0.0,
            common_xmax,
        )

        axis.legend(
            frameon=False,
            fontsize=8,
        )

        axis.grid(
            axis="y",
            linestyle="--",
            alpha=0.25,
        )

    hide_unused_axes(
        axes,
        len(results),
    )

    plt.show()


# ============================================================
# VISUALIZACIÓN DE PERFILES ANGULARES
# ============================================================



def calculate_common_angular_ylim_for_key(
    results: list[dict],
    profile_key: str,
) -> tuple[float, float]:
    """
    Calcula una escala Y común para una colección de perfiles
    angulares almacenados en result[profile_key].

    Se consideran:
      - todas las imágenes;
      - todas las familias A1-A5.
    """
    all_values = []

    for result in results:
        for family_name in RING_FAMILIES:
            all_values.append(
                np.asarray(
                    result[
                        profile_key
                    ][
                        family_name
                    ],
                    dtype=np.float64,
                )
            )

    all_values = np.concatenate(
        all_values
    )

    finite_values = all_values[
        np.isfinite(all_values)
    ]

    if finite_values.size == 0:
        return 0.0, 1.0

    ymin = float(
        np.min(finite_values)
    )

    ymax = float(
        np.max(finite_values)
    )

    if ymin >= 0:
        ymin = 0.0

    if np.isclose(
        ymin,
        ymax,
    ):
        ymax = ymin + 1.0

    ymax += 0.03 * (
        ymax - ymin
    )

    return ymin, ymax


def show_angular_profiles_matrix_for_key(
    results: list[dict],
    profile_key: str,
    common_ymin: float,
    common_ymax: float,
    figure_title: str,
    y_label: str,
) -> None:
    """
    Muestra perfiles angulares en una matriz:

      filas    -> A1, A2, A3, A4, A5
      columnas -> imágenes

    profile_key selecciona qué conjunto de perfiles mostrar.
    """
    n_images = len(
        results
    )

    n_families = len(
        RING_FAMILIES
    )

    figure, axes = plt.subplots(
        n_families,
        n_images,
        figsize=(
            5.0 * n_images,
            3.2 * n_families,
        ),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    family_items = list(
        RING_FAMILIES.items()
    )

    for row_index, (
        family_name,
        (
            r_min,
            r_max,
        ),
    ) in enumerate(
        family_items
    ):

        for (
            column_index,
            result,
        ) in enumerate(
            results
        ):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.plot(
                result[
                    "angle_centers"
                ],
                result[
                    profile_key
                ][
                    family_name
                ],
                linewidth=1.5,
            )

            axis.set_xlim(
                ANGLE_MIN,
                ANGLE_MAX,
            )

            axis.set_ylim(
                common_ymin,
                common_ymax,
            )

            axis.grid(
                linestyle="--",
                alpha=0.25,
            )

            if row_index == 0:
                axis.set_title(
                    result[
                        "name"
                    ],
                    fontsize=10,
                    fontweight="bold",
                )

            if column_index == 0:
                axis.set_ylabel(
                    (
                        f"{family_name}\n"
                        f"r=[{r_min:.1f}, "
                        f"{r_max:.1f}] px\n"
                        f"{y_label}"
                    ),
                    fontsize=9,
                )

            if (
                row_index
                == n_families - 1
            ):
                axis.set_xlabel(
                    r"$\chi$ [grados]"
                )

    figure.suptitle(
        figure_title,
        fontsize=15,
        fontweight="bold",
    )

    plt.show()


def calculate_common_profile_ylim(
    results: list[dict],
) -> tuple[float, float]:
    """
    Escala Y común para:
      - todas las familias A1-A5;
      - todas las imágenes.
    """
    all_values = []

    for result in results:
        for family_name in RING_FAMILIES:
            all_values.append(
                np.asarray(
                    result[
                        "profiles"
                    ][
                        family_name
                    ],
                    dtype=np.float64,
                )
            )

    all_values = np.concatenate(
        all_values
    )

    finite_values = all_values[
        np.isfinite(all_values)
    ]

    if finite_values.size == 0:
        return (
            0.0,
            1.0,
        )

    ymin = float(
        np.min(
            finite_values
        )
    )

    ymax = float(
        np.max(
            finite_values
        )
    )

    if ymin >= 0:
        ymin = 0.0

    if np.isclose(
        ymin,
        ymax,
    ):
        ymax = (
            ymin
            + 1.0
        )

    ymax += (
        0.03
        * (
            ymax
            - ymin
        )
    )

    return (
        ymin,
        ymax,
    )


def show_profiles_matrix(
    results: list[dict],
    common_ymin: float,
    common_ymax: float,
) -> None:
    """
    Matriz de perfiles angulares:

      filas    -> A1, A2, A3, A4, A5
      columnas -> imágenes

    Ejemplos:
      1 imagen  -> 5 x 1
      2 imágenes -> 5 x 2
    """
    n_images = len(
        results
    )

    n_families = len(
        RING_FAMILIES
    )

    figure, axes = plt.subplots(
        n_families,
        n_images,
        figsize=(
            5.0
            * n_images,
            3.2
            * n_families,
        ),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    family_items = list(
        RING_FAMILIES.items()
    )

    for row_index, (
        family_name,
        (
            r_min,
            r_max,
        ),
    ) in enumerate(
        family_items
    ):

        for (
            column_index,
            result,
        ) in enumerate(
            results
        ):
            axis = axes[
                row_index,
                column_index,
            ]

            axis.plot(
                result[
                    "angle_centers"
                ],
                result[
                    "profiles"
                ][
                    family_name
                ],
                linewidth=1.5,
            )

            axis.set_xlim(
                ANGLE_MIN,
                ANGLE_MAX,
            )

            axis.set_ylim(
                common_ymin,
                common_ymax,
            )

            axis.grid(
                linestyle="--",
                alpha=0.25,
            )

            if row_index == 0:
                axis.set_title(
                    result[
                        "name"
                    ],
                    fontsize=10,
                    fontweight="bold",
                )

            if column_index == 0:
                axis.set_ylabel(
                    (
                        f"{family_name}\n"
                        f"r=[{r_min:.1f}, "
                        f"{r_max:.1f}] px\n"
                        "Intensidad integrada"
                    ),
                    fontsize=9,
                )

            if (
                row_index
                == n_families - 1
            ):
                axis.set_xlabel(
                    r"$\chi$ [grados]"
                )

    figure.suptitle(
        (
            "Perfiles angulares integrados\n"
            "Filas = familias A1-A5 | "
            "Columnas = imágenes"
        ),
        fontsize=15,
        fontweight="bold",
    )

    plt.show()


def calculate_common_mean_angular_ylim(
    results: list[dict],
) -> tuple[float, float]:
    """Escala Y común para todos los perfiles angulares medios."""
    all_values = []

    for result in results:
        for family_name in RING_FAMILIES:
            all_values.append(
                np.asarray(
                    result["mean_profiles"][family_name],
                    dtype=np.float64,
                )
            )

    all_values = np.concatenate(all_values)
    finite_values = all_values[np.isfinite(all_values)]

    if finite_values.size == 0:
        return 0.0, 1.0

    ymin = float(np.min(finite_values))
    ymax = float(np.max(finite_values))

    if ymin >= 0:
        ymin = 0.0

    if np.isclose(ymin, ymax):
        ymax = ymin + 1.0

    ymax += 0.03 * (ymax - ymin)

    return ymin, ymax


def show_mean_profiles_matrix(
    results: list[dict],
    common_ymin: float,
    common_ymax: float,
) -> None:
    """
    Matriz de perfiles angulares MEDIOS.

    Filas    -> A1, A2, A3, A4, A5
    Columnas -> imágenes

    Cada punto es:

        suma de intensidades del sector / número de píxeles del sector
    """
    n_images = len(results)
    n_families = len(RING_FAMILIES)

    figure, axes = plt.subplots(
        n_families,
        n_images,
        figsize=(
            5.0 * n_images,
            3.2 * n_families,
        ),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    family_items = list(RING_FAMILIES.items())

    for row_index, (
        family_name,
        (r_min, r_max),
    ) in enumerate(family_items):

        for column_index, result in enumerate(results):
            axis = axes[row_index, column_index]

            axis.plot(
                result["angle_centers"],
                result["mean_profiles"][family_name],
                linewidth=1.5,
            )

            axis.set_xlim(
                ANGLE_MIN,
                ANGLE_MAX,
            )

            axis.set_ylim(
                common_ymin,
                common_ymax,
            )

            axis.grid(
                linestyle="--",
                alpha=0.25,
            )

            if row_index == 0:
                axis.set_title(
                    result["name"],
                    fontsize=10,
                    fontweight="bold",
                )

            if column_index == 0:
                axis.set_ylabel(
                    (
                        f"{family_name}\n"
                        f"r=[{r_min:.1f}, {r_max:.1f}] px\n"
                        "Intensidad media"
                    ),
                    fontsize=9,
                )

            if row_index == n_families - 1:
                axis.set_xlabel(
                    r"$\chi$ [grados]"
                )

    figure.suptitle(
        (
            "Perfiles angulares medios\n"
            r"$\bar{I}(\chi)=\sum I(p)/N_{\rm pix}$"
            "\nFilas = familias A1-A5 | Columnas = imágenes"
        ),
        fontsize=15,
        fontweight="bold",
    )

    plt.show()


# ============================================================
# VISUALIZACIÓN DE PERFILES RADIALES
# ============================================================



def calculate_common_radial_ylim_for_key(
    results: list[dict],
    profile_key: str,
) -> tuple[float, float]:
    """
    Calcula una escala Y común para perfiles radiales
    almacenados en result[profile_key].
    """
    all_values = np.concatenate(
        [
            np.asarray(
                result[
                    profile_key
                ],
                dtype=np.float64,
            )
            for result in results
        ]
    )

    finite_values = all_values[
        np.isfinite(all_values)
    ]

    if finite_values.size == 0:
        return 0.0, 1.0

    ymin = float(
        np.min(finite_values)
    )

    ymax = float(
        np.max(finite_values)
    )

    if ymin >= 0:
        ymin = 0.0

    if np.isclose(
        ymin,
        ymax,
    ):
        ymax = ymin + 1.0

    ymax += 0.03 * (
        ymax - ymin
    )

    return ymin, ymax


def show_radial_profiles_for_key(
    results: list[dict],
    profile_key: str,
    common_ymin: float,
    common_ymax: float,
    figure_title: str,
    y_label: str,
) -> None:
    """
    Muestra una fila de perfiles radiales.

      1 imagen   -> un gráfico
      N imágenes -> una fila de N gráficos
    """
    n_images = len(
        results
    )

    figure, axes = plt.subplots(
        1,
        n_images,
        figsize=(
            5.5 * n_images,
            4.5,
        ),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    axes = axes.ravel()

    for axis, result in zip(
        axes,
        results,
    ):
        axis.plot(
            result[
                "radial_centers"
            ],
            result[
                profile_key
            ],
            linewidth=1.5,
        )

        for family_name, (
            r_min,
            r_max,
        ) in RING_FAMILIES.items():

            axis.axvline(
                r_min,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

            axis.axvline(
                r_max,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

            axis.text(
                (
                    r_min
                    + r_max
                )
                / 2.0,
                (
                    common_ymin
                    + 0.96
                    * (
                        common_ymax
                        - common_ymin
                    )
                ),
                family_name,
                ha="center",
                va="top",
                fontsize=8,
            )

        axis.set_title(
            result[
                "name"
            ],
            fontsize=9,
            fontweight="bold",
        )

        axis.set_xlabel(
            "Radio r [px]"
        )

        axis.set_ylabel(
            y_label
        )

        axis.set_xlim(
            RADIAL_MIN,
            RADIAL_MAX,
        )

        axis.set_ylim(
            common_ymin,
            common_ymax,
        )

        axis.grid(
            linestyle="--",
            alpha=0.25,
        )

    figure.suptitle(
        figure_title,
        fontsize=15,
        fontweight="bold",
    )

    plt.show()


def calculate_common_radial_ylim(
    results: list[dict],
) -> tuple[float, float]:
    """Escala Y común para todos los perfiles radiales."""
    all_values = np.concatenate(
        [
            np.asarray(
                result[
                    "radial_profile"
                ],
                dtype=np.float64,
            )
            for result in results
        ]
    )

    finite_values = all_values[
        np.isfinite(all_values)
    ]

    if finite_values.size == 0:
        return (
            0.0,
            1.0,
        )

    ymin = float(
        np.min(
            finite_values
        )
    )

    ymax = float(
        np.max(
            finite_values
        )
    )

    if ymin >= 0:
        ymin = 0.0

    if np.isclose(
        ymin,
        ymax,
    ):
        ymax = (
            ymin
            + 1.0
        )

    ymax += (
        0.03
        * (
            ymax
            - ymin
        )
    )

    return (
        ymin,
        ymax,
    )


def show_radial_profiles(
    results: list[dict],
) -> None:
    """
    Perfiles radiales integrados:

      1 imagen  -> un gráfico
      N imágenes -> una fila de N gráficos

    Todos comparten la misma escala Y.
    """
    n_images = len(
        results
    )

    (
        common_ymin,
        common_ymax,
    ) = calculate_common_radial_ylim(
        results
    )

    figure, axes = plt.subplots(
        1,
        n_images,
        figsize=(
            5.5
            * n_images,
            4.5,
        ),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    axes = axes.ravel()

    for axis, result in zip(
        axes,
        results,
    ):
        axis.plot(
            result[
                "radial_centers"
            ],
            result[
                "radial_profile"
            ],
            linewidth=1.5,
        )

        for family_name, (
            r_min,
            r_max,
        ) in RING_FAMILIES.items():

            axis.axvline(
                r_min,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

            axis.axvline(
                r_max,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

            axis.text(
                (
                    r_min
                    + r_max
                )
                / 2.0,
                (
                    common_ymin
                    + 0.96
                    * (
                        common_ymax
                        - common_ymin
                    )
                ),
                family_name,
                ha="center",
                va="top",
                fontsize=8,
            )

        axis.set_title(
            result[
                "name"
            ],
            fontsize=9,
            fontweight="bold",
        )

        axis.set_xlabel(
            "Radio r [px]"
        )

        axis.set_ylabel(
            "Intensidad integrada"
        )

        axis.set_xlim(
            RADIAL_MIN,
            RADIAL_MAX,
        )

        axis.set_ylim(
            common_ymin,
            common_ymax,
        )

        axis.grid(
            linestyle="--",
            alpha=0.25,
        )

    figure.suptitle(
        (
            "Perfiles radiales integrados "
            f"— χ ∈ "
            f"[{ANGLE_MIN:.0f}°, "
            f"{ANGLE_MAX:.0f}°)"
        ),
        fontsize=15,
        fontweight="bold",
    )

    plt.show()


def calculate_common_mean_radial_ylim(
    results: list[dict],
) -> tuple[float, float]:
    """Escala Y común para todos los perfiles radiales medios."""
    all_values = np.concatenate(
        [
            np.asarray(
                result["mean_radial_profile"],
                dtype=np.float64,
            )
            for result in results
        ]
    )

    finite_values = all_values[np.isfinite(all_values)]

    if finite_values.size == 0:
        return 0.0, 1.0

    ymin = float(np.min(finite_values))
    ymax = float(np.max(finite_values))

    if ymin >= 0:
        ymin = 0.0

    if np.isclose(ymin, ymax):
        ymax = ymin + 1.0

    ymax += 0.03 * (ymax - ymin)

    return ymin, ymax


def show_mean_radial_profiles(
    results: list[dict],
) -> None:
    """
    Muestra los perfiles radiales MEDIOS.

    Cada punto es:

        suma de intensidades del bin radial / número de píxeles del bin

    Varias imágenes -> una fila con una columna por imagen.
    """
    n_images = len(results)

    (
        common_ymin,
        common_ymax,
    ) = calculate_common_mean_radial_ylim(results)

    figure, axes = plt.subplots(
        1,
        n_images,
        figsize=(
            5.5 * n_images,
            4.5,
        ),
        squeeze=False,
        constrained_layout=True,
        sharex=True,
        sharey=True,
    )

    axes = axes.ravel()

    for axis, result in zip(axes, results):
        axis.plot(
            result["radial_centers"],
            result["mean_radial_profile"],
            linewidth=1.5,
        )

        for family_name, (r_min, r_max) in RING_FAMILIES.items():
            axis.axvline(
                r_min,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

            axis.axvline(
                r_max,
                linestyle=":",
                linewidth=0.8,
                alpha=0.5,
            )

            axis.text(
                (r_min + r_max) / 2.0,
                common_ymin
                + 0.96 * (common_ymax - common_ymin),
                family_name,
                ha="center",
                va="top",
                fontsize=8,
            )

        axis.set_title(
            result["name"],
            fontsize=9,
            fontweight="bold",
        )

        axis.set_xlabel(
            "Radio r [px]"
        )

        axis.set_ylabel(
            "Intensidad media"
        )

        axis.set_xlim(
            RADIAL_MIN,
            RADIAL_MAX,
        )

        axis.set_ylim(
            common_ymin,
            common_ymax,
        )

        axis.grid(
            linestyle="--",
            alpha=0.25,
        )

    figure.suptitle(
        (
            "Perfiles radiales medios "
            f"— χ ∈ [{ANGLE_MIN:.0f}°, {ANGLE_MAX:.0f}°)\n"
            r"$\bar{I}(r)=\sum I(p)/N_{\rm pix}$"
        ),
        fontsize=15,
        fontweight="bold",
    )

    plt.show()


# ============================================================
# PIPELINE DE UNA IMAGEN
# ============================================================


def analyze_edf(
    edf_path: Path,
) -> dict:
    """
    Flujo:

      EDF original
        -> quitar 175 px superiores
        -> normalizar por P99.5
        -> histograma
        -> estimar fondo por moda
        -> restar fondo
        -> máscara A1-A5
        -> perfiles CRUDOS angulares: integrados y medios
        -> perfiles CRUDOS radiales: integrados y medios
        -> preprocesamiento P99.5 + fondo
        -> perfiles PROCESADOS angulares: integrados y medios
        -> perfiles PROCESADOS radiales: integrados y medios
    """
    original = load_edf_image(
        edf_path
    )

    # ========================================================
    # PERFILES CRUDOS
    # ========================================================
    #
    # Se calculan directamente sobre el EDF original:
    #   - sin quitar los 175 px;
    #   - sin normalización P99.5;
    #   - sin estimación/resta de fondo;
    #   - sin clipping.
    #
    (
        raw_radius,
        raw_angle_deg,
    ) = calculate_polar_geometry(
        original.shape,
        center_x=CENTER_X,
        center_y=CENTER_Y,
    )

    raw_family_masks = create_ring_family_masks(
        raw_radius
    )

    (
        raw_angle_centers,
        raw_profiles,
        raw_pixel_counts,
    ) = calculate_all_angular_profiles(
        image=original,
        family_masks=raw_family_masks,
        angle_deg=raw_angle_deg,
    )

    raw_mean_profiles = calculate_mean_angular_profiles(
        profiles=raw_profiles,
        pixel_counts=raw_pixel_counts,
    )

    (
        raw_radial_centers,
        raw_radial_profile,
        raw_radial_pixel_counts,
    ) = calculate_radial_profile(
        image=original,
        radius=raw_radius,
        angle_deg=raw_angle_deg,
    )

    raw_mean_radial_profile = calculate_mean_radial_profile(
        radial_profile=raw_radial_profile,
        radial_pixel_counts=raw_radial_pixel_counts,
    )

    cropped = crop_visible_top_band(
        original,
        TOP_CROP_PIXELS,
    )

    if not 0 <= CENTER_X < cropped.shape[1]:
        raise ValueError(
            f"CENTER_X={CENTER_X} queda fuera de {cropped.shape}."
        )

    if not 0 <= CENTER_Y < cropped.shape[0]:
        raise ValueError(
            f"CENTER_Y={CENTER_Y} queda fuera de {cropped.shape}."
        )

    (
        normalized,
        normalization_scale,
    ) = normalize_by_percentile(
        cropped,
        percentile=NORMALIZATION_PERCENTILE,
        output_max=NORMALIZATION_MAX,
    )

    histogram_info = calculate_background_histogram(
        normalized,
        number_of_bins=HISTOGRAM_BINS,
    )

    background_value = histogram_info[
        "background_value"
    ]

    background_corrected = subtract_background(
        normalized,
        background_value=background_value,
        clip_negative=CLIP_NEGATIVE_VALUES,
    )

    (
        radius,
        angle_deg,
    ) = calculate_polar_geometry(
        background_corrected.shape,
        center_x=CENTER_X,
        center_y=CENTER_Y,
    )

    family_masks = create_ring_family_masks(
        radius
    )

    (
        masked_image_full,
        _,
    ) = apply_all_ring_masks(
        background_corrected,
        family_masks,
    )

    (
        angle_centers,
        profiles,
        pixel_counts,
    ) = calculate_all_angular_profiles(
        image=background_corrected,
        family_masks=family_masks,
        angle_deg=angle_deg,
    )

    mean_profiles = calculate_mean_angular_profiles(
        profiles=profiles,
        pixel_counts=pixel_counts,
    )

    angular_profiles_df = angular_profiles_to_dataframe(
        angle_centers=angle_centers,
        profiles=profiles,
        pixel_counts=pixel_counts,
        mean_profiles=mean_profiles,
    )

    (
        radial_centers,
        radial_profile,
        radial_pixel_counts,
    ) = calculate_radial_profile(
        image=background_corrected,
        radius=radius,
        angle_deg=angle_deg,
    )

    mean_radial_profile = calculate_mean_radial_profile(
        radial_profile=radial_profile,
        radial_pixel_counts=radial_pixel_counts,
    )

    radial_profile_df = radial_profile_to_dataframe(
        radial_centers=radial_centers,
        radial_profile=radial_profile,
        radial_pixel_counts=radial_pixel_counts,
        mean_radial_profile=mean_radial_profile,
    )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "ANÁLISIS DE UNA IMAGEN"
    )

    print(
        "=" * 72
    )

    print(
        f"Archivo: {edf_path}"
    )

    print(
        f"Shape original: {original.shape}"
    )

    print(
        (
            f"Shape tras eliminar "
            f"{TOP_CROP_PIXELS} px: "
            f"{cropped.shape}"
        )
    )

    print(
        (
            f"P{NORMALIZATION_PERCENTILE}: "
            f"{normalization_scale:.8g}"
        )
    )

    print(
        (
            "Fondo estimado por moda: "
            f"{background_value:.8g}"
        )
    )

    print(
        (
            "Centro: "
            f"({CENTER_X:.1f}, "
            f"{CENTER_Y:.1f}) px"
        )
    )

    print(
        (
            "Intervalo angular: "
            f"[{ANGLE_MIN:.1f}, "
            f"{ANGLE_MAX:.1f})°"
        )
    )

    print(
        (
            "Bin angular: "
            f"{ANGLE_BIN_WIDTH:.1f}°"
        )
    )

    print(
        (
            "Bin radial: "
            f"{RADIAL_BIN_WIDTH:.1f} px"
        )
    )

    print(
        (
            "Perfil angular: SUMA de intensidades "
            "por sector."
        )
    )

    print(
        (
            "Perfil radial: SUMA de intensidades "
            "por bin radial."
        )
    )

    if not np.allclose(
        raw_angle_centers,
        angle_centers,
    ):
        raise RuntimeError(
            "Los bins angulares crudos y procesados no coinciden."
        )

    if not np.allclose(
        raw_radial_centers,
        radial_centers,
    ):
        raise RuntimeError(
            "Los bins radiales crudos y procesados no coinciden."
        )

    return {
        "path": edf_path,
        "name": edf_path.name,
        "original": original,
        "cropped": cropped,
        "normalized": normalized,
        "normalization_scale": normalization_scale,
        "histogram_info": histogram_info,
        "background_value": background_value,
        "background_corrected": background_corrected,
        "masked_image_full": masked_image_full,
        "center_x_full": CENTER_X,
        "center_y_full": CENTER_Y,
        "angle_centers": angle_centers,

        # Perfiles angulares CRUDOS
        "raw_profiles": raw_profiles,
        "raw_pixel_counts": raw_pixel_counts,
        "raw_mean_profiles": raw_mean_profiles,

        # Perfiles angulares PROCESADOS
        "profiles": profiles,
        "pixel_counts": pixel_counts,
        "mean_profiles": mean_profiles,
        "angular_profiles_df": angular_profiles_df,
        "radial_centers": radial_centers,

        # Perfiles radiales CRUDOS
        "raw_radial_profile": raw_radial_profile,
        "raw_radial_pixel_counts": raw_radial_pixel_counts,
        "raw_mean_radial_profile": raw_mean_radial_profile,

        # Perfiles radiales PROCESADOS
        "radial_profile": radial_profile,
        "radial_pixel_counts": radial_pixel_counts,
        "mean_radial_profile": mean_radial_profile,
        "radial_profile_df": radial_profile_df,
    }


# ============================================================
# VISUALIZACIÓN DE TODOS LOS RESULTADOS
# ============================================================


def show_all_results(
    results: list[dict],
) -> None:
    """
    Cada etapa se muestra en una figura independiente.

    Si hay varias imágenes:
        cada figura contiene un grid.

    Escalas de color:
      - original y sin 175 px:
            una única escala común.
      - normalizada:
            escala fija [0, 1].
      - sin fondo y máscara:
            una única escala común.
    """
    if not results:
        raise ValueError(
            "No hay resultados para visualizar."
        )

    # ========================================================
    # ESCALAS COMUNES
    # ========================================================

    common_raw_norm = calculate_common_raw_norm(
        results
    )

    common_processed_vmax = (
        calculate_common_processed_vmax(
            results
        )
    )

    print(
        "\nEscalas de visualización:"
    )

    print(
        (
            "  Original / sin 175 px: "
            f"vmin={common_raw_norm.vmin:.6g}, "
            f"vmax={common_raw_norm.vmax:.6g}"
        )
    )

    print(
        (
            "  Normalizada: "
            f"vmin=0, "
            f"vmax={NORMALIZATION_MAX}"
        )
    )

    print(
        (
            "  Sin fondo / máscara: "
            f"vmin=0, "
            f"vmax={common_processed_vmax:.6g}"
        )
    )

    # --------------------------------------------------------
    # 0. EDF original
    # --------------------------------------------------------

    show_image_stage(
        results=results,
        image_key="original",
        figure_title="0. EDF original",
        title_builder=lambda result: result[
            "name"
        ],
        display_mode="raw",
        common_raw_norm=common_raw_norm,
    )

    # --------------------------------------------------------
    # 1. Sin banda superior
    # --------------------------------------------------------

    show_image_stage(
        results=results,
        image_key="cropped",
        figure_title=(
            f"1. Sin los "
            f"{TOP_CROP_PIXELS} "
            "píxeles superiores"
        ),
        title_builder=lambda result: result[
            "name"
        ],
        display_mode="raw",
        common_raw_norm=common_raw_norm,
    )

    # --------------------------------------------------------
    # 2. Normalización P99.5
    # --------------------------------------------------------

    show_image_stage(
        results=results,
        image_key="normalized",
        figure_title=(
            f"2. Normalización por "
            f"P{NORMALIZATION_PERCENTILE}"
        ),
        title_builder=lambda result: (
            f"{result['name']}\n"
            f"P{NORMALIZATION_PERCENTILE} = "
            f"{result['normalization_scale']:.6g}"
        ),
        display_mode="normalized",
    )

    # --------------------------------------------------------
    # 3. Histograma + moda
    # --------------------------------------------------------

    show_histogram_stage(
        results
    )

    # --------------------------------------------------------
    # 4. Imagen sin fondo
    # --------------------------------------------------------

    show_image_stage(
        results=results,
        image_key="background_corrected",
        figure_title=(
            "4. Imagen normalizada después "
            "de restar la moda del histograma"
        ),
        title_builder=lambda result: (
            f"{result['name']}\n"
            f"Fondo = "
            f"{result['background_value']:.6g}"
        ),
        display_mode="processed",
        common_processed_vmax=common_processed_vmax,
    )

    # --------------------------------------------------------
    # 5. Máscara A1-A5
    # --------------------------------------------------------

    show_image_stage(
        results=results,
        image_key="masked_image_full",
        figure_title=(
            "5. Imagen sin fondo filtrada "
            "por la máscara A1-A5"
        ),
        title_builder=lambda result: result[
            "name"
        ],
        display_mode="processed",
        common_processed_vmax=common_processed_vmax,
        center_key=(
            "center_x_full",
            "center_y_full",
        ),
    )

    # ========================================================
    # PERFILES ANGULARES CRUDOS — INTEGRADOS
    # ========================================================

    (
        raw_angular_ymin,
        raw_angular_ymax,
    ) = calculate_common_angular_ylim_for_key(
        results=results,
        profile_key="raw_profiles",
    )

    show_angular_profiles_matrix_for_key(
        results=results,
        profile_key="raw_profiles",
        common_ymin=raw_angular_ymin,
        common_ymax=raw_angular_ymax,
        figure_title=(
            "Perfiles angulares CRUDOS integrados\n"
            r"$I(\chi)=\sum I_{raw}(p)$"
            "\nSin recorte, sin P99.5 y sin resta de fondo"
        ),
        y_label="Intensidad cruda integrada",
    )

    # ========================================================
    # PERFILES ANGULARES CRUDOS — MEDIOS
    # ========================================================

    (
        raw_mean_angular_ymin,
        raw_mean_angular_ymax,
    ) = calculate_common_angular_ylim_for_key(
        results=results,
        profile_key="raw_mean_profiles",
    )

    show_angular_profiles_matrix_for_key(
        results=results,
        profile_key="raw_mean_profiles",
        common_ymin=raw_mean_angular_ymin,
        common_ymax=raw_mean_angular_ymax,
        figure_title=(
            "Perfiles angulares CRUDOS medios\n"
            r"$\bar{I}(\chi)=\sum I_{raw}(p)/N_{pix}$"
            "\nSin recorte, sin P99.5 y sin resta de fondo"
        ),
        y_label="Intensidad cruda media",
    )

    # ========================================================
    # PERFILES ANGULARES PROCESADOS — INTEGRADOS
    # ========================================================

    (
        common_ymin,
        common_ymax,
    ) = calculate_common_profile_ylim(
        results
    )

    print(
        (
            "\nEscala Y común "
            "para TODOS los perfiles angulares:"
        )
    )

    print(
        f"  ymin = {common_ymin:.8g}"
    )

    print(
        f"  ymax = {common_ymax:.8g}"
    )

    show_profiles_matrix(
        results=results,
        common_ymin=common_ymin,
        common_ymax=common_ymax,
    )

    # ========================================================
    # PERFILES ANGULARES PROCESADOS — MEDIOS
    # ========================================================

    (
        mean_angular_ymin,
        mean_angular_ymax,
    ) = calculate_common_mean_angular_ylim(
        results
    )

    show_mean_profiles_matrix(
        results=results,
        common_ymin=mean_angular_ymin,
        common_ymax=mean_angular_ymax,
    )

    # ========================================================
    # PERFILES RADIALES CRUDOS — INTEGRADOS
    # ========================================================

    (
        raw_radial_ymin,
        raw_radial_ymax,
    ) = calculate_common_radial_ylim_for_key(
        results=results,
        profile_key="raw_radial_profile",
    )

    show_radial_profiles_for_key(
        results=results,
        profile_key="raw_radial_profile",
        common_ymin=raw_radial_ymin,
        common_ymax=raw_radial_ymax,
        figure_title=(
            "Perfiles radiales CRUDOS integrados "
            f"— χ ∈ [{ANGLE_MIN:.0f}°, {ANGLE_MAX:.0f}°)\n"
            r"$I(r)=\sum I_{raw}(p)$"
            "\nSin recorte, sin P99.5 y sin resta de fondo"
        ),
        y_label="Intensidad cruda integrada",
    )

    # ========================================================
    # PERFILES RADIALES CRUDOS — MEDIOS
    # ========================================================

    (
        raw_mean_radial_ymin,
        raw_mean_radial_ymax,
    ) = calculate_common_radial_ylim_for_key(
        results=results,
        profile_key="raw_mean_radial_profile",
    )

    show_radial_profiles_for_key(
        results=results,
        profile_key="raw_mean_radial_profile",
        common_ymin=raw_mean_radial_ymin,
        common_ymax=raw_mean_radial_ymax,
        figure_title=(
            "Perfiles radiales CRUDOS medios "
            f"— χ ∈ [{ANGLE_MIN:.0f}°, {ANGLE_MAX:.0f}°)\n"
            r"$\bar{I}(r)=\sum I_{raw}(p)/N_{pix}$"
            "\nSin recorte, sin P99.5 y sin resta de fondo"
        ),
        y_label="Intensidad cruda media",
    )

    # ========================================================
    # PERFILES RADIALES PROCESADOS — INTEGRADOS
    # ========================================================

    show_radial_profiles(
        results
    )

    # ========================================================
    # PERFILES RADIALES PROCESADOS — MEDIOS
    # ========================================================

    show_mean_radial_profiles(
        results
    )


# ============================================================
# MAIN
# ============================================================


def main() -> None:
    """
    Procesa todas las imágenes de IMAGE_PATHS y después
    genera las visualizaciones comparativas.
    """
    if not IMAGE_PATHS:
        raise ValueError(
            "IMAGE_PATHS está vacío. "
            "Añade al menos una ruta EDF."
        )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "VISUALIZACIÓN Y PERFILES"
    )

    print(
        "=" * 72
    )

    print(
        (
            "Número de imágenes: "
            f"{len(IMAGE_PATHS)}"
        )
    )

    results = []

    for (
        index,
        edf_path,
    ) in enumerate(
        IMAGE_PATHS,
        start=1,
    ):
        edf_path = Path(
            edf_path
        )

        print(
            "\n"
            + "#" * 72
        )

        print(
            (
                f"IMAGEN "
                f"{index}/"
                f"{len(IMAGE_PATHS)}: "
                f"{edf_path.name}"
            )
        )

        print(
            "#" * 72
        )

        try:
            result = analyze_edf(
                edf_path
            )

            results.append(
                result
            )

            if SAVE_PROFILES_CSV:
                PROFILES_OUTPUT_DIR.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                angular_csv = (
                    PROFILES_OUTPUT_DIR
                    / (
                        f"{edf_path.stem}"
                        "_perfiles_angulares.csv"
                    )
                )

                radial_csv = (
                    PROFILES_OUTPUT_DIR
                    / (
                        f"{edf_path.stem}"
                        "_perfil_radial.csv"
                    )
                )

                result[
                    "angular_profiles_df"
                ].to_csv(
                    angular_csv,
                    index=False,
                )

                result[
                    "radial_profile_df"
                ].to_csv(
                    radial_csv,
                    index=False,
                )

                print(
                    (
                        "\nPerfiles angulares "
                        f"guardados en:\n{angular_csv}"
                    )
                )

                print(
                    (
                        "\nPerfil radial "
                        f"guardado en:\n{radial_csv}"
                    )
                )

        except Exception as error:
            print(
                (
                    f"\nERROR procesando "
                    f"{edf_path}: "
                    f"{type(error).__name__}: "
                    f"{error}"
                )
            )

    if not results:
        raise RuntimeError(
            "No se pudo procesar ninguna imagen."
        )

    show_all_results(
        results
    )

    print(
        "\n"
        + "=" * 72
    )

    print(
        "ANÁLISIS FINALIZADO"
    )

    print(
        "=" * 72
    )

    print(
        (
            "Imágenes procesadas correctamente: "
            f"{len(results)}/"
            f"{len(IMAGE_PATHS)}"
        )
    )


if __name__ == "__main__":
    main()
