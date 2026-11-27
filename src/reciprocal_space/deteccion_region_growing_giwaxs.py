# ============================================================
# DETECCIÓN AUTOMÁTICA DE ESTRUCTURAS GIWAXS
# MaximumFinder / region growing
#
# Compatible con NumPy >= 2
# ============================================================

from pathlib import Path

import cv2
import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyFAI

from findmaxima2d import (
    find_local_maxima as fm_find_local_maxima,
)

from scipy import ndimage as ndi
from scipy.optimize import curve_fit


# ============================================================
# 1. RUTAS
# ============================================================

PROJECT_ROOT = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering"
)

RAW_DIR = PROJECT_ROOT / "RAW"

EDF_PATH = (
    RAW_DIR
    / "d2420_003_03"
    / "rayonix_d2420_003_03_000_0002.edf"
)

PONI_NAME = "WAXS_20cm.poni"

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "region_growing_giwaxs"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 2. GEOMETRÍA
# ============================================================

SAMPLE_ORIENTATION = 4

SAMPLE_TILT_DEG = 0.0


# ============================================================
# 3. ÁNGULOS DE INCIDENCIA
# ============================================================

ALPHA_I_MAP = {
    "0000": 0.00,
    "0001": 0.15,
    "0002": 0.20,
    "0003": 0.30,
    "0004": 0.40,
}


def alpha_i_from_filename(filename):

    code = (
        Path(filename)
        .stem
        .split("_")[-1]
    )

    if code not in ALPHA_I_MAP:

        raise ValueError(
            f"Código alpha_i no reconocido: {code}"
        )

    return ALPHA_I_MAP[code]


# ============================================================
# 4. RESOLUCIONES
# ============================================================

N_QIP = 900

N_QOOP = 900


# Representación para detección

N_Q = 1024

N_QCHI = 512


# Representación polar física

N_Q_POLAR = 900

N_CHI_POLAR = 360

CHI_GI_MIN_DEG = 0.0

CHI_GI_MAX_DEG = 90.0


# ============================================================
# 5. PREPROCESADO
# ============================================================

GAUSSIAN_KERNEL = (
    3,
    25,
)

BOX_KERNEL = (
    3,
    3,
)


CLAHE_CLIP_LIMIT = 2.0

CLAHE_TILE_GRID = (
    8,
    8,
)


DETECTION_LOW_PERCENTILE = 1.0

DETECTION_HIGH_PERCENTILE = 99.5


# ============================================================
# 6. MAXIMUMFINDER
# ============================================================

NOISE_TOLERANCE = 14

# Alias utilizado por otros scripts.
BASELINE_NTOL = NOISE_TOLERANCE


MIN_REGION_PIXELS = 8

MAX_REGION_PIXELS = 150_000


# ============================================================
# 7. DESCRIPCIÓN MORFOLÓGICA PROVISIONAL
# ============================================================

LOCALIZED_MAX_CHI_DEG = 8.0

ARC_MAX_CHI_DEG = 60.0


# ============================================================
# 8. AJUSTE RADIAL
# ============================================================

FIT_Q_MARGIN = 0.04


# ============================================================
# 9. COLORES
# ============================================================

REGION_COLOR = "cyan"

MAXIMUM_COLOR = "lime"


# ============================================================
# 10. LOCALIZAR PONI
# ============================================================

def find_poni():

    candidates = [

        PROJECT_ROOT
        / PONI_NAME,

        RAW_DIR
        / PONI_NAME,

        PROJECT_ROOT
        / "src"
        / PONI_NAME,
    ]


    for path in candidates:

        if path.exists():

            return path


    matches = list(
        PROJECT_ROOT.rglob(
            PONI_NAME
        )
    )


    if len(matches) == 1:

        return matches[0]


    if len(matches) == 0:

        raise FileNotFoundError(
            f"No se encontró {PONI_NAME}"
        )


    raise RuntimeError(
        "Se encontraron varios PONI:\n"
        +
        "\n".join(
            str(path)
            for path in matches
        )
    )


# ============================================================
# 11. COBERTURA pyFAI
# ============================================================

def get_pyfai_coverage(
    result,
    intensity,
):

    count = getattr(
        result,
        "count",
        None,
    )


    if count is not None:

        count = np.asarray(
            count
        )

        if count.shape == intensity.shape:

            return (
                np.isfinite(intensity)
                &
                (count > 0)
            )


    return (
        np.isfinite(intensity)
        &
        (intensity > 0)
    )


# ============================================================
# 12. ESCALADO A 8 BITS
# ============================================================

def robust_scale_to_uint8(
    image,
    valid_mask,
):

    valid = (
        valid_mask
        &
        np.isfinite(image)
    )


    values = image[
        valid
    ]


    if values.size == 0:

        raise ValueError(
            "No hay datos válidos."
        )


    low = float(
        np.percentile(
            values,
            DETECTION_LOW_PERCENTILE,
        )
    )


    high = float(
        np.percentile(
            values,
            DETECTION_HIGH_PERCENTILE,
        )
    )


    if high <= low:

        high = float(
            np.max(values)
        )


    if high <= low:

        raise ValueError(
            "No puede construirse la escala 0-255."
        )


    scaled = np.zeros_like(
        image,
        dtype=np.float64,
    )


    scaled[valid] = (
        image[valid]
        -
        low
    ) / (
        high
        -
        low
    )


    scaled = np.clip(
        scaled,
        0.0,
        1.0,
    )


    scaled = np.nan_to_num(
        scaled,
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )


    scaled[
        ~valid_mask
    ] = 0.0


    return np.rint(
        scaled
        *
        255.0

    ).astype(
        np.uint8
    )


# ============================================================
# 13. CLAHE
# ============================================================

def apply_clahe_masked(
    image_uint8,
    valid_mask,
):

    valid_values = image_uint8[
        valid_mask
    ]


    if valid_values.size == 0:

        raise ValueError(
            "No hay datos válidos para CLAHE."
        )


    fill_value = int(
        np.median(
            valid_values
        )
    )


    working = image_uint8.copy()


    # Evita introducir una enorme región negra artificial.
    working[
        ~valid_mask
    ] = fill_value


    clahe = cv2.createCLAHE(

        clipLimit=CLAHE_CLIP_LIMIT,

        tileGridSize=CLAHE_TILE_GRID,
    )


    result = clahe.apply(
        working
    )


    result[
        ~valid_mask
    ] = 0


    return result


# ============================================================
# 14. FILTRADO NORMALIZADO
# ============================================================

def normalized_filter(
    image,
    valid_mask,
    filter_function,
):

    image_float = image.astype(
        np.float32,
        copy=False,
    )


    mask_float = valid_mask.astype(
        np.float32
    )


    numerator = filter_function(
        image_float
        *
        mask_float
    )


    denominator = filter_function(
        mask_float
    )


    result = np.zeros_like(
        numerator,
        dtype=np.float32,
    )


    np.divide(

        numerator,

        denominator,

        out=result,

        where=(
            denominator > 1e-6
        ),
    )


    result[
        ~valid_mask
    ] = 0.0


    return result


def smooth_detection_image(
    image,
    valid_mask,
):

    def gaussian_filter(data):

        return cv2.GaussianBlur(

            data,

            GAUSSIAN_KERNEL,

            sigmaX=0,

            sigmaY=0,

            borderType=cv2.BORDER_REPLICATE,
        )


    gaussian = normalized_filter(

        image,

        valid_mask,

        gaussian_filter,
    )


    def box_filter(data):

        return cv2.blur(

            data,

            BOX_KERNEL,

            borderType=cv2.BORDER_REPLICATE,
        )


    smooth = normalized_filter(

        gaussian,

        valid_mask,

        box_filter,
    )


    smooth = np.clip(
        smooth,
        0.0,
        255.0,
    )


    smooth[
        ~valid_mask
    ] = 0.0


    return smooth.astype(
        np.float64
    )


# ============================================================
# 15. CONSTRUIR MAPA I(q,Qchi)
# ============================================================

def build_q_qchi_map(
    q_ip,
    q_oop,
    intensity,
    coverage,
):

    QIP, QOOP = np.meshgrid(
        q_ip,
        q_oop,
    )


    valid = (
        coverage
        &
        np.isfinite(intensity)
        &
        (QIP >= 0)
        &
        (QOOP >= 0)
    )


    q = np.sqrt(
        QIP**2
        +
        QOOP**2
    )


    phi_rad = np.arctan2(
        QOOP,
        QIP,
    )


    qchi = (
        q
        *
        phi_rad
    )


    q_values = q[
        valid
    ]


    qchi_values = qchi[
        valid
    ]


    intensity_values = intensity[
        valid
    ]


    if q_values.size == 0:

        raise ValueError(
            "No hay valores válidos."
        )


    q_max = float(
        np.max(
            q_values
        )
    )


    qchi_max = float(
        np.max(
            qchi_values
        )
    )


    weighted_sum, qchi_edges, q_edges = (
        np.histogram2d(

            qchi_values,

            q_values,

            bins=[
                N_QCHI,
                N_Q,
            ],

            range=[
                [
                    0.0,
                    qchi_max,
                ],
                [
                    0.0,
                    q_max,
                ],
            ],

            weights=intensity_values,
        )
    )


    counts, _, _ = np.histogram2d(

        qchi_values,

        q_values,

        bins=[
            N_QCHI,
            N_Q,
        ],

        range=[
            [
                0.0,
                qchi_max,
            ],
            [
                0.0,
                q_max,
            ],
        ],
    )


    measured = (
        counts > 0
    )


    raw_map = np.full(

        weighted_sum.shape,

        np.nan,

        dtype=np.float64,
    )


    raw_map[
        measured
    ] = (
        weighted_sum[
            measured
        ]
        /
        counts[
            measured
        ]
    )


    q_centers = (
        q_edges[:-1]
        +
        q_edges[1:]
    ) / 2.0


    qchi_centers = (
        qchi_edges[:-1]
        +
        qchi_edges[1:]
    ) / 2.0


    return (
        raw_map,
        measured,
        q_centers,
        qchi_centers,
    )


# ============================================================
# 16. TRANSFORMACIÓN EDF -> I(q,Qchi)
# ============================================================

def transform_image_to_q_qchi(
    fi,
    image,
    alpha_i_rad,
):

    sample_tilt_rad = np.deg2rad(
        SAMPLE_TILT_DEG
    )


    result_q = fi.integrate2d_grazing_incidence(

        data=image,

        npt_ip=N_QIP,

        npt_oop=N_QOOP,

        unit_ip="qip_A^-1",

        unit_oop="qoop_A^-1",

        sample_orientation=SAMPLE_ORIENTATION,

        incident_angle=alpha_i_rad,

        tilt_angle=sample_tilt_rad,

        angle_unit="rad",

        correctSolidAngle=False,

        method=(
            "no",
            "histogram",
            "cython",
        ),
    )


    q_ip = np.asarray(
        result_q.inplane
    )


    q_oop = np.asarray(
        result_q.outofplane
    )


    intensity_q = np.asarray(
        result_q.intensity
    )


    coverage_q = get_pyfai_coverage(

        result_q,

        intensity_q,
    )


    return build_q_qchi_map(

        q_ip,

        q_oop,

        intensity_q,

        coverage_q,
    )


# ============================================================
# 17. MAXIMUMFINDER COMPATIBLE CON NUMPY 2
# ============================================================

def find_maxima_numpy2(
    img_data,
    local_max,
    ntol,
    valid_mask,
):

    img_data = np.asarray(
        img_data,
        dtype=np.float64,
    )


    local_max = np.asarray(
        local_max,
        dtype=np.uint8,
    )


    valid_mask = np.asarray(
        valid_mask,
        dtype=bool,
    )


    if img_data.ndim != 2:

        raise ValueError(
            "img_data debe ser 2-D."
        )


    height, width = img_data.shape


    MAXIMUM = np.uint8(1)
    LISTED = np.uint8(2)
    PROCESSED = np.uint8(4)
    MAX_AREA = np.uint8(8)
    EQUAL = np.uint8(16)
    MAX_POINT = np.uint8(32)


    types = local_max.copy()


    types[
        ~valid_mask
    ] = np.uint8(0)


    # ========================================================
    # Ordenar máximos locales
    # ========================================================

    ypts, xpts = np.where(
        types == MAXIMUM
    )


    intensities = img_data[
        ypts,
        xpts
    ]


    order = np.argsort(
        intensities
    )[::-1]


    ypts = ypts[
        order
    ]


    xpts = xpts[
        order
    ]


    intensities = intensities[
        order
    ]


    max_pixels = (
        width
        *
        height
    )


    p_list_x = np.empty(
        max_pixels,
        dtype=np.int32,
    )


    p_list_y = np.empty(
        max_pixels,
        dtype=np.int32,
    )


    dir_x = np.array(
        [
             0,
             1,
             1,
             1,
             0,
            -1,
            -1,
            -1,
        ],
        dtype=np.int32,
    )


    dir_y = np.array(
        [
            -1,
            -1,
             0,
             1,
             1,
             1,
             0,
            -1,
        ],
        dtype=np.int32,
    )


    final_y = []

    final_x = []

    valid_regions = []


    # ========================================================
    # Procesar cada máximo
    # ========================================================

    for y0, x0, v0 in zip(
        ypts,
        xpts,
        intensities,
    ):

        y0 = int(y0)

        x0 = int(x0)

        v0 = float(v0)


        if (
            types[
                y0,
                x0
            ]
            &
            PROCESSED
        ) != 0:

            continue


        p_list_x[0] = x0

        p_list_y[0] = y0


        types[
            y0,
            x0
        ] |= (
            EQUAL
            |
            LISTED
        )


        list_len = 1

        list_i = 0

        max_possible = True


        x_equal_sum = float(
            x0
        )

        y_equal_sum = float(
            y0
        )

        n_equal = 1


        # ====================================================
        # Flood fill
        # ====================================================

        while list_i < list_len:

            x1 = int(
                p_list_x[
                    list_i
                ]
            )


            y1 = int(
                p_list_y[
                    list_i
                ]
            )


            for direction in range(8):

                x2 = (
                    x1
                    +
                    int(
                        dir_x[
                            direction
                        ]
                    )
                )


                y2 = (
                    y1
                    +
                    int(
                        dir_y[
                            direction
                        ]
                    )
                )


                if (
                    x2 < 0
                    or
                    x2 >= width
                    or
                    y2 < 0
                    or
                    y2 >= height
                ):

                    continue


                if not valid_mask[
                    y2,
                    x2
                ]:

                    continue


                if (
                    types[
                        y2,
                        x2
                    ]
                    &
                    LISTED
                ) != 0:

                    continue


                if (
                    types[
                        y2,
                        x2
                    ]
                    &
                    PROCESSED
                ) != 0:

                    max_possible = False

                    continue


                v2 = float(
                    img_data[
                        y2,
                        x2
                    ]
                )


                if v2 > v0:

                    max_possible = False

                    continue


                if v2 >= (
                    v0
                    -
                    ntol
                ):

                    if list_len >= max_pixels:

                        raise RuntimeError(
                            "MaximumFinder superó "
                            "el tamaño de la imagen."
                        )


                    p_list_x[
                        list_len
                    ] = x2


                    p_list_y[
                        list_len
                    ] = y2


                    list_len += 1


                    types[
                        y2,
                        x2
                    ] |= LISTED


                    if v2 == v0:

                        types[
                            y2,
                            x2
                        ] |= EQUAL


                        x_equal_sum += x2

                        y_equal_sum += y2

                        n_equal += 1


            list_i += 1


        xs = p_list_x[
            :list_len
        ]


        ys = p_list_y[
            :list_len
        ]


        # ====================================================
        # Limpiar LISTED de manera compatible con NumPy 2
        # ====================================================

        if max_possible:

            reset_mask = np.bitwise_not(
                np.uint8(
                    LISTED
                )
            )

        else:

            reset_mask = np.bitwise_not(
                np.uint8(
                    LISTED
                    |
                    EQUAL
                )
            )


        types[
            ys,
            xs
        ] = np.bitwise_and(

            types[
                ys,
                xs
            ],

            reset_mask,
        )


        types[
            ys,
            xs
        ] |= PROCESSED


        # ====================================================
        # Máximo válido
        # ====================================================

        if max_possible:

            types[
                ys,
                xs
            ] |= MAX_AREA


            x_equal_center = round(
                x_equal_sum
                /
                n_equal
            )


            y_equal_center = round(
                y_equal_sum
                /
                n_equal
            )


            equal_mask = (
                (
                    types[
                        ys,
                        xs
                    ]
                    &
                    EQUAL
                )
                != 0
            )


            equal_indices = np.flatnonzero(
                equal_mask
            )


            if equal_indices.size == 0:

                nearest_index = 0

            else:

                dx = (
                    xs[
                        equal_indices
                    ]
                    -
                    x_equal_center
                )


                dy = (
                    ys[
                        equal_indices
                    ]
                    -
                    y_equal_center
                )


                distance_squared = (
                    dx**2
                    +
                    dy**2
                )


                nearest_index = int(
                    equal_indices[
                        np.argmin(
                            distance_squared
                        )
                    ]
                )


            x_max = int(
                xs[
                    nearest_index
                ]
            )


            y_max = int(
                ys[
                    nearest_index
                ]
            )


            types[
                y_max,
                x_max
            ] |= MAX_POINT


            final_y.append(
                y_max
            )


            final_x.append(
                x_max
            )


            coordinates = np.column_stack(
                (
                    ys.copy(),
                    xs.copy(),
                )
            )


            valid_regions.append(
                {
                    "coords":
                        coordinates,

                    "max_row":
                        y_max,

                    "max_col":
                        x_max,

                    "peak_value":
                        v0,
                }
            )


    return (
        np.asarray(
            final_y,
            dtype=int,
        ),

        np.asarray(
            final_x,
            dtype=int,
        ),

        types,

        valid_regions,
    )


# ============================================================
# 18. DETECTOR COMPLETO
# ============================================================

def detect_regions_maximumfinder(
    detection_image,
    valid_mask,
    noise_tolerance=BASELINE_NTOL,
):

    working = np.asarray(
        detection_image,
        dtype=np.float64,
    ).copy()


    working[
        ~valid_mask
    ] = 0.0


    local_max = fm_find_local_maxima(
        working
    )


    local_max &= valid_mask


    n_local = int(
        np.sum(
            local_max
        )
    )


    (
        max_y,
        max_x,
        type_map,
        candidate_regions,

    ) = find_maxima_numpy2(

        working,

        local_max,

        noise_tolerance,

        valid_mask,
    )


    regions = []

    skipped_small = 0

    skipped_large = 0


    for region in candidate_regions:

        n_pixels = len(
            region[
                "coords"
            ]
        )


        if n_pixels < MIN_REGION_PIXELS:

            skipped_small += 1

            continue


        if n_pixels > MAX_REGION_PIXELS:

            skipped_large += 1

            continue


        regions.append(
            region
        )


    diagnostics = {

        "n_local_maxima":
            n_local,

        "n_maximumfinder":
            len(
                candidate_regions
            ),

        "n_regions":
            len(
                regions
            ),

        "skipped_small":
            skipped_small,

        "skipped_large":
            skipped_large,
    }


    return (
        local_max,
        max_y,
        max_x,
        type_map,
        regions,
        diagnostics,
    )


# ============================================================
# 19. PREPROCESADO + DETECCIÓN
# ============================================================

def detect_from_q_qchi(
    raw_q_qchi,
    coverage_q_qchi,
    noise_tolerance=BASELINE_NTOL,
):

    detection_uint8 = robust_scale_to_uint8(

        raw_q_qchi,

        coverage_q_qchi,
    )


    detection_clahe = apply_clahe_masked(

        detection_uint8,

        coverage_q_qchi,
    )


    detection_smooth = smooth_detection_image(

        detection_clahe,

        coverage_q_qchi,
    )


    (
        local_max,
        max_y,
        max_x,
        type_map,
        regions,
        diagnostics,

    ) = detect_regions_maximumfinder(

        detection_smooth,

        coverage_q_qchi,

        noise_tolerance=noise_tolerance,
    )


    return (
        detection_uint8,
        detection_clahe,
        detection_smooth,
        regions,
        diagnostics,
    )


# ============================================================
# 20. MAPA POLAR FÍSICO
# ============================================================

def build_polar_map(
    fi,
    image,
    alpha_i_rad,
):

    sample_tilt_rad = np.deg2rad(
        SAMPLE_TILT_DEG
    )


    result_polar = fi.integrate2d_polar(

        data=image,

        npt_ip=N_Q_POLAR,

        npt_oop=N_CHI_POLAR,

        polar_degrees=True,

        radial_unit="A^-1",

        rotate=False,

        oop_range=(
            CHI_GI_MIN_DEG,
            CHI_GI_MAX_DEG,
        ),

        sample_orientation=SAMPLE_ORIENTATION,

        incident_angle=alpha_i_rad,

        tilt_angle=sample_tilt_rad,

        angle_unit="rad",

        correctSolidAngle=False,

        method=(
            "no",
            "histogram",
            "cython",
        ),
    )


    q_polar = np.asarray(
        result_polar.inplane
    )


    chi_polar = np.asarray(
        result_polar.outofplane
    )


    intensity_polar = np.asarray(
        result_polar.intensity
    )


    coverage_polar = get_pyfai_coverage(

        result_polar,

        intensity_polar,
    )


    return (
        q_polar,
        chi_polar,
        intensity_polar,
        coverage_polar,
    )


# ============================================================
# 21. Qchi -> chiGI
# ============================================================

def q_qchi_to_chigi_deg(
    q,
    qchi,
):

    q = np.asarray(
        q,
        dtype=np.float64,
    )


    qchi = np.asarray(
        qchi,
        dtype=np.float64,
    )


    phi_rad = np.zeros_like(
        q
    )


    np.divide(

        qchi,

        q,

        out=phi_rad,

        where=(
            q > 0
        ),
    )


    phi_deg = np.degrees(
        phi_rad
    )


    phi_deg = np.clip(
        phi_deg,
        0.0,
        90.0,
    )


    return (
        90.0
        -
        phi_deg
    )


# ============================================================
# 22. DESCRIPCIÓN MORFOLÓGICA
# ============================================================

def morphology_hint(
    chi_span_deg,
):

    if chi_span_deg < LOCALIZED_MAX_CHI_DEG:

        return "localized_like"


    if chi_span_deg < ARC_MAX_CHI_DEG:

        return "arc_like"


    return "extended_like"


# ============================================================
# 23. GAUSSIANA + FONDO LINEAL
# ============================================================

def gaussian_linear(
    q,
    amplitude,
    center,
    sigma,
    slope,
    intercept,
):

    return (

        amplitude

        *

        np.exp(

            -0.5

            *

            (
                (
                    q
                    -
                    center
                )

                /
                sigma
            )**2
        )

        +

        slope
        *
        q

        +

        intercept
    )


# ============================================================
# 24. MEDIA CON COBERTURA
# ============================================================

def masked_mean_over_rows(
    image,
    coverage,
):

    valid = (
        coverage
        &
        np.isfinite(image)
    )


    sums = np.sum(

        np.where(
            valid,
            image,
            0.0,
        ),

        axis=0,
    )


    counts = np.sum(
        valid,
        axis=0,
    )


    result = np.full(

        image.shape[1],

        np.nan,

        dtype=np.float64,
    )


    np.divide(

        sums,

        counts,

        out=result,

        where=(
            counts > 0
        ),
    )


    return result


# ============================================================
# 25. AJUSTE RADIAL
# ============================================================

def fit_radial_peak_polar(
    intensity_polar,
    coverage_polar,
    q_axis,
    chi_axis,
    q_min_region,
    q_max_region,
    q_center_initial,
    chi_min_region,
    chi_max_region,
    chi_center_region,
):

    chi_mask = (

        (chi_axis >= chi_min_region)

        &

        (chi_axis <= chi_max_region)
    )


    if not np.any(
        chi_mask
    ):

        nearest = int(
            np.argmin(
                np.abs(
                    chi_axis
                    -
                    chi_center_region
                )
            )
        )


        chi_mask[
            nearest
        ] = True


    selected_intensity = intensity_polar[
        chi_mask,
        :
    ]


    selected_coverage = coverage_polar[
        chi_mask,
        :
    ]


    radial_profile = masked_mean_over_rows(

        selected_intensity,

        selected_coverage,
    )


    q_low = max(

        float(
            np.min(
                q_axis
            )
        ),

        q_min_region
        -
        FIT_Q_MARGIN,
    )


    q_high = min(

        float(
            np.max(
                q_axis
            )
        ),

        q_max_region
        +
        FIT_Q_MARGIN,
    )


    q_mask = (

        (q_axis >= q_low)

        &

        (q_axis <= q_high)
    )


    q_fit_data = q_axis[
        q_mask
    ]


    i_fit_data = radial_profile[
        q_mask
    ]


    valid = (

        np.isfinite(
            q_fit_data
        )

        &

        np.isfinite(
            i_fit_data
        )
    )


    q_fit_data = q_fit_data[
        valid
    ]


    i_fit_data = i_fit_data[
        valid
    ]


    if len(q_fit_data) < 8:

        return {
            "fit_ok": False,
            "q_fit": np.nan,
            "sigma_q": np.nan,
            "fwhm_q": np.nan,
        }


    dq = float(
        np.median(
            np.diff(
                q_fit_data
            )
        )
    )


    baseline = float(
        np.percentile(
            i_fit_data,
            20,
        )
    )


    amplitude = max(

        float(
            np.max(
                i_fit_data
            )
        )
        -
        baseline,

        1e-6,
    )


    sigma_initial = max(

        (
            q_max_region
            -
            q_min_region
        )
        /
        2.355,

        2.0
        *
        dq,
    )


    p0 = [

        amplitude,

        q_center_initial,

        sigma_initial,

        0.0,

        baseline,
    ]


    lower_bounds = [

        0.0,

        q_low,

        dq / 2.0,

        -np.inf,

        -np.inf,
    ]


    upper_bounds = [

        np.inf,

        q_high,

        max(
            q_high - q_low,
            dq,
        ),

        np.inf,

        np.inf,
    ]


    try:

        parameters, _ = curve_fit(

            gaussian_linear,

            q_fit_data,

            i_fit_data,

            p0=p0,

            bounds=(
                lower_bounds,
                upper_bounds,
            ),

            maxfev=20_000,
        )


        (
            _,
            q0,
            sigma,
            _,
            _,
        ) = parameters


        fwhm = (

            2.0

            *

            np.sqrt(
                2.0
                *
                np.log(2.0)
            )

            *

            sigma
        )


        return {
            "fit_ok": True,
            "q_fit": float(q0),
            "sigma_q": float(sigma),
            "fwhm_q": float(fwhm),
        }


    except Exception:

        return {
            "fit_ok": False,
            "q_fit": np.nan,
            "sigma_q": np.nan,
            "fwhm_q": np.nan,
        }


# ============================================================
# 26. CARACTERIZAR REGIÓN
# ============================================================

def characterize_region_geometry(
    region,
    raw_q_qchi,
    q_centers,
    qchi_centers,
):

    coords = region[
        "coords"
    ]


    rows = coords[
        :,
        0
    ]


    cols = coords[
        :,
        1
    ]


    q_values = q_centers[
        cols
    ]


    qchi_values = qchi_centers[
        rows
    ]


    raw_values = raw_q_qchi[
        rows,
        cols
    ]


    valid = (

        np.isfinite(
            raw_values
        )

        &

        (q_values > 0)
    )


    q_values = q_values[
        valid
    ]


    qchi_values = qchi_values[
        valid
    ]


    raw_values = raw_values[
        valid
    ]


    if q_values.size == 0:

        return None


    chi_values = q_qchi_to_chigi_deg(

        q_values,

        qchi_values,
    )


    weights = np.clip(

        raw_values,

        0.0,

        None,
    )


    if np.sum(weights) > 0:

        q_center = float(
            np.average(
                q_values,
                weights=weights,
            )
        )


        chi_center = float(
            np.average(
                chi_values,
                weights=weights,
            )
        )


    else:

        q_center = float(
            np.mean(
                q_values
            )
        )


        chi_center = float(
            np.mean(
                chi_values
            )
        )


    q_min = float(
        np.min(
            q_values
        )
    )


    q_max = float(
        np.max(
            q_values
        )
    )


    chi_min = float(
        np.min(
            chi_values
        )
    )


    chi_max = float(
        np.max(
            chi_values
        )
    )


    max_row = region[
        "max_row"
    ]


    max_col = region[
        "max_col"
    ]


    max_q = float(
        q_centers[
            max_col
        ]
    )


    max_qchi = float(
        qchi_centers[
            max_row
        ]
    )


    max_chi = float(

        q_qchi_to_chigi_deg(

            np.array(
                [max_q]
            ),

            np.array(
                [max_qchi]
            ),

        )[0]
    )


    return {

        "n_pixels":
            len(coords),

        "q_center_raw":
            q_center,

        "q_min":
            q_min,

        "q_max":
            q_max,

        "q_width":
            q_max - q_min,

        "chi_center":
            chi_center,

        "chi_min":
            chi_min,

        "chi_max":
            chi_max,

        "chi_span":
            chi_max - chi_min,

        "max_q":
            max_q,

        "max_qchi":
            max_qchi,

        "max_chi":
            max_chi,

        "intensity_mean":
            float(
                np.mean(
                    raw_values
                )
            ),

        "intensity_max":
            float(
                np.max(
                    raw_values
                )
            ),

        "intensity_sum":
            float(
                np.sum(
                    raw_values
                )
            ),
    }


# ============================================================
# 27. CONTORNO DE UNA REGIÓN
# ============================================================

def get_region_boundary_q_chi(
    region,
    shape,
    q_centers,
    qchi_centers,
):

    region_binary = np.zeros(
        shape,
        dtype=bool,
    )


    coords = region[
        "coords"
    ]


    region_binary[
        coords[:, 0],
        coords[:, 1],
    ] = True


    eroded = ndi.binary_erosion(

        region_binary,

        structure=np.ones(
            (
                3,
                3,
            ),
            dtype=bool,
        ),

        border_value=0,
    )


    boundary = (
        region_binary
        &
        ~eroded
    )


    rows, cols = np.where(
        boundary
    )


    q = q_centers[
        cols
    ]


    qchi = qchi_centers[
        rows
    ]


    chi = q_qchi_to_chigi_deg(
        q,
        qchi,
    )


    return (
        q,
        chi,
    )


# ============================================================
# 28. EJEMPLO INDIVIDUAL
# ============================================================

def main():

    poni_path = find_poni()


    if not EDF_PATH.exists():

        raise FileNotFoundError(
            EDF_PATH
        )


    # ========================================================
    # CARGAR EDF
    # ========================================================

    image = fabio.open(

        str(
            EDF_PATH
        )

    ).data.astype(

        np.float64,

        copy=False,
    )


    alpha_i_deg = alpha_i_from_filename(
        EDF_PATH.name
    )


    alpha_i_rad = np.deg2rad(
        alpha_i_deg
    )


    print("=" * 80)

    print("IMAGEN")

    print("=" * 80)

    print(
        EDF_PATH
    )

    print()

    print(
        "Shape:",
        image.shape,
    )

    print(
        f"alpha_i = "
        f"{alpha_i_deg:.2f}°"
    )


    # ========================================================
    # GEOMETRÍA
    # ========================================================

    fi = pyFAI.load(

        filename=str(
            poni_path
        ),

        type_=(
            "pyFAI.integrator.fiber."
            "FiberIntegrator"
        ),
    )


    print()

    print("=" * 80)

    print("GEOMETRÍA")

    print("=" * 80)

    print(
        fi.detector
    )

    print(
        f"dist = "
        f"{fi.dist * 1000:.3f} mm"
    )

    print(
        f"pixel = "
        f"{fi.detector.pixel1 * 1e6:.4f} µm"
    )

    print(
        f"sample_orientation = "
        f"{SAMPLE_ORIENTATION}"
    )


    # ========================================================
    # TRANSFORMAR
    # ========================================================

    print()

    print("=" * 80)

    print(
        "TRANSFORMANDO A (qIP,qOOP)"
    )

    print("=" * 80)


    (
        raw_q_qchi,
        coverage_q_qchi,
        q_centers,
        qchi_centers,

    ) = transform_image_to_q_qchi(

        fi,

        image,

        alpha_i_rad,
    )


    print()

    print("=" * 80)

    print(
        "GENERANDO MAPA (q,Qchi)"
    )

    print("=" * 80)

    print(
        "Shape:",
        raw_q_qchi.shape,
    )

    print(
        f"q = "
        f"{q_centers.min():.4f}"
        f" -> "
        f"{q_centers.max():.4f} Å^-1"
    )

    print(
        f"Qchi = "
        f"{qchi_centers.min():.4f}"
        f" -> "
        f"{qchi_centers.max():.4f} Å^-1"
    )


    # ========================================================
    # DETECCIÓN
    # ========================================================

    (
        detection_uint8,
        detection_clahe,
        detection_smooth,
        regions,
        diagnostics,

    ) = detect_from_q_qchi(

        raw_q_qchi,

        coverage_q_qchi,

        noise_tolerance=BASELINE_NTOL,
    )


    print()

    print("=" * 80)

    print(
        "DETECCIÓN MAXIMUMFINDER - NUMPY 2"
    )

    print("=" * 80)

    print(
        "Máximos locales 3x3:",
        diagnostics[
            "n_local_maxima"
        ],
    )

    print(
        f"Máximos supervivientes "
        f"(ntol={BASELINE_NTOL}):",
        diagnostics[
            "n_maximumfinder"
        ],
    )

    print(
        "Regiones finales:",
        diagnostics[
            "n_regions"
        ],
    )


    # ========================================================
    # MAPA POLAR
    # ========================================================

    print()

    print("=" * 80)

    print(
        "GENERANDO MAPA FÍSICO ORIGINAL "
        "I(q,chiGI)"
    )

    print("=" * 80)


    (
        q_polar,
        chi_polar,
        intensity_polar,
        coverage_polar,

    ) = build_polar_map(

        fi,

        image,

        alpha_i_rad,
    )


    # ========================================================
    # CARACTERIZAR REGIONES
    # ========================================================

    records = []


    for region_id, region in enumerate(
        regions,
        start=1,
    ):

        geometry = characterize_region_geometry(

            region,

            raw_q_qchi,

            q_centers,

            qchi_centers,
        )


        if geometry is None:

            continue


        fit = fit_radial_peak_polar(

            intensity_polar=(
                intensity_polar
            ),

            coverage_polar=(
                coverage_polar
            ),

            q_axis=(
                q_polar
            ),

            chi_axis=(
                chi_polar
            ),

            q_min_region=(
                geometry[
                    "q_min"
                ]
            ),

            q_max_region=(
                geometry[
                    "q_max"
                ]
            ),

            q_center_initial=(
                geometry[
                    "q_center_raw"
                ]
            ),

            chi_min_region=(
                geometry[
                    "chi_min"
                ]
            ),

            chi_max_region=(
                geometry[
                    "chi_max"
                ]
            ),

            chi_center_region=(
                geometry[
                    "chi_center"
                ]
            ),
        )


        records.append(

            {
                "region_id":
                    region_id,

                "n_pixels":
                    geometry[
                        "n_pixels"
                    ],

                "q_maximum_A^-1":
                    geometry[
                        "max_q"
                    ],

                "q_center_raw_A^-1":
                    geometry[
                        "q_center_raw"
                    ],

                "q_fit_A^-1":
                    fit[
                        "q_fit"
                    ],

                "fwhm_q_A^-1":
                    fit[
                        "fwhm_q"
                    ],

                "chi_maximum_deg":
                    geometry[
                        "max_chi"
                    ],

                "chi_center_deg":
                    geometry[
                        "chi_center"
                    ],

                "chi_min_deg":
                    geometry[
                        "chi_min"
                    ],

                "chi_max_deg":
                    geometry[
                        "chi_max"
                    ],

                "chi_span_deg":
                    geometry[
                        "chi_span"
                    ],

                "intensity_mean_raw":
                    geometry[
                        "intensity_mean"
                    ],

                "intensity_max_raw":
                    geometry[
                        "intensity_max"
                    ],

                "intensity_sum_raw":
                    geometry[
                        "intensity_sum"
                    ],

                "fit_ok":
                    fit[
                        "fit_ok"
                    ],

                "morphology_hint":
                    morphology_hint(
                        geometry[
                            "chi_span"
                        ]
                    ),
            }
        )


    detections_df = pd.DataFrame(
        records
    )


    # ========================================================
    # TABLA
    # ========================================================

    print()

    print("=" * 80)

    print(
        "CARACTERIZACIÓN DE REGIONES"
    )

    print("=" * 80)


    if detections_df.empty:

        print(
            "No se detectaron regiones."
        )

    else:

        print(

            detections_df[
                [
                    "region_id",
                    "q_maximum_A^-1",
                    "q_fit_A^-1",
                    "fwhm_q_A^-1",
                    "chi_maximum_deg",
                    "chi_center_deg",
                    "chi_span_deg",
                    "morphology_hint",
                ]
            ].to_string(

                index=False,

                float_format=lambda x:
                    f"{x:.4f}",
            )
        )


    # ========================================================
    # COLORMAP
    # ========================================================

    cmap = plt.cm.inferno.copy()

    cmap.set_bad(
        "lightgray"
    )


    # ========================================================
    # FIGURA 1
    # ========================================================

    valid_original = image[
        np.isfinite(image)
        &
        (image >= 0)
    ]


    fig, ax = plt.subplots(
        figsize=(7, 11)
    )


    im = ax.imshow(

        image,

        origin="upper",

        cmap="inferno",

        vmin=np.percentile(
            valid_original,
            1,
        ),

        vmax=np.percentile(
            valid_original,
            99.5,
        ),

        aspect="auto",
    )


    ax.set_title(
        "1. EDF original"
    )

    ax.set_xlabel(
        "x [píxel]"
    )

    ax.set_ylabel(
        "y [píxel]"
    )


    fig.colorbar(
        im,
        ax=ax,
        label="Intensidad",
    )


    fig.tight_layout()


    FIG_1 = (
        OUTPUT_DIR
        / "01_edf_original.png"
    )


    fig.savefig(
        FIG_1,
        dpi=200,
        bbox_inches="tight",
    )


    plt.show()


    # ========================================================
    # FIGURA 2
    # ========================================================

    raw_masked = np.ma.masked_where(

        ~coverage_q_qchi,

        raw_q_qchi,
    )


    valid_raw = raw_q_qchi[

        coverage_q_qchi

        &

        np.isfinite(
            raw_q_qchi
        )
    ]


    fig, ax = plt.subplots(
        figsize=(12, 7)
    )


    im = ax.imshow(

        raw_masked,

        origin="lower",

        extent=[
            q_centers.min(),
            q_centers.max(),
            qchi_centers.min(),
            qchi_centers.max(),
        ],

        cmap=cmap,

        vmin=np.percentile(
            valid_raw,
            1,
        ),

        vmax=np.percentile(
            valid_raw,
            99.5,
        ),

        aspect="auto",
    )


    ax.set_xlabel(
        "$q$ [$\\AA^{-1}$]"
    )

    ax.set_ylabel(
        "$Q_\\chi$ [$\\AA^{-1}$]"
    )

    ax.set_title(
        "2. Datos originales $I(q,Q_\\chi)$"
    )


    fig.colorbar(
        im,
        ax=ax,
        label="Intensidad original",
    )


    fig.tight_layout()


    FIG_2 = (
        OUTPUT_DIR
        / "02_q_qchi_original.png"
    )


    fig.savefig(
        FIG_2,
        dpi=200,
        bbox_inches="tight",
    )


    plt.show()


    # ========================================================
    # FIGURA 3
    # ========================================================

    detection_masked = np.ma.masked_where(

        ~coverage_q_qchi,

        detection_smooth,
    )


    fig, ax = plt.subplots(
        figsize=(12, 7)
    )


    im = ax.imshow(

        detection_masked,

        origin="lower",

        extent=[
            q_centers.min(),
            q_centers.max(),
            qchi_centers.min(),
            qchi_centers.max(),
        ],

        cmap=cmap,

        aspect="auto",
    )


    for region_id, region in enumerate(
        regions,
        start=1,
    ):

        coords = region[
            "coords"
        ]


        region_mask = np.zeros_like(

            coverage_q_qchi,

            dtype=bool,
        )


        region_mask[
            coords[:, 0],
            coords[:, 1],
        ] = True


        ax.contour(

            q_centers,

            qchi_centers,

            region_mask.astype(
                float
            ),

            levels=[
                0.5
            ],

            colors=REGION_COLOR,

            linewidths=1.4,
        )


        max_q = q_centers[
            region[
                "max_col"
            ]
        ]


        max_qchi = qchi_centers[
            region[
                "max_row"
            ]
        ]


        ax.scatter(

            max_q,

            max_qchi,

            marker="x",

            color=MAXIMUM_COLOR,

            s=50,

            linewidths=1.5,
        )


        ax.text(

            max_q,

            max_qchi,

            f" {region_id}",

            color=REGION_COLOR,

            fontsize=8,

            fontweight="bold",
        )


    ax.set_xlabel(
        "$q$ [$\\AA^{-1}$]"
    )

    ax.set_ylabel(
        "$Q_\\chi$ [$\\AA^{-1}$]"
    )

    ax.set_title(
        f"3. MaximumFinder (ntol={BASELINE_NTOL})"
    )


    fig.colorbar(
        im,
        ax=ax,
        label="Intensidad procesada",
    )


    fig.tight_layout()


    FIG_3 = (
        OUTPUT_DIR
        / "03_maximumfinder_detection.png"
    )


    fig.savefig(
        FIG_3,
        dpi=200,
        bbox_inches="tight",
    )


    plt.show()


    # ========================================================
    # FIGURA 4
    # ========================================================

    polar_masked = np.ma.masked_where(

        ~coverage_polar,

        intensity_polar,
    )


    valid_polar = intensity_polar[

        coverage_polar

        &

        np.isfinite(
            intensity_polar
        )
    ]


    fig, ax = plt.subplots(
        figsize=(12, 8)
    )


    im = ax.imshow(

        polar_masked,

        origin="lower",

        extent=[
            q_polar.min(),
            q_polar.max(),
            chi_polar.min(),
            chi_polar.max(),
        ],

        cmap=cmap,

        vmin=np.percentile(
            valid_polar,
            1,
        ),

        vmax=np.percentile(
            valid_polar,
            99.5,
        ),

        aspect="auto",
    )


    for region_id, region in enumerate(
        regions,
        start=1,
    ):

        boundary_q, boundary_chi = (
            get_region_boundary_q_chi(

                region,

                coverage_q_qchi.shape,

                q_centers,

                qchi_centers,
            )
        )


        ax.scatter(

            boundary_q,

            boundary_chi,

            s=5,

            color=REGION_COLOR,

            alpha=0.95,
        )


        max_q = q_centers[
            region[
                "max_col"
            ]
        ]


        max_qchi = qchi_centers[
            region[
                "max_row"
            ]
        ]


        max_chi = q_qchi_to_chigi_deg(

            np.array(
                [max_q]
            ),

            np.array(
                [max_qchi]
            ),

        )[0]


        ax.scatter(

            max_q,

            max_chi,

            marker="x",

            color=MAXIMUM_COLOR,

            s=50,

            linewidths=1.5,
        )


        ax.text(

            max_q,

            max_chi,

            f" {region_id}",

            color=REGION_COLOR,

            fontsize=8,

            fontweight="bold",
        )


    ax.set_xlabel(
        "$q$ [$\\AA^{-1}$]"
    )

    ax.set_ylabel(
        "$\\chi_{GI}$ [grados]"
    )

    ax.set_title(
        "4. Regiones detectadas sobre "
        "$I(q,\\chi_{GI})$ original"
    )


    fig.colorbar(
        im,
        ax=ax,
        label="Intensidad original",
    )


    fig.tight_layout()


    FIG_4 = (
        OUTPUT_DIR
        / "04_detections_on_q_chi_original.png"
    )


    fig.savefig(
        FIG_4,
        dpi=200,
        bbox_inches="tight",
    )


    plt.show()


    # ========================================================
    # CSV
    # ========================================================

    CSV_PATH = (
        OUTPUT_DIR
        / "detections_maximumfinder_numpy2.csv"
    )


    detections_df.to_csv(
        CSV_PATH,
        index=False,
    )


    print()

    print("=" * 80)

    print("RESUMEN")

    print("=" * 80)

    print(
        f"Máximos locales iniciales: "
        f"{diagnostics['n_local_maxima']}"
    )

    print(
        f"Máximos supervivientes: "
        f"{diagnostics['n_maximumfinder']}"
    )

    print(
        f"Regiones finales: "
        f"{diagnostics['n_regions']}"
    )

    print(
        f"Noise tolerance: "
        f"{BASELINE_NTOL}"
    )

    print()

    print(
        "Archivos guardados:"
    )

    print(
        FIG_1
    )

    print(
        FIG_2
    )

    print(
        FIG_3
    )

    print(
        FIG_4
    )

    print(
        CSV_PATH
    )

    print()

    print(
        "Proceso terminado."
    )


# ============================================================
# MUY IMPORTANTE:
#
# Esto impide que main() se ejecute cuando otro script hace:
#
# from deteccion_region_growing_giwaxs import ...
#
# ============================================================

if __name__ == "__main__":

    main()