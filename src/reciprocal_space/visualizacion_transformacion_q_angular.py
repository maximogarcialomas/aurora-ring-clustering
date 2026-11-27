# ============================================================
# VISUALIZACIÓN GIWAXS
#
# (x, y) -> (qIP, qOOP) -> (q, chi_GI)
#
# ORIENTACIÓN FIJADA PARA NUESTRO MONTAJE:
#
#     sample_orientation = 4
#
# Cuadrante utilizado:
#
#     qIP  >= 0
#     qOOP >= 0
#
# Representación angular:
#
#     0° <= chi_GI <= 90°
#
# IMPORTANTE:
#
# - NO se aplica simetría.
# - NO se refleja la imagen.
# - NO se duplican datos.
# - NO se normaliza para los cálculos.
# - NO se resta fondo.
# - Los percentiles solo afectan a la visualización.
# - Se utiliza WAXS_20cm.poni, el PONI de las muestras.
#
# ============================================================


from pathlib import Path

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pyFAI


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

PROJECT_ROOT = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering"
)

RAW_DIR = PROJECT_ROOT / "RAW"


# ------------------------------------------------------------
# IMAGEN EXPERIMENTAL
#
# Cambiar únicamente esta ruta para visualizar otra imagen.
# ------------------------------------------------------------

EDF_PATH = (
    RAW_DIR
    / "d2420_003_03"
    / "rayonix_d2420_003_03_000_0002.edf"
)


# ============================================================
# 2. LOCALIZAR WAXS_20cm.poni
# ============================================================

possible_poni_paths = [
    PROJECT_ROOT / "WAXS_20cm.poni",
    RAW_DIR / "WAXS_20cm.poni",
    PROJECT_ROOT / "src" / "WAXS_20cm.poni",
]


PONI_PATH = None


for candidate in possible_poni_paths:

    if candidate.exists():

        PONI_PATH = candidate

        break


# Si no está en las rutas habituales, buscarlo
# dentro de todo el proyecto.

if PONI_PATH is None:

    matches = list(
        PROJECT_ROOT.rglob(
            "WAXS_20cm.poni"
        )
    )

    if len(matches) == 1:

        PONI_PATH = matches[0]

    elif len(matches) == 0:

        raise FileNotFoundError(
            "No se encontró WAXS_20cm.poni "
            "dentro del proyecto."
        )

    else:

        raise RuntimeError(
            "Se encontraron varios WAXS_20cm.poni:\n"
            + "\n".join(
                str(path)
                for path in matches
            )
        )


# ============================================================
# 3. DIRECTORIO DE SALIDA
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "visualizacion_q_angular"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 4. ÁNGULO DE INCIDENCIA
# ============================================================

ALPHA_I_MAP = {
    "0000": 0.00,
    "0001": 0.15,
    "0002": 0.20,
    "0003": 0.30,
    "0004": 0.40,
}


def alpha_i_from_filename(
    filename,
):
    """
    Extrae alpha_i del último bloque del nombre EDF.

    Ejemplo:

        ..._0002.edf

    corresponde a:

        alpha_i = 0.20 grados
    """

    code = (
        Path(filename)
        .stem
        .split("_")[-1]
    )


    if code not in ALPHA_I_MAP:

        raise ValueError(
            f"Código de alpha_i no reconocido: {code}"
        )


    return ALPHA_I_MAP[
        code
    ]


# ============================================================
# 5. ORIENTACIÓN DE LA MUESTRA
# ============================================================
#
# Después de comparar las 8 posibilidades hemos elegido:
#
# sample_orientation = 4
#
# porque coloca la región mayoritariamente medida en:
#
#     qIP  > 0
#     qOOP > 0
#
# ============================================================

SAMPLE_ORIENTATION = 4


# Tilt adicional de la muestra.
#
# NO confundir con rot1/rot2 del detector,
# que ya están incluidos en el PONI.

SAMPLE_TILT_DEG = 0.0


# ============================================================
# 6. CUADRANTE ANGULAR
# ============================================================
#
# Para sample_orientation = 4 utilizamos:
#
#     0° <= chi_GI <= 90°
#
# No se crea el cuadrante contrario.
#
# ============================================================

CHI_MIN_DEG = 0.0
CHI_MAX_DEG = 90.0


# ============================================================
# 7. RESOLUCIÓN DE LOS MAPAS
# ============================================================

# I(qIP, qOOP)

N_QIP = 700
N_QOOP = 700


# I(q, chi_GI)

N_Q_POLAR = 700
N_CHI_POLAR = 360


# ============================================================
# 8. VISUALIZACIÓN
# ============================================================

DISPLAY_LOW_PERCENTILE = 1.0
DISPLAY_HIGH_PERCENTILE = 99.5


def get_display_limits_raw(
    image,
):
    """
    Límites de visualización para el EDF original.

    Solo afectan a matplotlib.
    """

    valid = image[
        np.isfinite(image)
        &
        (image >= 0)
    ]


    if valid.size == 0:

        raise ValueError(
            "No existen intensidades válidas."
        )


    vmin = float(
        np.percentile(
            valid,
            DISPLAY_LOW_PERCENTILE,
        )
    )


    vmax = float(
        np.percentile(
            valid,
            DISPLAY_HIGH_PERCENTILE,
        )
    )


    if vmax <= vmin:

        vmax = float(
            np.max(valid)
        )


    return vmin, vmax


def get_display_limits_remapped(
    image,
):
    """
    Límites para los mapas remapeados.

    Los ceros de bins sin cobertura se excluyen.
    """

    valid = image[
        np.isfinite(image)
        &
        (image > 0)
    ]


    if valid.size == 0:

        raise ValueError(
            "El mapa no contiene "
            "intensidades positivas."
        )


    vmin = float(
        np.percentile(
            valid,
            DISPLAY_LOW_PERCENTILE,
        )
    )


    vmax = float(
        np.percentile(
            valid,
            DISPLAY_HIGH_PERCENTILE,
        )
    )


    if vmax <= vmin:

        vmax = float(
            np.max(valid)
        )


    return vmin, vmax


def mask_empty_bins(
    image,
):
    """
    Enmascara bins sin datos.

    Gris:
        no existe cobertura del detector.

    Inferno:
        intensidad realmente medida.
    """

    return np.ma.masked_where(
        (~np.isfinite(image))
        |
        (image <= 0),
        image,
    )


def build_inferno_cmap():
    """
    Inferno para datos medidos.

    Gris claro para bins sin cobertura.
    """

    cmap = plt.cm.inferno.copy()

    cmap.set_bad(
        "lightgray"
    )

    return cmap


# ============================================================
# 9. COMPROBAR ARCHIVOS
# ============================================================

if not EDF_PATH.exists():

    raise FileNotFoundError(
        f"No existe el EDF:\n"
        f"{EDF_PATH}"
    )


print("=" * 80)
print("ARCHIVOS")
print("=" * 80)

print(
    "EDF:"
)

print(
    EDF_PATH
)

print()

print(
    "PONI:"
)

print(
    PONI_PATH
)


# ============================================================
# 10. CARGAR EDF
# ============================================================

edf = fabio.open(
    str(EDF_PATH)
)


image = edf.data.astype(
    np.float64,
    copy=False,
)


alpha_i_deg = (
    alpha_i_from_filename(
        EDF_PATH.name
    )
)


alpha_i_rad = np.deg2rad(
    alpha_i_deg
)


sample_tilt_rad = np.deg2rad(
    SAMPLE_TILT_DEG
)


print()
print("=" * 80)
print("IMAGEN")
print("=" * 80)

print(
    "Shape:",
    image.shape,
)

print(
    f"alpha_i = "
    f"{alpha_i_deg:.2f}°"
)

print(
    f"alpha_i = "
    f"{alpha_i_rad:.8f} rad"
)


# ============================================================
# 11. CARGAR PONI COMO FiberIntegrator
# ============================================================

fi = pyFAI.load(
    filename=str(
        PONI_PATH
    ),

    type_=(
        "pyFAI.integrator.fiber."
        "FiberIntegrator"
    ),
)


# ============================================================
# Mostrar parámetros relevantes sin imprimir el estado
# interno de incident_angle de FiberIntegrator.
#
# El alpha_i correcto se pasa explícitamente en cada
# integración.
# ============================================================

print()
print("=" * 80)
print("GEOMETRÍA")
print("=" * 80)

print(
    f"Detector:"
)

print(
    fi.detector
)

print()

print(
    f"Distancia = "
    f"{fi.dist * 1000:.4f} mm"
)

print(
    f"PONI1 = "
    f"{fi.poni1:.8f} m"
)

print(
    f"PONI2 = "
    f"{fi.poni2:.8f} m"
)

print()

print(
    f"rot1 = "
    f"{fi.rot1:.8f} rad"
)

print(
    f"rot2 = "
    f"{fi.rot2:.8f} rad"
)

print(
    f"rot3 = "
    f"{fi.rot3:.8f} rad"
)

print()

print(
    f"pixel1 = "
    f"{fi.detector.pixel1 * 1e6:.6f} µm"
)

print(
    f"pixel2 = "
    f"{fi.detector.pixel2 * 1e6:.6f} µm"
)

print()

print(
    f"lambda = "
    f"{fi.wavelength * 1e10:.6f} Å"
)

print()

print(
    f"sample_orientation = "
    f"{SAMPLE_ORIENTATION}"
)

print(
    f"sample tilt = "
    f"{SAMPLE_TILT_DEG:.3f}°"
)


# ============================================================
# 12. FIGURA 1
#
# IMAGEN ORIGINAL I(x,y)
# ============================================================

vmin_raw, vmax_raw = (
    get_display_limits_raw(
        image
    )
)


fig, ax = plt.subplots(
    figsize=(7, 11)
)


im = ax.imshow(
    image,

    origin="upper",

    cmap="inferno",

    vmin=vmin_raw,
    vmax=vmax_raw,

    aspect="auto",
)


ax.set_title(
    "1. Imagen original del detector\n"
    f"$\\alpha_i$ = "
    f"{alpha_i_deg:.2f}°"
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
    label="Intensidad [cuentas]",
)


fig.tight_layout()


FIGURE_1_PATH = (
    OUTPUT_DIR
    / "01_detector_xy_inferno.png"
)


fig.savefig(
    FIGURE_1_PATH,
    dpi=200,
    bbox_inches="tight",
)


plt.show()


# ============================================================
# 13. TRANSFORMACIÓN:
#
# (x,y) -> (qIP,qOOP)
# ============================================================

print()
print("=" * 80)
print("TRANSFORMACIÓN A (qIP, qOOP)")
print("=" * 80)


result_q = (
    fi.integrate2d_grazing_incidence(
        data=image,

        npt_ip=N_QIP,
        npt_oop=N_QOOP,

        unit_ip="qip_A^-1",
        unit_oop="qoop_A^-1",

        sample_orientation=(
            SAMPLE_ORIENTATION
        ),

        incident_angle=(
            alpha_i_rad
        ),

        tilt_angle=(
            sample_tilt_rad
        ),

        angle_unit="rad",

        correctSolidAngle=False,

        method=(
            "no",
            "histogram",
            "cython",
        ),
    )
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


print(
    "Shape:",
    intensity_q.shape,
)

print(
    f"qIP = "
    f"{q_ip.min():.4f} "
    f"-> "
    f"{q_ip.max():.4f} Å^-1"
)

print(
    f"qOOP = "
    f"{q_oop.min():.4f} "
    f"-> "
    f"{q_oop.max():.4f} Å^-1"
)


# ============================================================
# 14. COMPROBAR COBERTURA DEL PRIMER CUADRANTE
# ============================================================

QIP_GRID, QOOP_GRID = np.meshgrid(
    q_ip,
    q_oop,
)


valid_q = (
    np.isfinite(intensity_q)
    &
    (intensity_q > 0)
)


first_quadrant = (
    (QIP_GRID >= 0)
    &
    (QOOP_GRID >= 0)
)


n_valid = int(
    valid_q.sum()
)


n_q1 = int(
    (
        valid_q
        &
        first_quadrant
    ).sum()
)


q1_percentage = (
    100
    * n_q1
    / n_valid
)


print()

print(
    "Cobertura en "
    "qIP>=0, qOOP>=0:"
)

print(
    f"{q1_percentage:.2f}% "
    "de los bins medidos"
)


# ============================================================
# 15. FIGURA 2
#
# I(qIP,qOOP)
# ============================================================

intensity_q_masked = (
    mask_empty_bins(
        intensity_q
    )
)


vmin_q, vmax_q = (
    get_display_limits_remapped(
        intensity_q
    )
)


cmap_q = (
    build_inferno_cmap()
)


fig, ax = plt.subplots(
    figsize=(9, 8)
)


im = ax.imshow(
    intensity_q_masked,

    origin="lower",

    extent=[
        q_ip.min(),
        q_ip.max(),
        q_oop.min(),
        q_oop.max(),
    ],

    cmap=cmap_q,

    vmin=vmin_q,
    vmax=vmax_q,

    aspect="auto",
)


# ------------------------------------------------------------
# Ejes de los cuadrantes
# ------------------------------------------------------------

ax.axvline(
    0,
    linestyle="--",
    linewidth=0.8,
    alpha=0.6,
)


ax.axhline(
    0,
    linestyle="--",
    linewidth=0.8,
    alpha=0.6,
)


ax.set_title(
    "2. Espacio recíproco GIWAXS\n"
    f"$\\alpha_i$ = "
    f"{alpha_i_deg:.2f}°, "
    f"sample orientation = "
    f"{SAMPLE_ORIENTATION}"
)


ax.set_xlabel(
    "$q_{IP}$ [$\\AA^{-1}$]"
)


ax.set_ylabel(
    "$q_{OOP}$ [$\\AA^{-1}$]"
)


fig.colorbar(
    im,
    ax=ax,
    label="Intensidad",
)


fig.tight_layout()


FIGURE_2_PATH = (
    OUTPUT_DIR
    / "02_qip_qoop_orientation4.png"
)


fig.savefig(
    FIGURE_2_PATH,
    dpi=200,
    bbox_inches="tight",
)


plt.show()


# ============================================================
# 16. TRANSFORMACIÓN:
#
# (qIP,qOOP) -> (q,chi_GI)
#
# SOLO EL CUADRANTE:
#
#     0° <= chi_GI <= 90°
#
# ============================================================

print()
print("=" * 80)
print("TRANSFORMACIÓN A (q, chi_GI)")
print("=" * 80)

print(
    f"Rango angular: "
    f"{CHI_MIN_DEG:.1f}° "
    f"-> "
    f"{CHI_MAX_DEG:.1f}°"
)


result_polar = (
    fi.integrate2d_polar(
        data=image,

        npt_ip=N_Q_POLAR,
        npt_oop=N_CHI_POLAR,

        polar_degrees=True,

        radial_unit="A^-1",

        rotate=False,

        # ----------------------------------------------------
        # Solo el primer cuadrante.
        # ----------------------------------------------------

        oop_range=(
            CHI_MIN_DEG,
            CHI_MAX_DEG,
        ),

        sample_orientation=(
            SAMPLE_ORIENTATION
        ),

        incident_angle=(
            alpha_i_rad
        ),

        tilt_angle=(
            sample_tilt_rad
        ),

        angle_unit="rad",

        correctSolidAngle=False,

        method=(
            "no",
            "histogram",
            "cython",
        ),
    )
)


# ============================================================
# Con rotate=False:
#
# result_polar.inplane
#     -> q
#
# result_polar.outofplane
#     -> chi_GI
#
# ============================================================

q_axis = np.asarray(
    result_polar.inplane
)


chi_axis = np.asarray(
    result_polar.outofplane
)


intensity_polar = np.asarray(
    result_polar.intensity
)


print()

print(
    "Shape:",
    intensity_polar.shape,
)

print(
    "Unidad q:",
    result_polar.ip_unit,
)

print(
    "Unidad chi:",
    result_polar.oop_unit,
)

print()

print(
    f"q = "
    f"{q_axis.min():.4f} "
    f"-> "
    f"{q_axis.max():.4f} Å^-1"
)

print(
    f"chi_GI = "
    f"{chi_axis.min():.2f} "
    f"-> "
    f"{chi_axis.max():.2f}°"
)


# ============================================================
# 17. FIGURA 3
#
# I(q, chi_GI)
#
# Sin simetría.
# Sin reflexión.
# Sin duplicación.
# ============================================================

intensity_polar_masked = (
    mask_empty_bins(
        intensity_polar
    )
)


vmin_polar, vmax_polar = (
    get_display_limits_remapped(
        intensity_polar
    )
)


cmap_polar = (
    build_inferno_cmap()
)


fig, ax = plt.subplots(
    figsize=(11, 8)
)


im = ax.imshow(
    intensity_polar_masked,

    origin="lower",

    extent=[
        q_axis.min(),
        q_axis.max(),
        chi_axis.min(),
        chi_axis.max(),
    ],

    cmap=cmap_polar,

    vmin=vmin_polar,
    vmax=vmax_polar,

    aspect="auto",
)


ax.set_title(
    "3. Representación angular "
    "en espacio recíproco\n"
    "primer cuadrante medido"
)


ax.set_xlabel(
    "$q$ [$\\AA^{-1}$]"
)


ax.set_ylabel(
    "$\\chi_{GI}$ [grados]"
)


fig.colorbar(
    im,
    ax=ax,
    label="Intensidad",
)


fig.tight_layout()


FIGURE_3_PATH = (
    OUTPUT_DIR
    / "03_q_chi_orientation4_0_90.png"
)


fig.savefig(
    FIGURE_3_PATH,
    dpi=200,
    bbox_inches="tight",
)


plt.show()


# ============================================================
# 18. RESUMEN FINAL
# ============================================================

print()
print("=" * 80)
print("RESUMEN")
print("=" * 80)

print(
    f"Imagen:"
)

print(
    EDF_PATH
)

print()

print(
    f"PONI:"
)

print(
    PONI_PATH
)

print()

print(
    f"alpha_i = "
    f"{alpha_i_deg:.2f}°"
)

print(
    f"sample_orientation = "
    f"{SAMPLE_ORIENTATION}"
)

print(
    f"chi_GI = "
    f"[{CHI_MIN_DEG:.1f}, "
    f"{CHI_MAX_DEG:.1f}]°"
)

print()

print(
    f"Cobertura dominante Q1 = "
    f"{q1_percentage:.2f}%"
)

print()

print(
    "Transformaciones:"
)

print(
    "  (x,y)"
)

print(
    "      -> (qIP,qOOP)"
)

print(
    "      -> (q,chi_GI)"
)

print()

print(
    "No se ha aplicado:"
)

print(
    "  - simetría"
)

print(
    "  - reflexión"
)

print(
    "  - duplicación de datos"
)

print(
    "  - normalización de intensidad"
)

print(
    "  - resta de fondo"
)

print()

print(
    "Gris claro = "
    "sin cobertura del detector"
)

print(
    "Inferno = "
    "datos realmente medidos"
)

print()

print(
    "Figuras guardadas:"
)

print(
    FIGURE_1_PATH
)

print(
    FIGURE_2_PATH
)

print(
    FIGURE_3_PATH
)

print()

print(
    "Proceso terminado."
)