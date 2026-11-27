"""
Estimación ROBUSTA del centro geométrico usando N imágenes EDF aleatorias.

OBJETIVO
--------
Este script SOLO estima el centro.

No intenta identificar el anillo exterior.
El radio obtenido al ajustar una circunferencia se utiliza únicamente
como parámetro auxiliar para estimar el centro de curvatura.

Idea:
1) Seleccionar N EDF al azar.
2) En cada imagen:
   - trabajar en una ROI amplia;
   - detectar una componente brillante con forma de arco;
   - extraer una cresta;
   - ajustar una circunferencia robustamente;
   - obtener (xc, yc) de esa imagen.
3) Detectar estimaciones claramente malas mediante:
   - RMSE del ajuste circular;
   - desviación robusta del centro respecto al conjunto.
4) Calcular el CENTRO ROBUSTO FINAL como la mediana de los centros válidos.
5) Mostrar:
   - mosaico de las imágenes;
   - comparación de centros;
   - resumen numérico en terminal.

NO GUARDA NINGÚN ARCHIVO.
Todos los gráficos se muestran con plt.show().
"""

from pathlib import Path
import re
import math
import argparse

import numpy as np
import matplotlib.pyplot as plt

from scipy.ndimage import gaussian_filter, label, find_objects
from scipy.optimize import least_squares


# ============================================================
# CONFIGURACIÓN
# ============================================================


DEFAULT_ROOT = Path("/home/mgarcia/2026-Aurora_IA_Scattering/RAW")

# ROI amplia donde buscamos algún arco útil.
# x_min, x_max, y_min, y_max
DEFAULT_ROI = (0, 650, 2150, 2690)

GAUSSIAN_SIGMA = 2.0
THRESHOLD_PERCENTILE = 95.0

# Criterios para marcar ajustes sospechosos.
# El RMSE se refiere SOLO al ajuste de los puntos a una circunferencia.
RMSE_MAX = 5.0

# Umbral de z-score robusto para xc/yc.
ROBUST_Z_MAX = 3.5

GRID_NCOLS = 3


FOLDER_REGEX = re.compile(
    r"^d[0-9]{4}_[0-9]{1,3}_[0-9]{1,3}$"
)

# ============================================================
# LECTURA EDF
# ============================================================

def _get_header_value(header, key):
    m = re.search(
        rf"{re.escape(key)}\s*=\s*([^;]+)\s*;",
        header
    )
    if not m:
        raise ValueError(
            f"No se encontró '{key}' en la cabecera EDF."
        )
    return m.group(1).strip()


def read_edf(path):
    """
    Lector mínimo de EDF para imágenes 2D.
    """
    path = Path(path)

    with open(path, "rb") as f:
        header_bytes = f.read(
            min(16384, path.stat().st_size)
        )

    header = header_bytes.decode(
        "latin1",
        errors="ignore"
    )

    dim1 = int(_get_header_value(header, "Dim_1"))
    dim2 = int(_get_header_value(header, "Dim_2"))
    data_type = _get_header_value(header, "DataType")
    byte_order = _get_header_value(header, "ByteOrder")

    dtype_map = {
        "UnsignedByte": np.uint8,
        "SignedByte": np.int8,
        "UnsignedShort": np.uint16,
        "SignedShort": np.int16,
        "UnsignedInteger": np.uint32,
        "SignedInteger": np.int32,
        "FloatValue": np.float32,
        "DoubleValue": np.float64,
    }

    if data_type not in dtype_map:
        raise ValueError(
            f"DataType EDF no soportado: {data_type}"
        )

    base_dtype = np.dtype(dtype_map[data_type])

    if byte_order == "LowByteFirst":
        dtype = base_dtype.newbyteorder("<")
    elif byte_order == "HighByteFirst":
        dtype = base_dtype.newbyteorder(">")
    else:
        dtype = base_dtype

    n_pixels = dim1 * dim2
    payload_bytes = n_pixels * dtype.itemsize

    header_size = path.stat().st_size - payload_bytes

    if header_size < 0:
        raise ValueError(
            "Tamaño de archivo incompatible con cabecera EDF."
        )

    with open(path, "rb") as f:
        f.seek(header_size)
        image = np.fromfile(
            f,
            dtype=dtype,
            count=n_pixels
        )

    if image.size != n_pixels:
        raise ValueError(
            f"Se esperaban {n_pixels} píxeles y "
            f"se leyeron {image.size}."
        )

    return image.reshape(
        dim2,
        dim1
    ).astype(np.float32)


# ============================================================
# EXTRACCIÓN DE UN ARCO ÚTIL
# ============================================================

def extract_ring_ridge(
    image,
    roi,
    sigma=GAUSSIAN_SIGMA,
    percentile=THRESHOLD_PERCENTILE,
):
    """
    Busca una componente brillante y extendida en la ROI.

    IMPORTANTE:
    No importa si corresponde a un anillo interior o exterior.
    Solo necesitamos que sea un arco aproximadamente circular,
    porque los anillos deben compartir el mismo centro.
    """
    x0, x1, y0, y1 = roi

    if (
        x0 < 0 or y0 < 0 or
        x1 > image.shape[1] or
        y1 > image.shape[0]
    ):
        raise ValueError(
            f"ROI {roi} fuera de la imagen "
            f"{image.shape[::-1]}."
        )

    crop = image[y0:y1, x0:x1]

    smooth = gaussian_filter(
        crop,
        sigma=sigma
    )

    threshold = np.percentile(
        smooth,
        percentile
    )

    mask = smooth > threshold

    labels, nlabels = label(mask)

    if nlabels == 0:
        raise RuntimeError(
            "No se encontraron componentes brillantes."
        )

    components = []

    for lab_id, sl in enumerate(
        find_objects(labels),
        start=1
    ):
        if sl is None:
            continue

        yy_sl, xx_sl = sl

        component_mask = (
            labels[sl] == lab_id
        )

        area = int(component_mask.sum())

        x_span = (
            xx_sl.stop - xx_sl.start
        )
        y_span = (
            yy_sl.stop - yy_sl.start
        )

        # Favorece componentes grandes y extendidas.
        score = (
            area *
            np.sqrt(
                max(x_span, 1) *
                max(y_span, 1)
            )
        )

        components.append(
            {
                "score": score,
                "area": area,
                "x_span": x_span,
                "y_span": y_span,
                "label": lab_id,
            }
        )

    if not components:
        raise RuntimeError(
            "No se pudieron analizar componentes conexas."
        )

    components.sort(
        key=lambda d: d["score"],
        reverse=True
    )

    selected_label = components[0]["label"]

    yy, xx = np.nonzero(
        labels == selected_label
    )

    ridge_points = []

    # Reducimos la banda brillante a un punto por columna:
    # el de máxima intensidad.
    for x_local in np.unique(xx):

        ids = np.where(
            xx == x_local
        )[0]

        ys_local = yy[ids]

        vals = smooth[
            ys_local,
            np.full_like(
                ys_local,
                x_local
            )
        ]

        best = np.argmax(vals)
        y_local = ys_local[best]

        ridge_points.append(
            (
                x_local + x0,
                y_local + y0
            )
        )

    ridge_points = np.asarray(
        ridge_points,
        dtype=np.float64
    )

    if len(ridge_points) < 20:
        raise RuntimeError(
            "Muy pocos puntos de cresta: "
            f"{len(ridge_points)}"
        )

    return ridge_points


# ============================================================
# AJUSTE CIRCULAR
# ============================================================

def algebraic_circle_fit(points):
    """
    Inicialización algebraica de la circunferencia.
    """
    x = points[:, 0]
    y = points[:, 1]

    A = np.column_stack(
        (
            2.0 * x,
            2.0 * y,
            np.ones_like(x)
        )
    )

    b = x*x + y*y

    xc, yc, D = np.linalg.lstsq(
        A,
        b,
        rcond=None
    )[0]

    r2 = (
        D +
        xc*xc +
        yc*yc
    )

    if r2 <= 0:
        raise RuntimeError(
            "El ajuste algebraico produjo r² <= 0."
        )

    r = np.sqrt(r2)

    return np.array(
        [xc, yc, r],
        dtype=np.float64
    )


def robust_circle_fit(points):
    """
    Refinamiento geométrico robusto.

    El radio NO se interpreta físicamente.
    Se utiliza únicamente para estimar correctamente
    el centro de curvatura.
    """
    p0 = algebraic_circle_fit(points)

    x = points[:, 0]
    y = points[:, 1]

    def residuals(p):
        xc, yc, r = p

        return (
            np.sqrt(
                (x-xc)**2 +
                (y-yc)**2
            )
            - r
        )

    result = least_squares(
        residuals,
        p0,
        loss="soft_l1",
        f_scale=1.5,
    )

    xc, yc, r_aux = result.x

    residual = residuals(
        result.x
    )

    rmse = float(
        np.sqrt(
            np.mean(
                residual**2
            )
        )
    )

    return (
        float(xc),
        float(yc),
        float(r_aux),
        rmse
    )


# ============================================================
# PROCESAMIENTO DE UNA IMAGEN
# ============================================================

def process_one(path, roi):
    image = read_edf(path)

    ridge_points = extract_ring_ridge(
        image,
        roi=roi
    )

    xc, yc, r_aux, rmse = robust_circle_fit(
        ridge_points
    )

    return {
        "path": str(path),
        "filename": Path(path).name,
        "image": image,
        "ridge_points": ridge_points,
        "xc": xc,
        "yc": yc,

        # Solo diagnóstico geométrico.
        "r_aux": r_aux,

        "fit_rmse": rmse,
        "n_ridge_points": len(ridge_points),

        "status": "OK",
        "error": "",
    }


# ============================================================
# SELECCIÓN ALEATORIA
# ============================================================

def choose_random_edfs(root, n, seed):
    root = Path(root)

    # Solo EDF cuyo directorio padre tenga el formato:
    # dXXXX_N_N
    files = sorted(
        p for p in root.rglob("*.edf")
        if (
            p.is_file()
            and FOLDER_REGEX.fullmatch(p.parent.name)
        )
    )

    if not files:
        raise RuntimeError(
            f"No se encontraron EDF dentro de carpetas "
            f"que cumplan FOLDER_REGEX en {root}"
        )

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

    selected = [
        files[i]
        for i in indices
    ]

    return selected, len(files)


# ============================================================
# ESTADÍSTICA ROBUSTA
# ============================================================

def robust_z(values):
    """
    Z-score basado en mediana y MAD.

    z_robusto = 0.6745 * (x - mediana) / MAD
    """
    values = np.asarray(
        values,
        dtype=float
    )

    median = np.median(values)

    mad = np.median(
        np.abs(
            values - median
        )
    )

    if mad < 1e-12:
        return np.zeros_like(
            values
        )

    return (
        0.67448975 *
        (values - median) /
        mad
    )


def classify_centers(results):
    """
    Marca como sospechosas estimaciones con:

    1) RMSE circular demasiado alto.
    2) xc o yc muy alejados robustamente del conjunto.

    Después calcula el centro final como mediana
    de las estimaciones aceptadas.
    """
    ok = [
        r for r in results
        if r["status"] == "OK"
    ]

    if not ok:
        raise RuntimeError(
            "No hay ninguna imagen procesada correctamente."
        )

    xc_values = np.array(
        [r["xc"] for r in ok]
    )

    yc_values = np.array(
        [r["yc"] for r in ok]
    )

    zx = robust_z(
        xc_values
    )

    zy = robust_z(
        yc_values
    )

    for r, z_x, z_y in zip(
        ok,
        zx,
        zy
    ):
        r["z_xc"] = float(z_x)
        r["z_yc"] = float(z_y)

        bad_rmse = (
            r["fit_rmse"] > RMSE_MAX
        )

        bad_center = (
            abs(z_x) > ROBUST_Z_MAX
            or
            abs(z_y) > ROBUST_Z_MAX
        )

        r["accepted"] = not (
            bad_rmse or bad_center
        )

    accepted = [
        r for r in ok
        if r["accepted"]
    ]

    # Si los filtros fueran demasiado estrictos,
    # preferimos devolver la mediana de todos antes
    # que quedarnos sin centro.
    if len(accepted) == 0:
        accepted = ok

        for r in accepted:
            r["accepted"] = True

    xc_robust = float(
        np.median(
            [r["xc"] for r in accepted]
        )
    )

    yc_robust = float(
        np.median(
            [r["yc"] for r in accepted]
        )
    )

    return (
        xc_robust,
        yc_robust,
        accepted
    )


# ============================================================
# PLOTS
# ============================================================

def draw_auxiliary_circle(
    ax,
    xc,
    yc,
    r,
    limits
):
    """
    Circunferencia usada para estimar el centro.
    Solo se dibuja como diagnóstico.
    """
    xmin, xmax, ymin, ymax = limits

    theta = np.linspace(
        0,
        2*np.pi,
        3000
    )

    x = (
        xc +
        r*np.cos(theta)
    )

    y = (
        yc +
        r*np.sin(theta)
    )

    visible = (
        (x >= xmin) &
        (x <= xmax) &
        (y >= ymin) &
        (y <= ymax)
    )

    # NaN rompe los segmentos invisibles.
    x_plot = np.where(
        visible,
        x,
        np.nan
    )

    y_plot = np.where(
        visible,
        y,
        np.nan
    )

    ax.plot(
        x_plot,
        y_plot,
        linestyle="--",
        linewidth=1.2,
        alpha=0.8
    )


def show_mosaic(
    results,
    robust_center
):
    """
    Muestra cada imagen con:

    x -> centro estimado individual.
    + -> centro robusto global.

    La circunferencia discontinua es SOLO la utilizada
    para calcular el centro individual.
    """
    results = results[:15]
    n = len(results)

    ncols = min(
        GRID_NCOLS,
        max(1, n)
    )

    nrows = math.ceil(
        n / ncols
    )

    fig, axes = plt.subplots(
        nrows,
        ncols,
        figsize=(
            5.8*ncols,
            5.0*nrows
        ),
        squeeze=False,
    )

    # Misma ventana en todas las imágenes.
    xmin, xmax = 0, 680
    ymin, ymax = 2140, 2740

    xc_global, yc_global = robust_center

    for ax, result in zip(
        axes.ravel(),
        results
    ):
        if result["status"] != "OK":

            ax.axis("off")

            ax.text(
                0.5,
                0.5,
                (
                    f"{result['filename']}\n\n"
                    f"ERROR\n"
                    f"{result['error']}"
                ),
                ha="center",
                va="center",
                transform=ax.transAxes,
                wrap=True,
            )

            continue

        image = result["image"]

        display = image[
            ymin:ymax,
            xmin:xmax
        ]

        vmin = np.percentile(
            display,
            1
        )

        vmax = np.percentile(
            display,
            99.5
        )

        ax.imshow(
            image,
            cmap="inferno",
            origin="upper",
            vmin=vmin,
            vmax=vmax,
        )

        # Circunferencia auxiliar del ajuste individual.
        draw_auxiliary_circle(
            ax,
            result["xc"],
            result["yc"],
            result["r_aux"],
            (
                xmin,
                xmax,
                ymin,
                ymax
            )
        )

        # Centro estimado en ESA imagen.
        ax.plot(
            result["xc"],
            result["yc"],
            marker="x",
            markersize=9,
            markeredgewidth=2,
            linestyle="None",
            label="Centro individual"
        )

        # Centro robusto calculado con todas las imágenes.
        ax.plot(
            xc_global,
            yc_global,
            marker="+",
            markersize=11,
            markeredgewidth=2,
            linestyle="None",
            label="Centro robusto"
        )

        state = (
            "ACEPTADA"
            if result.get(
                "accepted",
                False
            )
            else
            "SOSPECHOSA"
        )

        ax.set_title(
            (
                f"{result['filename']}\n"
                f"centro=({result['xc']:.2f}, "
                f"{result['yc']:.2f})  "
                f"RMSE={result['fit_rmse']:.2f} px\n"
                f"{state}"
            ),
            fontsize=9,
        )

        ax.set_xlim(
            xmin,
            xmax
        )

        ax.set_ylim(
            ymax,
            ymin
        )

        ax.set_xlabel(
            "x [px]"
        )

        ax.set_ylabel(
            "y [px]"
        )

        ax.grid(
            alpha=0.18
        )

    for ax in axes.ravel()[
        len(results):
    ]:
        ax.axis("off")

    # Una sola leyenda para toda la figura.
    handles, labels_text = (
        axes.ravel()[0].get_legend_handles_labels()
    )

    if handles:
        fig.legend(
            handles,
            labels_text,
            loc="upper right"
        )

    fig.suptitle(
        (
            "Estimación del centro en imágenes aleatorias\n"
            f"Centro robusto final = "
            f"({xc_global:.2f}, {yc_global:.2f})"
        ),
        fontsize=14
    )

    plt.tight_layout()
    plt.show()


def show_center_comparison(
    results,
    robust_center
):
    """
    Compara únicamente xc e yc.
    """

    ok = [
        r for r in results
        if r["status"] == "OK"
    ]

    if not ok:
        return

    ids = np.arange(
        1,
        len(ok) + 1
    )

    xc = np.array(
        [r["xc"] for r in ok]
    )

    yc = np.array(
        [r["yc"] for r in ok]
    )

    accepted = np.array(
        [
            r.get(
                "accepted",
                False
            )
            for r in ok
        ]
    )

    xc_global, yc_global = robust_center

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(16, 5)
    )

    # ========================================================
    # x_c
    # ========================================================

    axes[0].plot(
        ids,
        xc,
        "o-"
    )

    axes[0].axhline(
        xc_global,
        linestyle="--",
        label=(
            f"centro robusto = "
            f"{xc_global:.2f}"
        )
    )

    axes[0].set_title(
        "Coordenada x del centro"
    )

    axes[0].set_xlabel(
        "Imagen"
    )

    axes[0].set_ylabel(
        "x_c [px]"
    )

    axes[0].legend()

    # ========================================================
    # y_c
    # ========================================================

    axes[1].plot(
        ids,
        yc,
        "o-"
    )

    axes[1].axhline(
        yc_global,
        linestyle="--",
        label=(
            f"centro robusto = "
            f"{yc_global:.2f}"
        )
    )

    axes[1].set_title(
        "Coordenada y del centro"
    )

    axes[1].set_xlabel(
        "Imagen"
    )

    axes[1].set_ylabel(
        "y_c [px]"
    )

    axes[1].legend()

    # ========================================================
    # Nube de centros
    # ========================================================

    # Centros aceptados
    axes[2].scatter(
        xc[accepted],
        yc[accepted],
        s=30,
        alpha=0.6,
        label="Aceptadas",
        zorder=2
    )

    # Centros sospechosos
    if np.any(~accepted):
        axes[2].scatter(
            xc[~accepted],
            yc[~accepted],
            s=50,
            marker="x",
            label="Sospechosas",
            zorder=3
        )

    # Centro robusto:
    # rojo, grande y dibujado por encima de todo
    axes[2].plot(
        xc_global,
        yc_global,
        marker="+",
        markersize=20,
        markeredgewidth=3,
        color="red",
        linestyle="None",
        zorder=10,
        label="Centro robusto"
    )

    axes[2].set_title(
        "Dispersión de centros estimados"
    )

    axes[2].set_xlabel(
        "x_c [px]"
    )

    axes[2].set_ylabel(
        "y_c [px]"
    )

    axes[2].legend()

    # ========================================================
    # Grid en las tres gráficas
    # ========================================================

    for ax in axes:
        ax.grid(
            alpha=0.25
        )

    # ========================================================
    # Título general
    # ========================================================

    fig.suptitle(
        (
            "Consistencia del centro geométrico\n"
            f"Centro robusto = "
            f"({xc_global:.3f}, {yc_global:.3f})"
        ),
        fontsize=14
    )

    plt.tight_layout()

    plt.show()


# ============================================================
# RESUMEN EN TERMINAL
# ============================================================

def print_summary(
    results,
    total_found,
    seed,
    robust_center,
    accepted
):
    ok = [
        r for r in results
        if r["status"] == "OK"
    ]

    failed = [
        r for r in results
        if r["status"] != "OK"
    ]

    xc_global, yc_global = robust_center

    print(
        "\n" +
        "="*78
    )

    print(
        "RESUMEN DEL CENTRO"
    )

    print(
        "="*78
    )

    print(
        f"EDF disponibles:        {total_found}"
    )

    print(
        f"Imágenes seleccionadas: {len(results)}"
    )

    print(
        f"Semilla aleatoria:      {seed}"
    )

    print(
        f"Procesadas OK:          {len(ok)}"
    )

    print(
        f"Aceptadas para centro:  {len(accepted)}"
    )

    print(
        f"Errores:                {len(failed)}"
    )

    if ok:

        print(
            "\nResultados por imagen:"
        )

        print(
            f"{'#':>3}  "
            f"{'xc':>10}  "
            f"{'yc':>10}  "
            f"{'RMSE':>8}  "
            f"{'Npts':>6}  "
            f"{'estado':>11}  "
            "archivo"
        )

        for i, r in enumerate(
            ok,
            start=1
        ):

            state = (
                "ACEPTADA"
                if r.get(
                    "accepted",
                    False
                )
                else
                "SOSPECHOSA"
            )

            print(
                f"{i:3d}  "
                f"{r['xc']:10.3f}  "
                f"{r['yc']:10.3f}  "
                f"{r['fit_rmse']:8.3f}  "
                f"{r['n_ridge_points']:6d}  "
                f"{state:>11}  "
                f"{r['filename']}"
            )

        accepted_x = np.array(
            [
                r["xc"]
                for r in accepted
            ]
        )

        accepted_y = np.array(
            [
                r["yc"]
                for r in accepted
            ]
        )

        print(
            "\nDispersión de las estimaciones ACEPTADAS:"
        )

        print(
            f"x_c: media={accepted_x.mean():.3f}, "
            f"std={accepted_x.std():.3f}, "
            f"mediana={np.median(accepted_x):.3f}, "
            f"min={accepted_x.min():.3f}, "
            f"max={accepted_x.max():.3f}"
        )

        print(
            f"y_c: media={accepted_y.mean():.3f}, "
            f"std={accepted_y.std():.3f}, "
            f"mediana={np.median(accepted_y):.3f}, "
            f"min={accepted_y.min():.3f}, "
            f"max={accepted_y.max():.3f}"
        )

        print(
            "\n" +
            "-"*78
        )

        print(
            "CENTRO ROBUSTO FINAL"
        )

        print(
            f"x_c = {xc_global:.4f} px"
        )

        print(
            f"y_c = {yc_global:.4f} px"
        )

        print(
            f"Centro = ({xc_global:.4f}, "
            f"{yc_global:.4f})"
        )

        print(
            "-"*78
        )

    if failed:

        print(
            "\nErrores:"
        )

        for r in failed:
            print(
                f"- {r['filename']}: "
                f"{r['error']}"
            )


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Estima un centro geométrico robusto "
            "usando N EDF aleatorios."
        )
    )

    parser.add_argument(
        "-n",
        "--n-images",
        type=int,
        default=100,
        help=(
            "Número de imágenes aleatorias "
            "(default: 100)."
        ),
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=DEFAULT_ROOT,
        help=(
            "Carpeta raíz con los EDF."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help=(
            "Semilla aleatoria. "
            "La misma semilla selecciona "
            "las mismas imágenes."
        ),
    )

    args = parser.parse_args()

    if args.n_images <= 0:
        raise ValueError(
            "n-images debe ser mayor que 0."
        )

    paths, total_found = choose_random_edfs(
        args.root,
        args.n_images,
        args.seed
    )

    print(
        f"\nEncontrados {total_found} EDF."
    )

    print(
        f"Seleccionando {len(paths)} al azar "
        f"(seed={args.seed}).\n"
    )

    results = []

    for i, path in enumerate(
        paths,
        start=1
    ):

        print(
            f"[{i:02d}/{len(paths):02d}] "
            f"{path.name}"
        )

        try:

            result = process_one(
                path,
                roi=DEFAULT_ROI
            )

            print(
                "    "
                f"centro=("
                f"{result['xc']:.2f}, "
                f"{result['yc']:.2f})  "
                f"RMSE="
                f"{result['fit_rmse']:.2f}"
            )

        except Exception as exc:

            result = {
                "path": str(path),
                "filename": path.name,
                "status": "ERROR",
                "error": str(exc),
            }

            print(
                f"    ERROR: {exc}"
            )

        results.append(
            result
        )

    robust_x, robust_y, accepted = classify_centers(
        results
    )

    robust_center = (
        robust_x,
        robust_y
    )

    print_summary(
        results,
        total_found,
        args.seed,
        robust_center,
        accepted
    )

    # IMPORTANTE:
    # No se guarda absolutamente nada.
    # Solo se muestran los gráficos.

    show_mosaic(
        results,
        robust_center
    )

    show_center_comparison(
        results,
        robust_center
    )


if __name__ == "__main__":
    main()
