#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generación reproducible de 3 niveles de imágenes GIWAXS sintéticas.

Niveles:
    01_facil
    02_intermedio
    03_dificil

Cada nivel contiene:
    - 1000 EDF de 2880 x 960 píxeles
    - ground_truth.csv
    - parametros_generacion.csv
    - auditoria_generacion.csv
    - README_generacion.txt
    - previews/

No elimina ni sobrescribe archivos existentes.

Diseño emparejado:
    Para un mismo base_case_id, los tres niveles conservan:
        - Familias presentes y ausentes.
        - Categorías.
        - Centros radiales.
        - Orientaciones.
        - Fondo.
        - Tipo de ruido.

    Cambian:
        - Contraste.
        - Anchuras radiales y angulares.
        - Intensidad relativa del segundo máximo.
        - Magnitud del ruido.

Ground truth:
    Representa lo que se inyecta matemáticamente.
    No implica que la señal sea necesariamente observable.

La simulación no está calibrada con datos reales del detector.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from fabio.edfimage import EdfImage


# ============================================================
# 1. CONFIGURACIÓN GENERAL
# ============================================================

ROOT = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/"
    "sinteticas_clasificador/validacion_3_niveles"
)

HEIGHT = 2880
WIDTH = 960

XC = 119.0
YC = 2702.0

CHI_MIN = 0.0
CHI_MAX = 88.0

SEED = 42

N_IMAGES = 1000
N_EMPTY = 30

PREVIEWS_DEFAULT = 20


# ============================================================
# 2. FAMILIAS RADIALES
# ============================================================

FAMILIES = {
    "A1": (119.9, 146.5),
    "A2": (251.3, 282.1),
    "A3": (388.7, 421.2),
    "A4": (485.7, 516.8),
    "A5": (574.0, 603.9),
}


# ============================================================
# 3. CATEGORÍAS Y MODELOS DE RUIDO
# ============================================================

CLASSES = (
    "ausente",
    "isotropica",
    "meridional",
    "inclinada",
    "ecuatorial",
    "mixta",
)

NOISE_TYPES = (
    "gaussian",
    "poisson",
    "poisson_gaussian",
)


# ============================================================
# 4. NIVELES DE DIFICULTAD
# ============================================================

LEVELS = {

    # --------------------------------------------------------
    # EXPERIMENTO 1: FÁCIL
    # --------------------------------------------------------

    "01_facil": {
        "contrast": (0.35, 1.20),
        "sigma_g": (1.0, 3.0),
        "gain": (4.0, 8.0),
        "sigma_r": (3.0, 5.0),
        "sigma_a": (3.5, 7.0),
        "sigma_m": (3.0, 5.0),
        "ratio": (0.80, 1.00),
    },

    # --------------------------------------------------------
    # EXPERIMENTO 2: INTERMEDIO
    # --------------------------------------------------------

    "02_intermedio": {
        "contrast": (0.20, 0.60),
        "sigma_g": (4.0, 10.0),
        "gain": (2.0, 4.0),
        "sigma_r": (4.0, 6.5),
        "sigma_a": (5.0, 9.0),
        "sigma_m": (4.0, 6.5),
        "ratio": (0.70, 0.92),
    },

    # --------------------------------------------------------
    # EXPERIMENTO 3: DIFÍCIL
    # --------------------------------------------------------

    "03_dificil": {
        "contrast": (0.10, 0.27),
        "sigma_g": (12.0, 30.0),
        "gain": (0.4, 1.0),
        "sigma_r": (5.5, 8.0),
        "sigma_a": (8.0, 12.0),
        "sigma_m": (6.0, 8.5),
        "ratio": (0.50, 0.80),
    },
}


# ============================================================
# 5. CONSTRUCCIÓN DE CASOS BASE
# ============================================================

def construir_casos_base() -> list[dict]:

    rng = np.random.default_rng(SEED)

    nombres = list(FAMILIES)

    etiquetas = np.empty(
        (N_IMAGES, len(nombres)),
        dtype=object,
    )

    # Reservar exactamente 30 imágenes completamente vacías.

    empty_idx = rng.choice(
        N_IMAGES,
        size=N_EMPTY,
        replace=False,
    )

    etiquetas[empty_idx, :] = "ausente"

    other_idx = np.setdiff1d(
        np.arange(N_IMAGES),
        empty_idx,
    )

    # Cuotas exactas por familia:
    #
    # ausente:    167
    # isotropica: 167
    # meridional: 167
    # inclinada:  167
    # ecuatorial: 166
    # mixta:      166

    quotas = [167, 167, 167, 167, 166, 166]

    for j in range(len(nombres)):

        pool = (
            ["ausente"] * (quotas[0] - N_EMPTY)
            + ["isotropica"] * quotas[1]
            + ["meridional"] * quotas[2]
            + ["inclinada"] * quotas[3]
            + ["ecuatorial"] * quotas[4]
            + ["mixta"] * quotas[5]
        )

        rng.shuffle(pool)

        etiquetas[other_idx, j] = pool

    # Evitar imágenes completamente vacías adicionales.
    # Los intercambios conservan las cuotas por familia.

    for i in other_idx:

        if np.all(etiquetas[i] == "ausente"):

            candidatos = [
                int(k)
                for k in other_idx
                if np.count_nonzero(
                    etiquetas[k] != "ausente"
                ) >= 2
            ]

            j = int(
                rng.integers(len(nombres))
            )

            candidatos = [
                k
                for k in candidatos
                if etiquetas[k, j] != "ausente"
            ]

            if not candidatos:

                raise RuntimeError(
                    "No se pudo equilibrar la matriz de clases."
                )

            k = int(
                rng.choice(candidatos)
            )

            etiquetas[i, j], etiquetas[k, j] = (
                etiquetas[k, j],
                etiquetas[i, j],
            )

    # Reparto equilibrado de los tres tipos de ruido.

    tipos_ruido = np.array(
        (list(NOISE_TYPES) * 334)[:N_IMAGES],
        dtype=object,
    )

    rng.shuffle(tipos_ruido)

    casos = []

    for i in range(N_IMAGES):

        # Fondo log-uniforme.

        fondo = float(
            np.exp(
                rng.uniform(
                    np.log(60.0),
                    np.log(650.0),
                )
            )
        )

        pendiente = float(
            rng.uniform(0.0, 0.08)
        )

        case = {
            "index": i,
            "base_case_id": f"base_{i:04d}",
            "archivo": f"sint_base_{i:04d}.edf",
            "background_level": fondo,
            "background_slope": pendiente,
            "noise_type": str(tipos_ruido[i]),
            "u_sigma_g": float(rng.random()),
            "u_gain": float(rng.random()),
            "families": {},
        }

        for j, name in enumerate(nombres):

            label = str(
                etiquetas[i, j]
            )

            rlo, rhi = FAMILIES[name]

            # Radio verdadero común a los tres niveles.

            r0 = (
                0.5 * (rlo + rhi)
                + float(
                    rng.uniform(-2.0, 2.0)
                )
            )

            # Orientaciones lejos de las fronteras
            # de clasificación de 20 y 68 grados.

            if label == "meridional":

                angles = (
                    float(
                        rng.uniform(8.0, 12.0)
                    ),
                )

            elif label == "inclinada":

                angles = (
                    float(
                        rng.uniform(35.0, 52.0)
                    ),
                )

            elif label == "ecuatorial":

                angles = (
                    float(
                        rng.uniform(78.0, 82.0)
                    ),
                )

            elif label == "mixta":

                angles = (
                    float(
                        rng.uniform(8.0, 12.0)
                    ),
                    float(
                        rng.uniform(78.0, 82.0)
                    ),
                )

            else:

                angles = ()

            # Variables uniformes compartidas.
            # Se transformarán en parámetros diferentes
            # dependiendo del nivel de dificultad.

            case["families"][name] = {

                "label": label,

                "r0": r0,

                "angles": angles,

                "u_contrast": float(
                    rng.random()
                ),

                "u_sigma_r": float(
                    rng.random()
                ),

                "u_sigma_a": float(
                    rng.random()
                ),

                "u_sigma_m": float(
                    rng.random()
                ),

                "u_ratio": float(
                    rng.random()
                ),
            }

        casos.append(case)

    # Auditoría de la construcción.

    assert (
        np.count_nonzero(
            np.all(
                etiquetas == "ausente",
                axis=1,
            )
        )
        == N_EMPTY
    )

    for j in range(len(nombres)):

        assert [
            int(
                np.sum(
                    etiquetas[:, j] == cls
                )
            )
            for cls in CLASSES
        ] == quotas

    return casos


# ============================================================
# 6. PARÁMETROS ESPECÍFICOS DE CADA NIVEL
# ============================================================

def interpolar(
    intervalo: tuple[float, float],
    u: float,
) -> float:

    return float(
        intervalo[0]
        + u * (
            intervalo[1] - intervalo[0]
        )
    )


def definir_parametros(
    caso: dict,
    nivel: str,
) -> dict:

    cfg = LEVELS[nivel]

    ruido = caso["noise_type"]

    sigma_g = interpolar(
        cfg["sigma_g"],
        caso["u_sigma_g"],
    )

    gain = interpolar(
        cfg["gain"],
        caso["u_gain"],
    )

    params = {

        "archivo": caso["archivo"],

        "caso_nombre": caso["base_case_id"],

        "base_case_id": caso["base_case_id"],

        "nivel": nivel,

        "background_level": caso[
            "background_level"
        ],

        "background_radial_slope": caso[
            "background_slope"
        ],

        "noise_type": ruido,

        "noise_sigma": (
            sigma_g
            if ruido != "poisson"
            else 0.0
        ),

        "poisson_gain": (
            gain
            if ruido != "gaussian"
            else np.nan
        ),

        "center_x_true": XC,

        "center_y_true": YC,

        "families": {},
    }

    for name, base in caso["families"].items():

        label = base["label"]

        present = label != "ausente"

        r0 = base["r0"]

        if present:

            contrast = interpolar(
                cfg["contrast"],
                base["u_contrast"],
            )

        else:

            contrast = 0.0

        # Amplitud respecto al fondo local.

        amp = contrast * (
            caso["background_level"]
            + caso["background_slope"] * r0
        )

        if present:

            sigma_r = interpolar(
                cfg["sigma_r"],
                base["u_sigma_r"],
            )

        else:

            sigma_r = np.nan

        if label == "mixta":

            sigma_a = interpolar(
                cfg["sigma_m"],
                base["u_sigma_m"],
            )

            ratio = interpolar(
                cfg["ratio"],
                base["u_ratio"],
            )

        elif label not in (
            "ausente",
            "isotropica",
        ):

            sigma_a = interpolar(
                cfg["sigma_a"],
                base["u_sigma_a"],
            )

            ratio = np.nan

        else:

            sigma_a = np.nan
            ratio = np.nan

        params["families"][name] = {

            "label": label,

            "r0": (
                r0
                if present
                else np.nan
            ),

            "angles": base["angles"],

            "contrast": contrast,

            "amplitude": amp,

            "sigma_r": sigma_r,

            "sigma_a": sigma_a,

            "ratio": ratio,
        }

    return params


# ============================================================
# 7. GEOMETRÍA DEL DETECTOR
# ============================================================

def geometria():

    yy, xx = np.indices(
        (HEIGHT, WIDTH),
        dtype=np.float32,
    )

    dx = xx - XC

    dy = YC - yy

    radius = np.hypot(
        dx,
        dy,
    ).astype(np.float32)

    angle = np.degrees(
        np.arctan2(
            dx,
            dy,
        )
    ).astype(np.float32)

    roi = (
        (angle >= CHI_MIN)
        & (angle < CHI_MAX)
    )

    masks = {}

    for name, (lo, hi) in FAMILIES.items():

        masks[name] = (
            roi
            & (radius >= lo - 50.0)
            & (radius <= hi + 50.0)
        )

    return radius, angle, masks


# ============================================================
# 8. GENERACIÓN DE LA IMAGEN SINTÉTICA
# ============================================================

def imagen_sintetica(
    params: dict,
    radius: np.ndarray,
    angle: np.ndarray,
    masks: dict,
    rng: np.random.Generator,
) -> np.ndarray:

    # Fondo radial.

    fondo = (
        params["background_level"]
        + params["background_radial_slope"]
        * radius
    )

    image = np.asarray(
        fondo,
        dtype=np.float32,
    ).copy()

    # --------------------------------------------------------
    # Añadir anillos de las familias presentes
    # --------------------------------------------------------

    for name, ring in params["families"].items():

        if ring["label"] == "ausente":

            continue

        mask = masks[name]

        rr = radius[mask]

        chi = angle[mask]

        # Perfil radial gaussiano.

        radial = np.exp(
            -0.5
            * (
                (rr - ring["r0"])
                / ring["sigma_r"]
            ) ** 2
        )

        # Perfil angular.

        if ring["label"] == "isotropica":

            angular = np.ones_like(
                chi
            )

        elif ring["label"] == "mixta":

            a, b = ring["angles"]

            sigma = ring["sigma_a"]

            angular = (
                np.exp(
                    -0.5
                    * (
                        (chi - a) / sigma
                    ) ** 2
                )
                +
                ring["ratio"]
                * np.exp(
                    -0.5
                    * (
                        (chi - b) / sigma
                    ) ** 2
                )
            )

        else:

            a = ring["angles"][0]

            angular = np.exp(
                -0.5
                * (
                    (chi - a)
                    / ring["sigma_a"]
                ) ** 2
            )

        # Señal del anillo.

        image[mask] += (
            ring["amplitude"]
            * radial
            * angular
        ).astype(np.float32)

    # --------------------------------------------------------
    # Añadir ruido
    # --------------------------------------------------------

    kind = params["noise_type"]

    # Poisson:
    #
    # Var(I) = E[I] / gain

    if kind in (
        "poisson",
        "poisson_gaussian",
    ):

        image = (
            rng.poisson(
                np.maximum(image, 0.0)
                * params["poisson_gain"]
            )
            / params["poisson_gain"]
        ).astype(np.float32)

    # Gaussiano:
    #
    # N(0, sigma_g^2)

    if kind in (
        "gaussian",
        "poisson_gaussian",
    ):

        image += rng.normal(
            0.0,
            params["noise_sigma"],
            image.shape,
        ).astype(np.float32)

    # Conversión a EDF de intensidades enteras
    # no negativas.

    return np.clip(
        np.rint(image),
        0,
        65535,
    ).astype(np.uint16)


# ============================================================
# 9. ESCRITURA EDF
# ============================================================

def escribir_edf(
    image: np.ndarray,
    params: dict,
    path: Path,
) -> None:

    header = {

        "Synthetic": "True",

        "BaseCaseId": params[
            "base_case_id"
        ],

        "Level": params["nivel"],

        "CenterXTrue": str(XC),

        "CenterYTrue": str(YC),

        "BackgroundLevel": str(
            params["background_level"]
        ),

        "NoiseType": params["noise_type"],

        "GaussianSigma": str(
            params["noise_sigma"]
        ),

        "PoissonGain": str(
            params["poisson_gain"]
        ),

        "Monitor": "400000",

        "exposure": "1.0",
    }

    EdfImage(
        data=image,
        header=header,
    ).write(
        str(path)
    )


# ============================================================
# 10. PREVIEWS
# ============================================================

def guardar_preview(
    image: np.ndarray,
    params: dict,
    path: Path,
) -> None:

    # Misma región de interés para todas las imágenes.

    y0 = int(YC - 680)

    y1 = int(YC + 35)

    x0 = 0

    x1 = min(
        WIDTH,
        int(XC + 680),
    )

    crop = image[
        y0:y1,
        x0:x1,
    ]

    vmin, vmax = np.percentile(
        crop,
        [1.0, 99.8],
    )

    if vmax <= vmin:

        vmax = vmin + 1

    fig, ax = plt.subplots(
        figsize=(8, 8)
    )

    ax.imshow(
        image,
        cmap="inferno",
        vmin=vmin,
        vmax=vmax,
        origin="upper",
    )

    ax.set_xlim(
        x0,
        x1,
    )

    ax.set_ylim(
        y1,
        y0,
    )

    ax.set_title(
        f"{params['base_case_id']}"
        f" — {params['nivel']}"
    )

    ax.set_xlabel(
        "x (px)"
    )

    ax.set_ylabel(
        "y (px)"
    )

    fig.tight_layout()

    fig.savefig(
        path,
        dpi=130,
    )

    plt.close(fig)


# ============================================================
# 11. CONSTRUCCIÓN DEL GROUND TRUTH
# ============================================================

def fila_ground_truth(
    params: dict,
) -> dict:

    row = {
        k: v
        for k, v in params.items()
        if k != "families"
    }

    for name, ring in params["families"].items():

        label = ring["label"]

        if label == "ausente":

            presence = "no_detectado"

            distribution = "no_aplica"

            orientation = "no_aplica"

        elif label == "isotropica":

            presence = "detectado"

            distribution = "isotropica"

            orientation = "no_aplica"

        else:

            presence = "detectado"

            distribution = "anisotropica"

            orientation = label

        row.update({

            f"{name}_tipo_true":
                label,

            f"{name}_presencia_true":
                presence,

            f"{name}_distribucion_true":
                distribution,

            f"{name}_orientacion_true":
                orientation,

            f"{name}_r_center_true":
                ring["r0"],

            f"{name}_amplitud_true":
                ring["amplitude"],

            f"{name}_contraste_nominal":
                ring["contrast"],

            f"{name}_sigma_r_true_px":
                ring["sigma_r"],

            f"{name}_sigma_angular_true_deg":
                ring["sigma_a"],

            f"{name}_angulos_true_deg":
                ";".join(
                    f"{a:.3f}"
                    for a in ring["angles"]
                ),

            f"{name}_ratio_segundo_pico":
                ring["ratio"],
        })

    return row


# ============================================================
# 12. AUDITORÍA DE LA GENERACIÓN
# ============================================================

def auditoria(
    casos: list[dict],
    paths: list[Path],
    nivel: str,
) -> pd.DataFrame:

    rows = []

    # Número de casos por categoría y familia.

    for fam in FAMILIES:

        for cls in CLASSES:

            n = sum(
                case["families"][fam]["label"]
                == cls
                for case in casos
            )

            rows.append({

                "nivel": nivel,

                "familia": fam,

                "categoria": cls,

                "numero_casos": n,
            })

    # Imágenes completamente vacías.

    n_empty = sum(

        all(
            r["label"] == "ausente"
            for r in case["families"].values()
        )

        for case in casos
    )

    rows.append({

        "nivel": nivel,

        "familia": "GLOBAL",

        "categoria": "imagenes_vacias",

        "numero_casos": n_empty,
    })

    # Número de EDF escritos.

    rows.append({

        "nivel": nivel,

        "familia": "GLOBAL",

        "categoria": "EDF_escritos",

        "numero_casos": sum(
            path.is_file()
            for path in paths
        ),
    })

    return pd.DataFrame(rows)


# ============================================================
# 13. PROGRAMA PRINCIPAL
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--nivel",
        choices=LEVELS,
        required=True,
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--max-previews",
        type=int,
        default=PREVIEWS_DEFAULT,
    )

    args = parser.parse_args()

    # --------------------------------------------------------
    # Validación de argumentos
    # --------------------------------------------------------

    if (
        args.max_cases is not None
        and not (
            1 <= args.max_cases <= N_IMAGES
        )
    ):

        parser.error(
            f"--max-cases debe estar entre 1 y {N_IMAGES}."
        )

    if args.max_previews < 0:

        parser.error(
            "--max-previews no puede ser negativo."
        )

    # --------------------------------------------------------
    # Construir los mismos casos base en cada ejecución
    # --------------------------------------------------------

    casos = construir_casos_base()

    if args.max_cases is not None:

        casos = casos[
            :args.max_cases
        ]

    out = (
        args.output_root
        / args.nivel
    )

    edf_dir = out / "edf"

    previews = out / "previews"

    size_gib = (
        len(casos)
        * HEIGHT
        * WIDTH
        * 2
        / (1024 ** 3)
    )

    print(
        f"Nivel: {args.nivel}"
    )

    print(
        f"Imágenes: {len(casos)}"
    )

    print(
        f"EDF estimados: {size_gib:.2f} GiB"
    )

    print(
        f"Destino: {out}"
    )

    print(
        "Previews:",
        min(
            args.max_previews,
            len(casos),
        ),
    )

    print(
        "Configuración:",
        LEVELS[args.nivel],
    )

    if args.dry_run:

        return

    # --------------------------------------------------------
    # Protección frente a sobrescritura
    # --------------------------------------------------------

    if (
        out.exists()
        and any(out.iterdir())
    ):

        parser.error(

            f"La carpeta {out} ya existe "
            "y no está vacía. "

            "Bórrala o renómbrala manualmente "
            "antes de generar este nivel."
        )

    edf_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    previews.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # Geometría calculada una sola vez
    # --------------------------------------------------------

    radius, angle, masks = geometria()

    # Selección uniforme de previews.

    selected = set(

        np.linspace(

            0,

            len(casos) - 1,

            min(
                args.max_previews,
                len(casos),
            ),

            dtype=int,

        ).tolist()
    )

    truth = []

    generated_paths = []

    # --------------------------------------------------------
    # Generación de imágenes
    # --------------------------------------------------------

    for index, caso in enumerate(casos):

        params = definir_parametros(
            caso,
            args.nivel,
        )

        # Misma semilla base para cada imagen
        # en los tres niveles.

        rng = np.random.default_rng(
            SEED * 100_003
            + caso["index"]
        )

        image = imagen_sintetica(
            params,
            radius,
            angle,
            masks,
            rng,
        )

        filename = (
            edf_dir
            / params["archivo"]
        )

        escribir_edf(
            image,
            params,
            filename,
        )

        generated_paths.append(
            filename
        )

        truth.append(
            fila_ground_truth(params)
        )

        # Preview opcional.

        if index in selected:

            guardar_preview(
                image,
                params,
                previews
                / f"{filename.stem}.png",
            )

        # Progreso.

        if (
            (index + 1) % 100 == 0
            or index + 1 == len(casos)
        ):

            print(
                f"Generadas "
                f"{index + 1}/{len(casos)} "
                f"imágenes"
            )

    # --------------------------------------------------------
    # Guardar ground truth
    # --------------------------------------------------------

    data = pd.DataFrame(truth)

    data.to_csv(
        out / "ground_truth.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Guardar parámetros
    # --------------------------------------------------------

    param_columns = [

        c

        for c in data.columns

        if not c.endswith(

            (
                "_presencia_true",
                "_distribucion_true",
                "_orientacion_true",
            )

        )
    ]

    data[param_columns].to_csv(
        out / "parametros_generacion.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Guardar auditoría
    # --------------------------------------------------------

    auditoria(
        casos,
        generated_paths,
        args.nivel,
    ).to_csv(

        out / "auditoria_generacion.csv",

        index=False,
    )

    # --------------------------------------------------------
    # Documentar configuración
    # --------------------------------------------------------

    readme = (

        f"Nivel: {args.nivel}\n"

        f"EDF: {len(casos)}\n"

        f"Seed: {SEED}\n"

        f"Centro: ({XC}, {YC}) px\n"

        f"Ángulos: [{CHI_MIN}, {CHI_MAX}) grados\n"

        f"Configuración: {LEVELS[args.nivel]}\n"

        "\n"

        "Cada base_case_id conserva familias, radios, "
        "orientaciones, fondo y tipo de ruido "
        "en los tres niveles.\n"

        "\n"

        "Las clases ground truth indican señal "
        "inyectada, no detectabilidad.\n"

        "\n"

        "Ruido y fondo sintéticos, "
        "sin calibración experimental real.\n"
    )

    (
        out / "README_generacion.txt"
    ).write_text(
        readme,
        encoding="utf-8",
    )

    print()
    print(
        "Generación completada:"
    )

    print(
        out
    )


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    main()