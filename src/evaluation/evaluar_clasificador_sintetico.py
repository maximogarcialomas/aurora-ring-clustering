#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluación externa del clasificador GIWAXS.

Evalúa:
    1. Presencia.
    2. Distribución condicionada a presencia correcta.
    3. Orientación condicionada a las etapas anteriores.

No se heredan errores entre etapas.

También permite comparar los tres experimentos
emparejados mediante base_case_id.

Salidas:
    comparacion_detallada.csv
    metricas_resumen.csv
    metricas_por_clase.csv
    matrices_confusion.csv
    flujo_etapas.csv
    resumen.txt
    matrices_confusion/*.png
"""

from __future__ import annotations

import argparse

from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    precision_recall_fscore_support,
)


# ==============================================================
# 1. CONFIGURACIÓN
# ==============================================================

RAW_DIR = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW"
)

DATASET_DIR = (
    RAW_DIR / "sinteticas_clasificador"
)

STAGES = (
    "presencia",
    "distribucion",
    "orientacion",
)

PHYSICAL_LABELS = {

    "presencia": [
        "no_detectado",
        "detectado",
    ],

    "distribucion": [
        "isotropica",
        "anisotropica",
    ],

    "orientacion": [
        "meridional",
        "inclinada",
        "ecuatorial",
        "mixta",
    ],
}

SPECIAL_LABELS = [
    "indeterminada",
    "indeterminado",
    "no_evaluada",
    "no_aplica",
    "sin_resultado",
]

LEVELS = (
    "01_facil",
    "02_intermedio",
    "03_dificil",
)


# ==============================================================
# 2. ARGUMENTOS
# ==============================================================

def parse_args() -> argparse.Namespace:

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(

        "--ground-truth",

        type=Path,

        default=(
            DATASET_DIR / "ground_truth.csv"
        ),
    )

    parser.add_argument(

        "--predictions",

        type=Path,

        default=(
            DATASET_DIR
            / "resultados_clasificador"
            / "clasificacion_familias_radiales.csv"
        ),
    )

    parser.add_argument(

        "--output-dir",

        type=Path,

        default=(
            DATASET_DIR / "evaluacion"
        ),
    )

    parser.add_argument(

        "--figuras-por-familia",

        action="store_true",
    )

    parser.add_argument(

        "--comparar-tres-niveles",

        type=Path,

        default=None,

        help=(
            "Carpeta raíz que contiene los tres "
            "experimentos y sus evaluaciones."
        ),
    )

    return parser.parse_args()


# ==============================================================
# 3. FUNCIONES AUXILIARES
# ==============================================================

def label(value: object) -> str:

    if pd.isna(value):

        return "sin_resultado"

    value = str(value).strip()

    return (
        value
        if value
        else "sin_resultado"
    )


def parse_single_angle(
    value: object,
) -> float:

    if pd.isna(value):

        return float("nan")

    parts = [
        v.strip()
        for v in str(value).split(";")
        if v.strip()
    ]

    if len(parts) != 1:

        return float("nan")

    try:

        return float(parts[0])

    except ValueError:

        return float("nan")


# ==============================================================
# 4. CARGA Y COMPROBACIÓN DE LOS CSV
# ==============================================================

def read_input(
    gt_path: Path,
    pred_path: Path,
) -> tuple[
    pd.DataFrame,
    list[str],
    list[str],
    list[str],
]:

    truth = pd.read_csv(gt_path)

    pred = pd.read_csv(pred_path)

    for name, frame in [
        ("ground truth", truth),
        ("predicciones", pred),
    ]:

        if (
            "archivo" not in frame
            or frame["archivo"].isna().any()
            or frame["archivo"].duplicated().any()
        ):

            raise ValueError(
                f"Columna archivo incorrecta en {name}"
            )

    families = [
        f"A{i}"
        for i in range(1, 6)
    ]

    for family in families:

        for stage in STAGES:

            true_col = (
                f"{family}_{stage}_true"
            )

            pred_col = (
                f"{family}_{stage}"
            )

            if true_col not in truth:

                raise ValueError(
                    f"Falta {true_col} en ground truth"
                )

            if pred_col not in pred:

                raise ValueError(
                    f"Falta {pred_col} en predicciones"
                )

    missing = sorted(
        set(truth["archivo"])
        - set(pred["archivo"])
    )

    extra = sorted(
        set(pred["archivo"])
        - set(truth["archivo"])
    )

    if extra:

        raise ValueError(
            "Predicciones ajenas al ground truth: "
            f"{extra[:5]}"
        )

    combined = truth.merge(

        pred,

        on="archivo",

        how="left",

        validate="one_to_one",

        indicator=True,
    )

    return (
        combined,
        families,
        missing,
        extra,
    )


# ==============================================================
# 5. COMPARACIÓN DETALLADA
# ==============================================================

def detail_frame(
    combined: pd.DataFrame,
    families: list[str],
) -> pd.DataFrame:

    records = []

    for _, data in combined.iterrows():

        for family in families:

            row = {

                "archivo": data["archivo"],

                "familia": family,

                "base_case_id": data.get(
                    "base_case_id",
                    "",
                ),

                "nivel": data.get(
                    "nivel",
                    "",
                ),

                "clasificacion_disponible": (
                    data["_merge"] == "both"
                ),

                "amplitud_real": data.get(
                    f"{family}_amplitud_true",
                    np.nan,
                ),

                "sigma_r_real_px": data.get(
                    f"{family}_sigma_r_true_px",
                    np.nan,
                ),

                "sigma_angular_real_deg": data.get(
                    f"{family}_sigma_angular_true_deg",
                    np.nan,
                ),

                "background_level": data.get(
                    "background_level",
                    np.nan,
                ),

                "noise_type": data.get(
                    "noise_type",
                    "",
                ),

                "noise_sigma": data.get(
                    "noise_sigma",
                    np.nan,
                ),

                "poisson_gain": data.get(
                    "poisson_gain",
                    np.nan,
                ),

                "r_centro_real_px": data.get(
                    f"{family}_r_center_true",
                    np.nan,
                ),

                "r_pico_predicho_px": data.get(
                    f"{family}_r_pico_px",
                    np.nan,
                ),

                "angulo_real_deg": parse_single_angle(
                    data.get(
                        f"{family}_angulos_true_deg"
                    )
                ),

                "angulo_predicho_deg": pd.to_numeric(
                    data.get(
                        f"{family}_angulo_principal_deg",
                        np.nan,
                    ),
                    errors="coerce",
                ),
            }

            # --------------------------------------------------
            # 5.1. Comparar etiquetas
            # --------------------------------------------------

            for stage in STAGES:

                true = label(
                    data[f"{family}_{stage}_true"]
                )

                predicted = label(
                    data[f"{family}_{stage}"]
                )

                row[f"{stage}_real"] = true

                row[f"{stage}_predicha"] = predicted

                row[f"{stage}_correcta"] = (
                    true == predicted
                )

            # --------------------------------------------------
            # 5.2. Evaluación condicional
            # --------------------------------------------------

            # Distribución:
            # solo anillos realmente presentes
            # que fueron detectados.

            row["distribucion_evaluable"] = (

                row["presencia_real"] == "detectado"

                and row["presencia_predicha"] == "detectado"
            )

            # Orientación:
            # solo anisotrópicos que superaron
            # correctamente presencia y distribución.

            row["orientacion_evaluable"] = (

                row["distribucion_evaluable"]

                and row["distribucion_real"]
                == "anisotropica"

                and row["distribucion_predicha"]
                == "anisotropica"
            )

            # --------------------------------------------------
            # 5.3. Error angular
            # --------------------------------------------------

            row["error_angular_deg"] = np.nan

            if (

                row["orientacion_evaluable"]

                and np.isfinite(
                    row["angulo_real_deg"]
                )

                and np.isfinite(
                    row["angulo_predicho_deg"]
                )
            ):

                row["error_angular_deg"] = (

                    row["angulo_predicho_deg"]

                    - row["angulo_real_deg"]
                )

            row["error_angular_absoluto_deg"] = abs(
                row["error_angular_deg"]
            )

            # --------------------------------------------------
            # 5.4. Error radial
            # --------------------------------------------------

            row["error_radial_px"] = np.nan

            if (

                row["presencia_real"] == "detectado"

                and row["presencia_predicha"] == "detectado"

                and pd.notna(
                    row["r_centro_real_px"]
                )

                and pd.notna(
                    row["r_pico_predicho_px"]
                )
            ):

                row["error_radial_px"] = (

                    row["r_pico_predicho_px"]

                    - row["r_centro_real_px"]
                )

            records.append(row)

    return pd.DataFrame(records)


# ==============================================================
# 6. MÁSCARAS DE EVALUACIÓN
# ==============================================================

def masks(
    detail: pd.DataFrame,
):

    return (

        (
            "presencia",
            "completa",
            pd.Series(
                True,
                index=detail.index,
            ),
        ),

        (
            "distribucion",
            "condicional",
            detail["distribucion_evaluable"],
        ),

        (
            "orientacion",
            "condicional",
            detail["orientacion_evaluable"],
        ),
    )


# ==============================================================
# 7. MATRICES DE CONFUSIÓN
# ==============================================================

def draw_confusion(
    cm: np.ndarray,
    labels: list[str],
    title: str,
    output: Path,
) -> None:

    side = max(
        5,
        1.05 * len(labels),
    )

    fig, ax = plt.subplots(
        figsize=(side + 1, side)
    )

    im = ax.imshow(
        cm,
        cmap="Blues",
    )

    ax.set_xticks(
        range(len(labels)),
        labels,
        rotation=35,
        ha="right",
    )

    ax.set_yticks(
        range(len(labels)),
        labels,
    )

    ax.set_xlabel(
        "Clasificador"
    )

    ax.set_ylabel(
        "Ground truth"
    )

    ax.set_title(title)

    for i in range(len(labels)):

        for j in range(len(labels)):

            ax.text(

                j,
                i,

                str(cm[i, j]),

                ha="center",

                va="center",

                color=(
                    "white"
                    if cm[i, j] > cm.max() / 2
                    else "black"
                ),
            )

    fig.colorbar(
        im,
        ax=ax,
        shrink=0.8,
    )

    fig.tight_layout()

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(
        output,
        dpi=150,
    )

    plt.close(fig)


# ==============================================================
# 8. CÁLCULO DE MÉTRICAS
# ==============================================================

def compute_metrics(
    detail: pd.DataFrame,
    families: list[str],
    output: Path,
    per_family: bool,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
]:

    rows = []

    classes = []

    confusion = []

    for stage, subset_name, mask in masks(detail):

        for family in ["GLOBAL", *families]:

            df = detail.loc[mask]

            if family != "GLOBAL":

                df = df.loc[
                    df["familia"] == family
                ]

            common = {

                "ambito": (
                    "global"
                    if family == "GLOBAL"
                    else "familia"
                ),

                "familia": family,

                "etapa": stage,

                "subconjunto": subset_name,
            }

            n = len(df)

            # --------------------------------------------------
            # 8.1. Subconjuntos vacíos
            # --------------------------------------------------

            if n == 0:

                rows.append({

                    **common,

                    "n_casos": 0,

                    "aciertos": 0,

                    "accuracy": np.nan,

                    "balanced_accuracy": np.nan,

                    "precision_macro": np.nan,

                    "recall_macro": np.nan,

                    "f1_macro": np.nan,

                    "f1_weighted": np.nan,
                })

                continue

            # --------------------------------------------------
            # 8.2. Etiquetas
            # --------------------------------------------------

            yt = df[
                f"{stage}_real"
            ].to_numpy(dtype=str)

            yp = df[
                f"{stage}_predicha"
            ].to_numpy(dtype=str)

            observed = (
                set(yt) | set(yp)
            )

            labels = [

                x

                for x in (
                    *PHYSICAL_LABELS[stage],
                    *SPECIAL_LABELS,
                )

                if x in observed
            ]

            labels += sorted(
                observed - set(labels)
            )

            cm = confusion_matrix(

                yt,

                yp,

                labels=labels,
            )

            # --------------------------------------------------
            # 8.3. Precision, recall y F1
            # --------------------------------------------------

            # Solo promediamos las clases físicas
            # presentes en el ground truth.
            #
            # Una predicción indeterminada sigue
            # penalizando el recall correspondiente.

            physical = [

                x
                for x in PHYSICAL_LABELS[stage]

                if x in set(yt)
            ]

            p, r, f, s = (
                precision_recall_fscore_support(

                    yt,

                    yp,

                    labels=physical,

                    zero_division=0,
                )
            )

            n_ok = int(
                (yt == yp).sum()
            )

            rows.append({

                **common,

                "n_casos": n,

                "aciertos": n_ok,

                "accuracy": float(
                    (yt == yp).mean()
                ),

                "balanced_accuracy": float(
                    np.mean(r)
                ),

                "precision_macro": float(
                    np.mean(p)
                ),

                "recall_macro": float(
                    np.mean(r)
                ),

                "f1_macro": float(
                    np.mean(f)
                ),

                "f1_weighted": float(
                    np.average(
                        f,
                        weights=s,
                    )
                ),
            })

            # --------------------------------------------------
            # 8.4. Métricas por clase
            # --------------------------------------------------

            for cls, cp, cr, cf, cs in zip(
                physical,
                p,
                r,
                f,
                s,
            ):

                classes.append({

                    **common,

                    "etiqueta": cls,

                    "soporte_real": int(cs),

                    "precision": cp,

                    "recall": cr,

                    "f1": cf,
                })

            # --------------------------------------------------
            # 8.5. Recuentos de confusión
            # --------------------------------------------------

            for i, tr in enumerate(labels):

                for j, pr in enumerate(labels):

                    confusion.append({

                        **common,

                        "etiqueta_real": tr,

                        "etiqueta_predicha": pr,

                        "n_casos": int(
                            cm[i, j]
                        ),
                    })

            # --------------------------------------------------
            # 8.6. Gráficas
            # --------------------------------------------------

            if (
                family == "GLOBAL"
                or per_family
            ):

                if family == "GLOBAL":

                    filename = (
                        f"{stage}_{subset_name}"
                    )

                else:

                    filename = (
                        f"{family}_"
                        f"{stage}_{subset_name}"
                    )

                draw_confusion(

                    cm,

                    labels,

                    (
                        f"{family}: {stage} "
                        f"({subset_name}), n={n}"
                    ),

                    output
                    / "matrices_confusion"
                    / f"{filename}.png",
                )

    return (

        pd.DataFrame(rows),

        pd.DataFrame(classes),

        pd.DataFrame(confusion),
    )


# ==============================================================
# 9. FLUJO COMPLETO DEL CLASIFICADOR
# ==============================================================

def flow_table(
    detail: pd.DataFrame,
) -> pd.DataFrame:

    rows = []

    families = [
        "GLOBAL",
        *sorted(detail["familia"].unique()),
    ]

    for family in families:

        if family == "GLOBAL":

            df = detail

        else:

            df = detail[
                detail["familia"] == family
            ]

        present = (
            df["presencia_real"] == "detectado"
        )

        anis = (
            present
            & (
                df["distribucion_real"]
                == "anisotropica"
            )
        )

        # Resultado correcto de extremo a extremo.

        orientation_completed = (

            anis

            & df["presencia_correcta"]

            & df["distribucion_correcta"]

            & df["orientacion_correcta"]
        )

        rows.append({

            "familia": family,

            "n_total": len(df),

            "n_presentes_reales": int(
                present.sum()
            ),

            "n_presentes_detectados": int(
                (
                    present
                    & (
                        df["presencia_predicha"]
                        == "detectado"
                    )
                ).sum()
            ),

            "n_distribucion_evaluables": int(
                df["distribucion_evaluable"].sum()
            ),

            "n_distribucion_correcta_condicional": int(
                (
                    df["distribucion_evaluable"]
                    & df["distribucion_correcta"]
                ).sum()
            ),

            "n_anisotropicos_reales": int(
                anis.sum()
            ),

            "n_orientacion_evaluables": int(
                df["orientacion_evaluable"].sum()
            ),

            "n_orientacion_correcta_condicional": int(
                (
                    df["orientacion_evaluable"]
                    & df["orientacion_correcta"]
                ).sum()
            ),

            "n_orientacion_correcta_extremo_a_extremo": int(
                orientation_completed.sum()
            ),

            "tasa_final_orientacion": (
                float(
                    orientation_completed.sum()
                    / anis.sum()
                )
                if anis.any()
                else np.nan
            ),
        })

    return pd.DataFrame(rows)


# ==============================================================
# 10. EVALUACIÓN DE UN EXPERIMENTO
# ==============================================================

def evaluate(
    args: argparse.Namespace,
) -> None:

    for filename in (
        args.ground_truth,
        args.predictions,
    ):

        if not filename.is_file():

            raise FileNotFoundError(
                filename
            )

    combined, families, missing, _ = read_input(

        args.ground_truth,

        args.predictions,
    )

    detail = detail_frame(

        combined,

        families,
    )

    out = args.output_dir

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ----------------------------------------------------------
    # 10.1. Limpiar figuras anteriores
    # ----------------------------------------------------------

    figures = out / "matrices_confusion"

    if figures.exists():

        for f in figures.glob("*.png"):

            f.unlink()

    # ----------------------------------------------------------
    # 10.2. Calcular métricas
    # ----------------------------------------------------------

    summary, per_class, cm = compute_metrics(

        detail,

        families,

        out,

        args.figuras_por_familia,
    )

    flow = flow_table(
        detail
    )

    # ----------------------------------------------------------
    # 10.3. Guardar resultados
    # ----------------------------------------------------------

    detail.to_csv(

        out / "comparacion_detallada.csv",

        index=False,

        encoding="utf-8-sig",
    )

    summary.to_csv(

        out / "metricas_resumen.csv",

        index=False,

        encoding="utf-8-sig",
    )

    per_class.to_csv(

        out / "metricas_por_clase.csv",

        index=False,

        encoding="utf-8-sig",
    )

    cm.to_csv(

        out / "matrices_confusion.csv",

        index=False,

        encoding="utf-8-sig",
    )

    flow.to_csv(

        out / "flujo_etapas.csv",

        index=False,

        encoding="utf-8-sig",
    )

    # ----------------------------------------------------------
    # 10.4. Resumen de resultados
    # ----------------------------------------------------------

    global_metrics = summary.loc[
        summary["familia"] == "GLOBAL"
    ]

    lines = [

        f"Imágenes: {detail['archivo'].nunique()}",

        f"Casos imagen-familia: {len(detail)}",

        f"Imágenes sin predicción: {len(missing)}",

        "",

        "MÉTRICAS CONDICIONALES",
    ]

    for _, row in global_metrics.iterrows():

        lines.append(

            f"{row['etapa']}: "

            f"n={row['n_casos']}, "

            f"aciertos={row['aciertos']}, "

            f"accuracy={row['accuracy']:.4f}, "

            f"F1_fisico_macro={row['f1_macro']:.4f}"
        )

    aerr = detail[
        "error_angular_absoluto_deg"
    ].dropna()

    rerr = detail[
        "error_radial_px"
    ].dropna()

    lines.append("")

    if len(aerr):

        lines.append(
            f"MAE angular: {aerr.mean():.4f} grados "
            f"(n={len(aerr)})"
        )

    else:

        lines.append(
            "MAE angular: sin datos"
        )

    if len(rerr):

        lines.append(
            f"MAE radial: {rerr.abs().mean():.4f} px "
            f"(n={len(rerr)})"
        )

    else:

        lines.append(
            "MAE radial: sin datos"
        )

    lines.extend([

        "",

        "Los errores no se heredan entre etapas.",

        "El rendimiento completo está en flujo_etapas.csv.",

        "Ground truth = señal inyectada, "
        "incluso cuando no es observable.",
    ])

    report = (
        "\n".join(lines)
        + "\n"
    )

    (
        out / "resumen.txt"
    ).write_text(

        report,

        encoding="utf-8",
    )

    print(report)

    print(
        f"Salidas: {out}"
    )


# ==============================================================
# 11. COMPARACIÓN DE LOS TRES NIVELES
# ==============================================================

def compare_levels(
    root: Path,
) -> None:

    """
    Compara los mismos casos imagen-familia
    entre los tres experimentos.

    Comprueba también que las etiquetas y geometrías
    verdaderas coincidan entre niveles.
    """

    root = root.resolve()

    all_metrics = []

    joined = None

    expected_keys = None

    base_true = None

    for level in LEVELS:

        folder = (
            root
            / level
            / "evaluacion"
        )

        df = pd.read_csv(
            folder / "comparacion_detallada.csv"
        )

        met = pd.read_csv(
            folder / "metricas_resumen.csv"
        )

        # ------------------------------------------------------
        # 11.1. Identificadores emparejados
        # ------------------------------------------------------

        if (
            df["base_case_id"].isna().any()
            or (df["base_case_id"] == "").any()
        ):

            raise ValueError(
                f"Falta base_case_id en {level}"
            )

        if df.duplicated([
            "base_case_id",
            "familia",
        ]).any():

            raise ValueError(
                f"Casos repetidos en {level}"
            )

        df["clave"] = (

            df["base_case_id"].astype(str)

            + "__"

            + df["familia"].astype(str)
        )

        keys = set(
            df["clave"]
        )

        if expected_keys is None:

            expected_keys = keys

        elif keys != expected_keys:

            raise ValueError(
                f"Casos no emparejados en {level}"
            )

        # ------------------------------------------------------
        # 11.2. Auditar coincidencia del ground truth
        # ------------------------------------------------------

        true_cols = [

            "presencia_real",

            "distribucion_real",

            "orientacion_real",

            "angulo_real_deg",

            "r_centro_real_px",
        ]

        truths = (

            df.set_index("clave")[true_cols]

            .sort_index()
        )

        if base_true is None:

            base_true = truths

        else:

            for field in (

                "presencia_real",

                "distribucion_real",

                "orientacion_real",
            ):

                if not (
                    base_true[field] == truths[field]
                ).all():

                    raise ValueError(
                        f"Ground truth no coincide: "
                        f"{level} / {field}"
                    )

            for field in (

                "angulo_real_deg",

                "r_centro_real_px",
            ):

                if not np.allclose(

                    base_true[field].to_numpy(float),

                    truths[field].to_numpy(float),

                    equal_nan=True,

                    atol=1e-5,
                ):

                    raise ValueError(
                        f"Geometría no emparejada: "
                        f"{level} / {field}"
                    )

        # ------------------------------------------------------
        # 11.3. Métricas globales
        # ------------------------------------------------------

        global_met = met.loc[
            met["familia"] == "GLOBAL"
        ].copy()

        # Añadir rendimiento completo de orientación
        # sin mezclarlo con las métricas condicionales.

        flow = pd.read_csv(
            folder / "flujo_etapas.csv"
        )

        global_flow = flow.loc[
            flow["familia"] == "GLOBAL"
        ].iloc[0]

        final_n = int(
            global_flow["n_anisotropicos_reales"]
        )

        final_ok = int(
            global_flow[
                "n_orientacion_correcta_extremo_a_extremo"
            ]
        )

        final_row = {
            c: np.nan
            for c in global_met.columns
        }

        final_row.update({

            "familia": "GLOBAL",

            "etapa": "orientacion_extremo_a_extremo",

            "subconjunto": "anisotropicos_reales",

            "n_casos": final_n,

            "aciertos": final_ok,

            "accuracy": (
                final_ok / final_n
                if final_n
                else np.nan
            ),
        })

        global_met = pd.concat(

            [
                global_met,
                pd.DataFrame([final_row]),
            ],

            ignore_index=True,
        )

        global_met.insert(
            0,
            "nivel",
            level,
        )

        all_metrics.append(
            global_met
        )

        # ------------------------------------------------------
        # 11.4. Resultados caso por caso
        # ------------------------------------------------------

        cols = [

            "clave",

            "base_case_id",

            "familia",

            "presencia_real",

            "distribucion_real",

            "orientacion_real",

            "presencia_predicha",

            "distribucion_predicha",

            "orientacion_predicha",

            "presencia_correcta",

            "distribucion_evaluable",

            "distribucion_correcta",

            "orientacion_evaluable",

            "orientacion_correcta",
        ]

        if joined is None:

            joined = df[
                cols[:6]
            ].copy()

        wanted = [
            "clave",
            *cols[6:],
        ]

        renamed = df[wanted].rename(

            columns={

                c: f"{level}_{c}"

                for c in wanted

                if c != "clave"
            }
        )

        joined = joined.merge(

            renamed,

            on="clave",

            validate="one_to_one",
        )

    # ----------------------------------------------------------
    # 11.5. Guardar comparación
    # ----------------------------------------------------------

    out = (
        root
        / "comparacion_3_experimentos"
    )

    out.mkdir(
        parents=True,
        exist_ok=True,
    )

    pd.concat(

        all_metrics,

        ignore_index=True,

    ).to_csv(

        out / "metricas_comparadas.csv",

        index=False,
    )

    joined.to_csv(

        out / "trayectorias_emparejadas.csv",

        index=False,

        encoding="utf-8-sig",
    )

    print(
        "Comparación finalizada:",
        out,
    )

    print(
        "Casos imagen-familia emparejados:",
        len(joined),
    )


# ==============================================================
# 12. MAIN
# ==============================================================

def main() -> None:

    args = parse_args()

    if args.comparar_tres_niveles is not None:

        compare_levels(
            args.comparar_tres_niveles
        )

    else:

        evaluate(args)


if __name__ == "__main__":
    main()