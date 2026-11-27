# ============================================================
# EVALUACIÓN DE REGION GROWING / MAXIMUMFINDER
# EN 20 IMÁGENES GIWAXS
#
# 4 muestras experimentales x 5 ángulos = 20 imágenes
#
# - Sin máscara de hot pixels
# - ntol fijo = 14
# ============================================================


from collections import defaultdict
import random
import re

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyFAI


# ============================================================
# IMPORTAR PIPELINE
# ============================================================

from deteccion_region_growing_giwaxs import (

    PROJECT_ROOT,
    RAW_DIR,

    ALPHA_I_MAP,

    BASELINE_NTOL,

    find_poni,

    transform_image_to_q_qchi,

    detect_from_q_qchi,

    build_polar_map,

    characterize_region_geometry,

    morphology_hint,

    fit_radial_peak_polar,

    q_qchi_to_chigi_deg,

    get_region_boundary_q_chi,
)


# ============================================================
# 1. CONFIGURACIÓN
# ============================================================

SCRIPT_VERSION = "2.0"

RANDOM_SEED = 42

N_EXPERIMENTAL_FOLDERS = 4

NOISE_TOLERANCE = BASELINE_NTOL


# ============================================================
# 2. CARPETAS EXPERIMENTALES
# ============================================================

FOLDER_REGEX = re.compile(
    r"^d[0-9]{4}_[0-9]{1,3}_[0-9]{1,3}$"
)


# ============================================================
# 3. ÁNGULOS
# ============================================================

ANGLE_CODES = [
    "0000",
    "0001",
    "0002",
    "0003",
    "0004",
]


# ============================================================
# 4. SALIDAS
# ============================================================

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "region_growing_20_images_experimentales"
)

INDIVIDUAL_DIR = (
    OUTPUT_DIR
    / "individual_figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True,
)

INDIVIDUAL_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# ============================================================
# 5. COLORES
# ============================================================

REGION_COLOR = "cyan"

MAXIMUM_COLOR = "lime"


# ============================================================
# 6. UTILIDADES DE NOMBRE
# ============================================================

def get_alpha_code(
    path,
):

    return (
        path
        .stem
        .split("_")[-1]
    )


def get_acquisition_key(
    path,
):

    parts = (
        path
        .stem
        .rsplit(
            "_",
            1,
        )
    )

    if len(parts) != 2:

        raise ValueError(
            f"Nombre EDF inesperado: {path.name}"
        )

    return parts[0]


# ============================================================
# 7. CARPETAS EXPERIMENTALES
# ============================================================

def find_experimental_folders():

    folders = [

        folder

        for folder
        in RAW_DIR.iterdir()

        if (
            folder.is_dir()

            and

            FOLDER_REGEX.fullmatch(
                folder.name
            )
            is not None
        )
    ]

    return sorted(
        folders
    )


# ============================================================
# 8. EDF EXPERIMENTALES
# ============================================================

def find_experimental_edfs(
    experimental_folders,
):

    edfs = []

    for folder in experimental_folders:

        for path in sorted(
            folder.glob(
                "*.edf"
            )
        ):

            code = get_alpha_code(
                path
            )

            if code not in ALPHA_I_MAP:

                continue

            edfs.append(
                path
            )

    return edfs


# ============================================================
# 9. ADQUISICIONES COMPLETAS
# ============================================================

def find_complete_acquisitions(
    experimental_folders,
):

    complete_by_folder = {}

    for folder in experimental_folders:

        groups = defaultdict(
            dict
        )

        for path in sorted(
            folder.glob(
                "*.edf"
            )
        ):

            code = get_alpha_code(
                path
            )

            if code not in ANGLE_CODES:

                continue

            acquisition_key = (
                get_acquisition_key(
                    path
                )
            )

            groups[
                acquisition_key
            ][
                code
            ] = path

        complete_groups = []

        for acquisition_key, files in groups.items():

            has_all_angles = all(
                code in files
                for code in ANGLE_CODES
            )

            if not has_all_angles:

                continue

            complete_groups.append(
                {
                    "acquisition_key":
                        acquisition_key,

                    "files":
                        files,
                }
            )

        if complete_groups:

            complete_by_folder[
                folder
            ] = sorted(
                complete_groups,
                key=lambda x:
                    x[
                        "acquisition_key"
                    ],
            )

    return complete_by_folder


# ============================================================
# 10. SELECCIONAR 4 CARPETAS
# ============================================================

def select_four_complete_folders(
    complete_by_folder,
):

    rng = random.Random(
        RANDOM_SEED
    )

    eligible_folders = sorted(
        complete_by_folder.keys()
    )

    if (
        len(
            eligible_folders
        )
        <
        N_EXPERIMENTAL_FOLDERS
    ):

        raise RuntimeError(
            "No hay suficientes carpetas "
            "con adquisiciones completas."
        )

    selected_folders = rng.sample(
        eligible_folders,
        N_EXPERIMENTAL_FOLDERS,
    )

    selected_folders = sorted(
        selected_folders
    )

    selected_acquisitions = []

    for folder in selected_folders:

        complete_groups = (
            complete_by_folder[
                folder
            ]
        )

        chosen_group = rng.choice(
            complete_groups
        )

        selected_acquisitions.append(
            {
                "folder":
                    folder,

                "acquisition_key":
                    chosen_group[
                        "acquisition_key"
                    ],

                "files":
                    chosen_group[
                        "files"
                    ],
            }
        )

    return selected_acquisitions


# ============================================================
# 11. CARACTERIZAR REGIONES
# ============================================================

def characterize_regions(
    sample_index,
    image_index,
    image_path,
    alpha_i_deg,
    acquisition_key,
    regions,
    raw_q_qchi,
    q_centers,
    qchi_centers,
    q_polar,
    chi_polar,
    intensity_polar,
    coverage_polar,
):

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

            intensity_polar=intensity_polar,

            coverage_polar=coverage_polar,

            q_axis=q_polar,

            chi_axis=chi_polar,

            q_min_region=geometry[
                "q_min"
            ],

            q_max_region=geometry[
                "q_max"
            ],

            q_center_initial=geometry[
                "q_center_raw"
            ],

            chi_min_region=geometry[
                "chi_min"
            ],

            chi_max_region=geometry[
                "chi_max"
            ],

            chi_center_region=geometry[
                "chi_center"
            ],
        )

        records.append(
            {
                "sample_index":
                    sample_index,

                "image_index":
                    image_index,

                "folder":
                    image_path.parent.name,

                "acquisition_key":
                    acquisition_key,

                "image_name":
                    image_path.name,

                "alpha_i_deg":
                    alpha_i_deg,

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

    return records


# ============================================================
# 12. DIBUJAR REGIONES EN q,Qchi
# ============================================================

def draw_regions_q_qchi(
    ax,
    regions,
    q_centers,
    qchi_centers,
    shape,
):

    for region in regions:

        coords = region[
            "coords"
        ]

        region_mask = np.zeros(
            shape,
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
            linewidths=1.0,
            zorder=10,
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
            s=22,
            linewidths=1.2,
            color=MAXIMUM_COLOR,
            zorder=11,
        )


# ============================================================
# 13. DIBUJAR REGIONES EN q,chiGI
# ============================================================

def draw_regions_q_chi(
    ax,
    regions,
    q_centers,
    qchi_centers,
    shape,
):

    for region in regions:

        (
            boundary_q,
            boundary_chi,

        ) = get_region_boundary_q_chi(
            region,
            shape,
            q_centers,
            qchi_centers,
        )

        ax.scatter(
            boundary_q,
            boundary_chi,
            s=2,
            color=REGION_COLOR,
            alpha=0.9,
            zorder=10,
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
            s=25,
            linewidths=1.3,
            color=MAXIMUM_COLOR,
            zorder=11,
        )


# ============================================================
# 14. FIGURA INDIVIDUAL
# ============================================================

def save_individual_figure(
    sample_index,
    image_index,
    image_path,
    alpha_i_deg,
    image,
    detection_smooth,
    coverage_q_qchi,
    q_centers,
    qchi_centers,
    q_polar,
    chi_polar,
    intensity_polar,
    coverage_polar,
    regions,
):

    cmap = plt.cm.inferno.copy()

    cmap.set_bad(
        "lightgray"
    )

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(
            18,
            6,
        ),
    )

    # EDF

    valid_image = image[
        np.isfinite(image)
        &
        (image >= 0)
    ]

    axes[0].imshow(
        image,
        origin="upper",
        cmap="inferno",
        vmin=np.percentile(
            valid_image,
            1.0,
        ),
        vmax=np.percentile(
            valid_image,
            99.5,
        ),
        aspect="auto",
    )

    axes[0].set_title(
        "EDF original"
    )

    axes[0].set_xlabel(
        "x [px]"
    )

    axes[0].set_ylabel(
        "y [px]"
    )

    # q,Qchi

    detection_masked = np.ma.masked_where(
        ~coverage_q_qchi,
        detection_smooth,
    )

    axes[1].imshow(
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

    draw_regions_q_qchi(
        axes[1],
        regions,
        q_centers,
        qchi_centers,
        coverage_q_qchi.shape,
    )

    axes[1].set_title(
        f"MaximumFinder | "
        f"{len(regions)} regiones"
    )

    axes[1].set_xlabel(
        "$q$ [$\\AA^{-1}$]"
    )

    axes[1].set_ylabel(
        "$Q_\\chi$ [$\\AA^{-1}$]"
    )

    # q,chiGI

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

    axes[2].imshow(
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
            1.0,
        ),
        vmax=np.percentile(
            valid_polar,
            99.5,
        ),
        aspect="auto",
    )

    draw_regions_q_chi(
        axes[2],
        regions,
        q_centers,
        qchi_centers,
        coverage_q_qchi.shape,
    )

    axes[2].set_title(
        "$I(q,\\chi_{GI})$ original"
    )

    axes[2].set_xlabel(
        "$q$ [$\\AA^{-1}$]"
    )

    axes[2].set_ylabel(
        "$\\chi_{GI}$ [°]"
    )

    fig.suptitle(
        f"Muestra {sample_index} | "
        f"{image_path.parent.name} | "
        f"αᵢ={alpha_i_deg:.2f}°",
        fontsize=14,
    )

    fig.tight_layout()

    output_path = (
        INDIVIDUAL_DIR
        /
        (
            f"{image_index:02d}_"
            f"{image_path.stem}.png"
        )
    )

    fig.savefig(
        output_path,
        dpi=160,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )


# ============================================================
# 15. MAIN
# ============================================================

def main():

    print("=" * 80)
    print(
        "BUSCANDO CARPETAS EXPERIMENTALES"
    )
    print("=" * 80)

    experimental_folders = (
        find_experimental_folders()
    )

    print(
        f"Carpetas experimentales encontradas: "
        f"{len(experimental_folders)}"
    )

    all_experimental_edfs = (
        find_experimental_edfs(
            experimental_folders
        )
    )

    print(
        f"EDF experimentales encontrados: "
        f"{len(all_experimental_edfs)}"
    )

    complete_by_folder = (
        find_complete_acquisitions(
            experimental_folders
        )
    )

    print(
        "Carpetas con al menos una adquisición "
        "completa de 5 ángulos: "
        f"{len(complete_by_folder)}"
    )

    selected_acquisitions = (
        select_four_complete_folders(
            complete_by_folder
        )
    )

    print()

    print("=" * 80)
    print(
        "4 ADQUISICIONES SELECCIONADAS"
    )
    print("=" * 80)

    selection_records = []

    image_counter = 0

    for sample_index, selection in enumerate(
        selected_acquisitions,
        start=1,
    ):

        folder = selection[
            "folder"
        ]

        acquisition_key = selection[
            "acquisition_key"
        ]

        files = selection[
            "files"
        ]

        print()

        print(
            f"MUESTRA {sample_index}"
        )

        print(
            f"Carpeta: "
            f"{folder.name}"
        )

        print(
            f"Adquisición: "
            f"{acquisition_key}"
        )

        for code in ANGLE_CODES:

            image_counter += 1

            path = files[
                code
            ]

            alpha_i_deg = ALPHA_I_MAP[
                code
            ]

            print(
                f"    {code} | "
                f"alpha={alpha_i_deg:.2f}° | "
                f"{path.name}"
            )

            selection_records.append(
                {
                    "sample_index":
                        sample_index,

                    "image_index":
                        image_counter,

                    "folder":
                        folder.name,

                    "acquisition_key":
                        acquisition_key,

                    "alpha_code":
                        code,

                    "alpha_i_deg":
                        alpha_i_deg,

                    "image_name":
                        path.name,

                    "relative_path":
                        str(
                            path.relative_to(
                                PROJECT_ROOT
                            )
                        ),
                }
            )

    selection_df = pd.DataFrame(
        selection_records
    )

    SELECTION_CSV = (
        OUTPUT_DIR
        / "imagenes_seleccionadas.csv"
    )

    selection_df.to_csv(
        SELECTION_CSV,
        index=False,
    )

    poni_path = find_poni()

    fi = pyFAI.load(
        filename=str(
            poni_path
        ),
        type_=(
            "pyFAI.integrator.fiber."
            "FiberIntegrator"
        ),
    )

    summary_records = []

    all_detection_records = []

    montage_results = []

    image_index = 0

    for sample_index, selection in enumerate(
        selected_acquisitions,
        start=1,
    ):

        folder = selection[
            "folder"
        ]

        acquisition_key = selection[
            "acquisition_key"
        ]

        files = selection[
            "files"
        ]

        for angle_position, code in enumerate(
            ANGLE_CODES,
            start=1,
        ):

            image_index += 1

            image_path = files[
                code
            ]

            alpha_i_deg = ALPHA_I_MAP[
                code
            ]

            alpha_i_rad = np.deg2rad(
                alpha_i_deg
            )

            print()

            print("=" * 80)

            print(
                f"IMAGEN {image_index:02d}/20"
            )

            print("=" * 80)

            print(
                f"Muestra: {sample_index}"
            )

            print(
                f"Carpeta: {folder.name}"
            )

            print(
                f"Adquisición: "
                f"{acquisition_key}"
            )

            print(
                image_path
            )

            print(
                f"alpha_i = "
                f"{alpha_i_deg:.2f}°"
            )

            image = fabio.open(
                str(
                    image_path
                )

            ).data.astype(
                np.float64,
                copy=False,
            )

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

            (
                detection_uint8,
                detection_clahe,
                detection_smooth,
                regions,
                diagnostics,

            ) = detect_from_q_qchi(
                raw_q_qchi,
                coverage_q_qchi,
                noise_tolerance=NOISE_TOLERANCE,
            )

            print(
                f"Máximos locales: "
                f"{diagnostics['n_local_maxima']}"
            )

            print(
                f"MaximumFinder: "
                f"{diagnostics['n_maximumfinder']}"
            )

            print(
                f"Regiones finales: "
                f"{diagnostics['n_regions']}"
            )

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

            records = characterize_regions(

                sample_index=sample_index,

                image_index=image_index,

                image_path=image_path,

                alpha_i_deg=alpha_i_deg,

                acquisition_key=acquisition_key,

                regions=regions,

                raw_q_qchi=raw_q_qchi,

                q_centers=q_centers,

                qchi_centers=qchi_centers,

                q_polar=q_polar,

                chi_polar=chi_polar,

                intensity_polar=intensity_polar,

                coverage_polar=coverage_polar,
            )

            all_detection_records.extend(
                records
            )

            morphologies = [
                record[
                    "morphology_hint"
                ]
                for record
                in records
            ]

            summary_records.append(
                {
                    "sample_index":
                        sample_index,

                    "image_index":
                        image_index,

                    "folder":
                        folder.name,

                    "acquisition_key":
                        acquisition_key,

                    "alpha_code":
                        code,

                    "alpha_i_deg":
                        alpha_i_deg,

                    "image_name":
                        image_path.name,

                    "n_local_maxima":
                        diagnostics[
                            "n_local_maxima"
                        ],

                    "n_maximumfinder":
                        diagnostics[
                            "n_maximumfinder"
                        ],

                    "n_regions":
                        diagnostics[
                            "n_regions"
                        ],

                    "n_localized":
                        morphologies.count(
                            "localized_like"
                        ),

                    "n_arc":
                        morphologies.count(
                            "arc_like"
                        ),

                    "n_extended":
                        morphologies.count(
                            "extended_like"
                        ),
                }
            )

            save_individual_figure(

                sample_index=sample_index,

                image_index=image_index,

                image_path=image_path,

                alpha_i_deg=alpha_i_deg,

                image=image,

                detection_smooth=detection_smooth,

                coverage_q_qchi=coverage_q_qchi,

                q_centers=q_centers,

                qchi_centers=qchi_centers,

                q_polar=q_polar,

                chi_polar=chi_polar,

                intensity_polar=intensity_polar,

                coverage_polar=coverage_polar,

                regions=regions,
            )

            montage_results.append(
                {
                    "sample_index":
                        sample_index,

                    "angle_position":
                        angle_position,

                    "alpha":
                        alpha_i_deg,

                    "folder":
                        folder.name,

                    "acquisition_key":
                        acquisition_key,

                    "detection_smooth":
                        detection_smooth,

                    "coverage_q_qchi":
                        coverage_q_qchi,

                    "q_centers":
                        q_centers,

                    "qchi_centers":
                        qchi_centers,

                    "regions":
                        regions,

                    "q_polar":
                        q_polar,

                    "chi_polar":
                        chi_polar,

                    "intensity_polar":
                        intensity_polar,

                    "coverage_polar":
                        coverage_polar,
                }
            )

    summary_df = pd.DataFrame(
        summary_records
    )

    detections_df = pd.DataFrame(
        all_detection_records
    )

    SUMMARY_CSV = (
        OUTPUT_DIR
        / "resumen_por_imagen.csv"
    )

    DETECTIONS_CSV = (
        OUTPUT_DIR
        / "detecciones_20_imagenes.csv"
    )

    summary_df.to_csv(
        SUMMARY_CSV,
        index=False,
    )

    detections_df.to_csv(
        DETECTIONS_CSV,
        index=False,
    )

    cmap = plt.cm.inferno.copy()

    cmap.set_bad(
        "lightgray"
    )

    # ========================================================
    # MONTAJE q,Qchi
    # ========================================================

    fig, axes = plt.subplots(
        4,
        5,
        figsize=(
            24,
            16,
        ),
        sharex=True,
        sharey=True,
    )

    for result in montage_results:

        row = (
            result[
                "sample_index"
            ]
            -
            1
        )

        col = (
            result[
                "angle_position"
            ]
            -
            1
        )

        ax = axes[
            row,
            col
        ]

        masked = np.ma.masked_where(
            ~result[
                "coverage_q_qchi"
            ],
            result[
                "detection_smooth"
            ],
        )

        ax.imshow(
            masked,
            origin="lower",
            extent=[
                result[
                    "q_centers"
                ].min(),

                result[
                    "q_centers"
                ].max(),

                result[
                    "qchi_centers"
                ].min(),

                result[
                    "qchi_centers"
                ].max(),
            ],
            cmap=cmap,
            aspect="auto",
        )

        draw_regions_q_qchi(
            ax,
            result[
                "regions"
            ],
            result[
                "q_centers"
            ],
            result[
                "qchi_centers"
            ],
            result[
                "coverage_q_qchi"
            ].shape,
        )

        ax.set_title(
            f"α={result['alpha']:.2f}° | "
            f"{len(result['regions'])} reg.",
            fontsize=9,
        )

        if col == 0:

            ax.set_ylabel(
                f"{result['folder']}\n"
                "$Q_\\chi$ [$\\AA^{-1}$]",
                fontsize=9,
            )

        if row == 3:

            ax.set_xlabel(
                "$q$ [$\\AA^{-1}$]"
            )

    fig.suptitle(
        "MaximumFinder en 4 muestras × 5 ángulos\n"
        "$I(q,Q_\\chi)$ procesada para detección",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96,
        ]
    )

    FIG_QQCHI = (
        OUTPUT_DIR
        / "01_montaje_q_qchi_4x5.png"
    )

    fig.savefig(
        FIG_QQCHI,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    # ========================================================
    # MONTAJE q,chiGI
    # ========================================================

    fig, axes = plt.subplots(
        4,
        5,
        figsize=(
            24,
            16,
        ),
        sharex=True,
        sharey=True,
    )

    for result in montage_results:

        row = (
            result[
                "sample_index"
            ]
            -
            1
        )

        col = (
            result[
                "angle_position"
            ]
            -
            1
        )

        ax = axes[
            row,
            col
        ]

        intensity = result[
            "intensity_polar"
        ]

        coverage = result[
            "coverage_polar"
        ]

        valid = intensity[
            coverage
            &
            np.isfinite(
                intensity
            )
        ]

        masked = np.ma.masked_where(
            ~coverage,
            intensity,
        )

        ax.imshow(
            masked,
            origin="lower",
            extent=[
                result[
                    "q_polar"
                ].min(),

                result[
                    "q_polar"
                ].max(),

                result[
                    "chi_polar"
                ].min(),

                result[
                    "chi_polar"
                ].max(),
            ],
            cmap=cmap,
            vmin=np.percentile(
                valid,
                1.0,
            ),
            vmax=np.percentile(
                valid,
                99.5,
            ),
            aspect="auto",
        )

        draw_regions_q_chi(
            ax,
            result[
                "regions"
            ],
            result[
                "q_centers"
            ],
            result[
                "qchi_centers"
            ],
            result[
                "coverage_q_qchi"
            ].shape,
        )

        ax.set_title(
            f"α={result['alpha']:.2f}° | "
            f"{len(result['regions'])} reg.",
            fontsize=9,
        )

        if col == 0:

            ax.set_ylabel(
                f"{result['folder']}\n"
                "$\\chi_{GI}$ [°]",
                fontsize=9,
            )

        if row == 3:

            ax.set_xlabel(
                "$q$ [$\\AA^{-1}$]"
            )

    fig.suptitle(
        "MaximumFinder en 4 muestras × 5 ángulos\n"
        "Regiones detectadas sobre "
        "$I(q,\\chi_{GI})$ original",
        fontsize=16,
    )

    fig.tight_layout(
        rect=[
            0,
            0,
            1,
            0.96,
        ]
    )

    FIG_QCHI = (
        OUTPUT_DIR
        / "02_montaje_q_chi_4x5.png"
    )

    fig.savefig(
        FIG_QCHI,
        dpi=180,
        bbox_inches="tight",
    )

    plt.close(
        fig
    )

    # ========================================================
    # RESUMEN POR MUESTRA
    # ========================================================

    sample_summary = (
        summary_df
        .groupby(
            [
                "sample_index",
                "folder",
                "acquisition_key",
            ]
        )
        .agg(
            n_images=(
                "image_index",
                "count",
            ),
            mean_regions=(
                "n_regions",
                "mean",
            ),
            median_regions=(
                "n_regions",
                "median",
            ),
            min_regions=(
                "n_regions",
                "min",
            ),
            max_regions=(
                "n_regions",
                "max",
            ),
        )
        .reset_index()
    )

    SAMPLE_SUMMARY_CSV = (
        OUTPUT_DIR
        / "resumen_por_muestra.csv"
    )

    sample_summary.to_csv(
        SAMPLE_SUMMARY_CSV,
        index=False,
    )

    # ========================================================
    # RESUMEN POR ÁNGULO
    # ========================================================

    alpha_summary = (
        summary_df
        .groupby(
            "alpha_i_deg"
        )
        .agg(
            n_images=(
                "image_index",
                "count",
            ),
            mean_regions=(
                "n_regions",
                "mean",
            ),
            median_regions=(
                "n_regions",
                "median",
            ),
            min_regions=(
                "n_regions",
                "min",
            ),
            max_regions=(
                "n_regions",
                "max",
            ),
        )
        .reset_index()
    )

    ALPHA_SUMMARY_CSV = (
        OUTPUT_DIR
        / "resumen_por_alpha.csv"
    )

    alpha_summary.to_csv(
        ALPHA_SUMMARY_CSV,
        index=False,
    )

    print()

    print("=" * 80)
    print(
        "RESUMEN DE LAS 20 IMÁGENES"
    )
    print("=" * 80)

    print(
        summary_df[
            [
                "sample_index",
                "folder",
                "alpha_i_deg",
                "n_local_maxima",
                "n_maximumfinder",
                "n_regions",
            ]
        ].to_string(
            index=False
        )
    )

    print()

    print("=" * 80)
    print(
        "RESUMEN POR MUESTRA"
    )
    print("=" * 80)

    print(
        sample_summary.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.2f}",
        )
    )

    print()

    print("=" * 80)
    print(
        "RESUMEN POR ÁNGULO"
    )
    print("=" * 80)

    print(
        alpha_summary.to_string(
            index=False,
            float_format=lambda x:
                f"{x:.2f}",
        )
    )

    print()

    print("=" * 80)
    print(
        "ARCHIVOS GENERADOS"
    )
    print("=" * 80)

    print(
        SELECTION_CSV
    )

    print(
        SUMMARY_CSV
    )

    print(
        DETECTIONS_CSV
    )

    print(
        SAMPLE_SUMMARY_CSV
    )

    print(
        ALPHA_SUMMARY_CSV
    )

    print(
        FIG_QQCHI
    )

    print(
        FIG_QCHI
    )

    print(
        INDIVIDUAL_DIR
    )

    print()

    print(
        "Proceso terminado."
    )


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    main()