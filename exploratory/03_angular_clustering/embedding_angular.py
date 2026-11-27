from pathlib import Path
import random
import re

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm.auto import tqdm


# ============================================================
# CONFIGURACIÓN
# ============================================================

RAW_DIR = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW"
)

# El CSV se guarda junto a los embeddings de ResNet.
OUTPUT_DIR = RAW_DIR / "a_embeddings"

EMBEDDINGS_CSV_PATH = (
    OUTPUT_DIR / "embeddings_angular/embeddings_angular_88.csv"
)


# Solo se procesan carpetas experimentales como:
# d1612_1_10
FOLDER_REGEX = re.compile(
    r"^d[0-9]{4}_[0-9]{1,3}_[0-9]{1,3}$"
)


# ============================================================
# GEOMETRÍA FIJA DE LA CORONA
# ============================================================

CENTER_X = 119.5
CENTER_Y = 2698.0

RADIUS_MIN = 465.0
RADIUS_MAX = 532.0

ANGLE_START = 0.0
ANGLE_END = 88.0

SECTOR_WIDTH = 1.0

N_COMPONENTS = int(
    (ANGLE_END - ANGLE_START) / SECTOR_WIDTH
)


# ============================================================
# VISTA PREVIA
# ============================================================

SHOW_PREVIEW = True

N_PREVIEW_IMAGES = 20

# Cuatro parejas por fila:
# original | máscara aplicada
PAIRS_PER_ROW = 4

RANDOM_SEED = 42


# ============================================================
# LOCALIZACIÓN DE LOS EDF
# ============================================================

def find_edf_paths(
    raw_dir: Path,
) -> list[Path]:
    """
    Busca archivos EDF únicamente dentro de las carpetas
    experimentales.
    """

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"No existe la carpeta:\n{raw_dir}"
        )

    experimental_folders = sorted(
        folder
        for folder in raw_dir.iterdir()
        if (
            folder.is_dir()
            and FOLDER_REGEX.fullmatch(folder.name)
        )
    )

    if not experimental_folders:
        raise FileNotFoundError(
            "No se encontraron carpetas experimentales."
        )

    edf_paths = sorted(
        edf_path
        for folder in experimental_folders
        for edf_path in folder.glob("*.edf")
    )

    if not edf_paths:
        raise FileNotFoundError(
            "No se encontraron archivos EDF."
        )

    print(
        f"Carpetas experimentales: "
        f"{len(experimental_folders)}"
    )

    print(
        f"Archivos EDF encontrados: "
        f"{len(edf_paths)}"
    )

    return edf_paths


# ============================================================
# SELECCIÓN DE LA MUESTRA
# ============================================================

def select_preview_paths(
    edf_paths: list[Path],
    number_of_images: int,
    random_seed: int,
) -> list[Path]:
    """
    Selecciona una muestra aleatoria reproducible.
    """

    if number_of_images < 1:
        raise ValueError(
            "N_PREVIEW_IMAGES debe ser mayor que cero."
        )

    if len(edf_paths) <= number_of_images:
        return edf_paths.copy()

    random_generator = random.Random(
        random_seed
    )

    selected_paths = random_generator.sample(
        edf_paths,
        number_of_images,
    )

    return sorted(
        selected_paths
    )


# ============================================================
# CARGA DE LOS EDF
# ============================================================

def load_edf_image(
    edf_path: Path,
) -> np.ndarray:
    """
    Carga un EDF como matriz bidimensional float32.
    """

    image = fabio.open(
        str(edf_path)
    ).data

    if image.ndim != 2:
        raise ValueError(
            f"{edf_path.name} no es bidimensional. "
            f"Shape encontrado: {image.shape}."
        )

    image = image.astype(
        np.float32,
        copy=False,
    )

    if not np.all(
        np.isfinite(image)
    ):
        raise ValueError(
            f"{edf_path.name} contiene NaN o infinitos."
        )

    return image


# ============================================================
# CONSTRUCCIÓN DE LA GEOMETRÍA ANGULAR
# ============================================================

def build_angular_geometry(
    image_shape: tuple[int, int],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Construye:

    - La máscara completa de la corona angular.
    - Los índices de los píxeles de cada sector de un grado.

    La misma geometría se reutiliza para todas las imágenes
    que tengan las mismas dimensiones.

    Convención angular:

    0°:
        dirección vertical hacia abajo desde el centro.

    90°:
        dirección horizontal hacia la derecha.
    """

    height, width = image_shape

    if not (
        0 <= CENTER_X < width
        and 0 <= CENTER_Y < height
    ):
        raise ValueError(
            f"El centro ({CENTER_X}, {CENTER_Y}) "
            f"queda fuera de una imagen con shape "
            f"{image_shape}."
        )

    y, x = np.ogrid[
        :height,
        :width
    ]

    # Coordenadas relativas al centro.
    dx = x - CENTER_X
    dy = CENTER_Y - y

    # Radio de cada píxel.
    radius = np.sqrt(
        dx**2 + dy**2
    )

    # Ángulo de cada píxel.
    angle = np.degrees(
        np.arctan2(
            dx,
            dy,
        )
    )

    # Corona radial.
    radial_mask = (
        (radius >= RADIUS_MIN)
        & (radius <= RADIUS_MAX)
    )

    # Intervalo angular completo.
    angular_mask = (
        (angle >= ANGLE_START)
        & (angle < ANGLE_END)
    )

    # Máscara utilizada en las visualizaciones.
    full_mask = (
        radial_mask
        & angular_mask
    )

    # Índices planos de cada sector angular.
    sector_indices = []

    for component in range(
        N_COMPONENTS
    ):

        angle_min = (
            ANGLE_START
            + component * SECTOR_WIDTH
        )

        angle_max = (
            angle_min
            + SECTOR_WIDTH
        )

        sector_mask = (
            radial_mask
            & (angle >= angle_min)
            & (angle < angle_max)
        )

        indices = np.flatnonzero(
            sector_mask.ravel()
        )

        if indices.size == 0:
            raise ValueError(
                f"El sector {component}, "
                f"correspondiente a "
                f"[{angle_min}, {angle_max}), "
                "no contiene píxeles."
            )

        sector_indices.append(
            indices
        )

    return (
        full_mask,
        sector_indices,
    )


# ============================================================
# CÁLCULO DEL EMBEDDING
# ============================================================

def calculate_angular_embedding(
    image: np.ndarray,
    sector_indices: list[np.ndarray],
) -> np.ndarray:
    """
    Calcula la intensidad media de cada sector angular.

    Devuelve un vector de 88 componentes:

        componente_0  -> [0°, 1°)
        componente_1  -> [1°, 2°)
        ...
        componente_87 -> [87°, 88°)
    """

    flat_image = image.ravel()

    embedding = np.empty(
        N_COMPONENTS,
        dtype=np.float32,
    )

    for component, indices in enumerate(
        sector_indices
    ):

        sector_values = flat_image[
            indices
        ]

        if sector_values.size == 0:
            raise ValueError(
                f"La componente {component} "
                "no contiene píxeles."
            )

        embedding[component] = np.mean(
            sector_values,
            dtype=np.float64,
        )

    if not np.all(
        np.isfinite(embedding)
    ):
        raise ValueError(
            "El embedding contiene NaN o infinitos."
        )

    return embedding


# ============================================================
# RECORTE DEL CUADRANTE
# ============================================================

def crop_quadrant_from_center(
    image: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Recorta el cuadrado cuyo vértice superior izquierdo visual
    coincide con el centro de los anillos.

    El lado es el ancho restante desde el centro hasta el borde
    derecho de la imagen.

    Para imágenes de 2880 x 960:

        x inicial ≈ 120
        lado = 840
        recorte = 840 x 840
    """

    _, width = image.shape

    x_start = int(
        round(CENTER_X)
    )

    y_top = int(
        round(CENTER_Y)
    )

    side = width - x_start

    # Con origin="lower", desplazarse visualmente hacia abajo
    # significa disminuir el índice de fila.
    y_start = y_top - side

    if side <= 0:
        raise ValueError(
            "El lado del recorte no es positivo."
        )

    if y_start < 0:
        raise ValueError(
            f"El recorte de lado {side} no cabe "
            f"en una imagen con shape {image.shape}."
        )

    cropped_image = image[
        y_start:y_top,
        x_start:width,
    ].copy()

    cropped_mask = mask[
        y_start:y_top,
        x_start:width,
    ].copy()

    expected_shape = (
        side,
        side,
    )

    if cropped_image.shape != expected_shape:
        raise RuntimeError(
            f"El recorte tiene shape "
            f"{cropped_image.shape}, "
            f"pero se esperaba {expected_shape}."
        )

    return (
        cropped_image,
        cropped_mask,
    )


# ============================================================
# ESCALA DE VISUALIZACIÓN
# ============================================================

def get_display_limits(
    image: np.ndarray,
) -> tuple[float, float]:
    """
    Calcula límites robustos de visualización.

    La imagen original y su versión enmascarada utilizan
    exactamente la misma escala.
    """

    valid_values = image[
        np.isfinite(image)
        & (image >= 0)
    ]

    if valid_values.size == 0:
        return 0.0, 1.0

    vmin = float(
        np.percentile(
            valid_values,
            1.0,
        )
    )

    vmax = float(
        np.percentile(
            valid_values,
            99.5,
        )
    )

    if vmax <= vmin:
        vmax = vmin + 1.0

    return (
        vmin,
        vmax,
    )


# ============================================================
# PREPARACIÓN DE LAS 20 IMÁGENES
# ============================================================

def prepare_preview_images(
    preview_paths: list[Path],
) -> list[dict]:
    """
    Prepara para cada imagen:

    - El cuadrante original recortado.
    - La máscara fija recortada.
    - El cuadrante con la máscara aplicada.
    """

    # La máscara y los sectores se calculan una sola vez
    # para cada tamaño de imagen.
    geometry_cache = {}

    preview_images = []

    for edf_path in tqdm(
        preview_paths,
        desc="Preparando imágenes de comprobación",
    ):

        image = load_edf_image(
            edf_path
        )

        if image.shape not in geometry_cache:

            geometry_cache[
                image.shape
            ] = build_angular_geometry(
                image.shape
            )

        (
            full_mask,
            _,
        ) = geometry_cache[
            image.shape
        ]

        (
            cropped_image,
            cropped_mask,
        ) = crop_quadrant_from_center(
            image,
            full_mask,
        )

        masked_image = np.where(
            cropped_mask,
            cropped_image,
            0,
        )

        (
            display_vmin,
            display_vmax,
        ) = get_display_limits(
            cropped_image
        )

        preview_images.append(
            {
                "name": edf_path.name,
                "folder": edf_path.parent.name,
                "cropped_image": cropped_image,
                "masked_image": masked_image,
                "vmin": display_vmin,
                "vmax": display_vmax,
            }
        )

    return preview_images


# ============================================================
# MOSTRAR LAS 20 COMPARACIONES
# ============================================================

def show_comparison_figure(
    preview_images: list[dict],
) -> None:
    """
    Muestra las 20 imágenes en una sola figura.

    Cada pareja contiene:

        cuadrante original | cuadrante enmascarado

    Con 20 imágenes y cuatro parejas por fila:

        5 filas
        8 columnas
    """

    number_of_images = len(
        preview_images
    )

    number_of_rows = int(
        np.ceil(
            number_of_images
            / PAIRS_PER_ROW
        )
    )

    # Cada imagen utiliza dos columnas.
    number_of_columns = (
        PAIRS_PER_ROW * 2
    )

    figure, axes = plt.subplots(
        number_of_rows,
        number_of_columns,
        figsize=(
            4 * number_of_columns,
            4 * number_of_rows,
        ),
        constrained_layout=True,
    )

    axes = np.atleast_2d(
        axes
    )

    for image_index, item in enumerate(
        preview_images
    ):

        row = (
            image_index
            // PAIRS_PER_ROW
        )

        pair_position = (
            image_index
            % PAIRS_PER_ROW
        )

        original_column = (
            pair_position * 2
        )

        masked_column = (
            original_column + 1
        )

        original_axis = axes[
            row,
            original_column,
        ]

        masked_axis = axes[
            row,
            masked_column,
        ]


        # ----------------------------------------------------
        # Cuadrante original
        # ----------------------------------------------------

        original_axis.imshow(
            item["cropped_image"],
            origin="lower",
            cmap="inferno",
            vmin=item["vmin"],
            vmax=item["vmax"],
        )

        original_axis.set_title(
            f"{item['name']}\n"
            f"Carpeta: {item['folder']}\n"
            "Cuadrante original",
            fontsize=7,
        )

        original_axis.axis(
            "off"
        )


        # ----------------------------------------------------
        # Cuadrante enmascarado
        # ----------------------------------------------------

        masked_axis.imshow(
            item["masked_image"],
            origin="lower",
            cmap="inferno",
            vmin=item["vmin"],
            vmax=item["vmax"],
        )

        masked_axis.set_title(
            "Corona enmascarada",
            fontsize=7,
        )

        masked_axis.axis(
            "off"
        )


    # Apagar posibles espacios vacíos.
    total_positions = (
        number_of_rows
        * PAIRS_PER_ROW
    )

    for empty_index in range(
        number_of_images,
        total_positions,
    ):

        row = (
            empty_index
            // PAIRS_PER_ROW
        )

        pair_position = (
            empty_index
            % PAIRS_PER_ROW
        )

        original_column = (
            pair_position * 2
        )

        masked_column = (
            original_column + 1
        )

        axes[
            row,
            original_column,
        ].axis("off")

        axes[
            row,
            masked_column,
        ].axis("off")


    figure.suptitle(
        (
            "Comprobación de la máscara fija\n"
            "Cuadrante original y corona enmascarada"
        ),
        fontsize=16,
    )

    plt.show()


# ============================================================
# EXTRACCIÓN DE TODOS LOS EMBEDDINGS
# ============================================================

def extract_all_embeddings(
    edf_paths: list[Path],
) -> tuple[pd.DataFrame, list[dict]]:
    """
    Calcula los embeddings angulares de todos los EDF.

    El DataFrame final contiene:

        archivo
        ruta
        componente_0
        componente_1
        ...
        componente_87
    """

    if not edf_paths:
        raise ValueError(
            "La lista de archivos EDF está vacía."
        )

    # La geometría se reutiliza para todas las imágenes
    # que tengan las mismas dimensiones.
    geometry_cache = {}

    rows = []
    errors = []

    for edf_path in tqdm(
        edf_paths,
        desc="Calculando embeddings angulares",
    ):

        try:

            image = load_edf_image(
                edf_path
            )

            if image.shape not in geometry_cache:

                geometry_cache[
                    image.shape
                ] = build_angular_geometry(
                    image.shape
                )

            (
                _,
                sector_indices,
            ) = geometry_cache[
                image.shape
            ]

            embedding = calculate_angular_embedding(
                image,
                sector_indices,
            )

            row = {
                "archivo": edf_path.name,
                "ruta": str(edf_path),
            }

            row.update(
                {
                    f"componente_{component}": float(value)
                    for component, value
                    in enumerate(embedding)
                }
            )

            rows.append(
                row
            )

        except Exception as error:

            errors.append(
                {
                    "archivo": edf_path.name,
                    "ruta": str(edf_path),
                    "error": (
                        f"{type(error).__name__}: "
                        f"{error}"
                    ),
                }
            )

    if not rows:
        raise RuntimeError(
            "No se pudo calcular ningún embedding."
        )

    component_columns = [
        f"componente_{component}"
        for component in range(
            N_COMPONENTS
        )
    ]

    df_embeddings = pd.DataFrame(
        rows
    )

    # Fijar explícitamente el orden de las columnas.
    df_embeddings = df_embeddings[
        [
            "archivo",
            "ruta",
            *component_columns,
        ]
    ]

    return (
        df_embeddings,
        errors,
    )


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================

def main() -> None:

    print(
        f"Buscando imágenes en:\n"
        f"{RAW_DIR}\n"
    )

    edf_paths = find_edf_paths(
        RAW_DIR
    )


    print(
        "\nConfiguración angular"
    )

    print(
        f"Centro fijo: "
        f"({CENTER_X}, {CENTER_Y})"
    )

    print(
        f"Corona radial: "
        f"[{RADIUS_MIN}, {RADIUS_MAX}]"
    )

    print(
        f"Intervalo angular: "
        f"[{ANGLE_START}, {ANGLE_END})"
    )

    print(
        f"Número de componentes: "
        f"{N_COMPONENTS}"
    )


    # ========================================================
    # VISTA PREVIA
    # ========================================================

    if SHOW_PREVIEW:

        preview_paths = select_preview_paths(
            edf_paths=edf_paths,
            number_of_images=N_PREVIEW_IMAGES,
            random_seed=RANDOM_SEED,
        )

        preview_images = prepare_preview_images(
            preview_paths
        )

        show_comparison_figure(
            preview_images
        )

        print(
            "\nVista previa cerrada. "
            "Comienza el cálculo de embeddings."
        )


    # ========================================================
    # CALCULAR TODOS LOS EMBEDDINGS
    # ========================================================

    (
        df_embeddings,
        errors,
    ) = extract_all_embeddings(
        edf_paths
    )


    # ========================================================
    # GUARDAR EL ÚNICO CSV
    # ========================================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    df_embeddings.to_csv(
        EMBEDDINGS_CSV_PATH,
        index=False,
    )


    # ========================================================
    # RESUMEN
    # ========================================================

    print(
        "\nExtracción finalizada"
    )

    print(
        f"Imágenes encontradas: "
        f"{len(edf_paths)}"
    )

    print(
        f"Imágenes procesadas: "
        f"{len(df_embeddings)}"
    )

    print(
        f"Imágenes con error: "
        f"{len(errors)}"
    )

    print(
        f"Dimensión del embedding: "
        f"{N_COMPONENTS}"
    )

    print(
        f"Shape del DataFrame: "
        f"{df_embeddings.shape}"
    )

    print(
        f"CSV guardado en:\n"
        f"{EMBEDDINGS_CSV_PATH}"
    )


    print(
        "\nPrimeras filas y primeras componentes:"
    )

    print(
        df_embeddings.iloc[
            :5,
            :8,
        ]
    )


    # Los errores se muestran por consola,
    # pero no se guardan en otro archivo.
    if errors:

        print(
            "\nPrimeros errores:"
        )

        for error in errors[:10]:

            print(
                error
            )


if __name__ == "__main__":
    main()
