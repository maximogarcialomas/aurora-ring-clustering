from pathlib import Path
import random
import re

import fabio
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from matplotlib.colors import SymLogNorm
from torchvision.models import ResNet18_Weights, resnet18
from tqdm.auto import tqdm


# ============================================================
# CONFIGURACIÓN
# ============================================================

RAW_DIR = Path("/home/mgarcia/2026-Aurora_IA_Scattering/RAW")
OUTPUT_DIR = RAW_DIR / "embeddings_sin_fondo/a_embeddings"
EMBEDDINGS_CSV_PATH = OUTPUT_DIR / "embeddings_resnet18.csv"
ERRORS_CSV_PATH = OUTPUT_DIR / "errors_resnet18.csv"

FOLDER_REGEX = re.compile(r"^d[0-9]{4}_[0-9]{1,3}_[0-9]{1,3}$")

# Vista previa del preprocesamiento
SHOW_PREVIEW = True
N_PREVIEW_IMAGES = 20
RANDOM_SEED = 42
N_COLUMNS = 4

# Preprocesamiento validado
TOP_CROP_PIXELS = 175
NORMALIZATION_PERCENTILE = 99.5
NORMALIZATION_MAX = 1.0
BACKGROUND_METHOD = "histogram_mode"  # histogram_mode, border_median o roi_median
HISTOGRAM_BINS = 512
BORDER_FRACTION = 0.10
BACKGROUND_ROI = None  # (fila_ini, fila_fin, columna_ini, columna_fin)
CLIP_NEGATIVE_VALUES = True
FINAL_CROP_SIZE = 960

# ResNet18
RESNET_INPUT_SIZE = (224, 224)
BATCH_SIZE = 16
DEVICE = None  # None, "cpu" o "cuda"


# ============================================================
# LOCALIZACIÓN DE ARCHIVOS EDF
# ============================================================


def find_edf_paths(raw_dir: Path) -> list[Path]:
    """Localiza los EDF dentro de las carpetas experimentales."""
    if not raw_dir.exists():
        raise FileNotFoundError(f"No existe la carpeta:\n{raw_dir}")

    folders = sorted(
        folder
        for folder in raw_dir.iterdir()
        if folder.is_dir() and FOLDER_REGEX.fullmatch(folder.name)
    )
    if not folders:
        raise FileNotFoundError("No se encontraron carpetas experimentales.")

    edf_paths = sorted(
        edf_path
        for folder in folders
        for edf_path in folder.glob("*.edf")
    )
    if not edf_paths:
        raise FileNotFoundError("No se encontraron archivos EDF.")

    print(f"Carpetas experimentales: {len(folders)}")
    print(f"Archivos EDF encontrados: {len(edf_paths)}")
    return edf_paths


def select_sample_paths(
    edf_paths: list[Path], sample_size: int, random_seed: int
) -> list[Path]:
    """Selecciona una muestra aleatoria reproducible."""
    if sample_size < 1:
        raise ValueError("sample_size debe ser mayor que cero.")
    if len(edf_paths) <= sample_size:
        return edf_paths.copy()

    rng = random.Random(random_seed)
    return sorted(rng.sample(edf_paths, sample_size))


# ============================================================
# PREPROCESAMIENTO
# ============================================================


def load_edf_image(edf_path: Path) -> np.ndarray:
    """Carga un EDF como matriz 2D float32."""
    image = fabio.open(str(edf_path)).data
    if image.ndim != 2:
        raise ValueError(
            f"{edf_path.name} no es bidimensional. Shape: {image.shape}."
        )

    image = image.astype(np.float32, copy=False)
    if not np.all(np.isfinite(image)):
        raise ValueError(f"{edf_path.name} contiene NaN o infinitos.")
    return image


def crop_visible_top_band(image: np.ndarray, crop_pixels: int) -> np.ndarray:
    """Elimina una banda de la parte superior visible."""
    if crop_pixels < 0:
        raise ValueError("TOP_CROP_PIXELS no puede ser negativo.")
    if crop_pixels == 0:
        return image.copy()
    if crop_pixels >= image.shape[0]:
        raise ValueError("El recorte inicial es mayor que la altura de la imagen.")

    # Con origin='lower', la parte superior son las últimas filas.
    return image[:-crop_pixels, :].copy()


def normalize_image(
    image: np.ndarray, percentile: float, output_max: float
) -> tuple[np.ndarray, float]:
    """Divide por un percentil alto y satura en [0, output_max]."""
    if not 0 < percentile <= 100:
        raise ValueError("El percentil debe estar entre 0 y 100.")
    if output_max <= 0:
        raise ValueError("output_max debe ser mayor que cero.")

    valid_values = image[np.isfinite(image) & (image >= 0)]
    if valid_values.size == 0:
        raise ValueError("La imagen no contiene intensidades válidas.")

    scale_value = float(np.percentile(valid_values, percentile))
    if scale_value <= 0:
        raise ValueError("El percentil de normalización debe ser positivo.")

    normalized = (image / scale_value) * output_max
    normalized = np.clip(normalized, 0, output_max)
    return normalized.astype(np.float32, copy=False), scale_value


def get_valid_values(values: np.ndarray) -> np.ndarray:
    """Conserva valores finitos y estrictamente positivos."""
    values = np.asarray(values).ravel()
    valid_values = values[np.isfinite(values) & (values > 0)]
    if valid_values.size == 0:
        raise ValueError("No hay valores válidos para estimar el fondo.")
    return valid_values


def estimate_background_histogram_mode(
    image: np.ndarray, number_of_bins: int
) -> float:
    """Estima el fondo mediante la moda aproximada del histograma."""
    if number_of_bins < 2:
        raise ValueError("number_of_bins debe ser al menos 2.")

    values = get_valid_values(image)
    lower_limit, upper_limit = np.percentile(values, (1.0, 99.0))

    if np.isclose(lower_limit, upper_limit):
        return float(np.median(values))

    robust_values = values[
        (values >= lower_limit) & (values <= upper_limit)
    ]
    histogram, bin_edges = np.histogram(
        robust_values,
        bins=number_of_bins,
        range=(lower_limit, upper_limit),
    )
    mode_index = int(np.argmax(histogram))
    return float((bin_edges[mode_index] + bin_edges[mode_index + 1]) / 2.0)


def estimate_background_border_median(
    image: np.ndarray, border_fraction: float
) -> float:
    """Estima el fondo como la mediana conjunta de los cuatro bordes."""
    if not 0 < border_fraction < 0.5:
        raise ValueError("BORDER_FRACTION debe estar entre 0 y 0.5.")

    height, width = image.shape
    border_height = max(1, int(height * border_fraction))
    border_width = max(1, int(width * border_fraction))

    border_values = np.concatenate(
        [
            image[:border_height, :].ravel(),
            image[-border_height:, :].ravel(),
            image[:, :border_width].ravel(),
            image[:, -border_width:].ravel(),
        ]
    )
    return float(np.median(get_valid_values(border_values)))


def estimate_background_roi_median(
    image: np.ndarray, roi: tuple[int, int, int, int]
) -> float:
    """Estima el fondo como la mediana de una ROI manual."""
    row_start, row_end, col_start, col_end = roi
    region = image[row_start:row_end, col_start:col_end]
    if region.size == 0:
        raise ValueError("BACKGROUND_ROI está vacía.")
    return float(np.median(get_valid_values(region)))


def estimate_background(image: np.ndarray, method: str) -> float:
    """Aplica el método configurado de estimación del fondo."""
    if method == "histogram_mode":
        return estimate_background_histogram_mode(image, HISTOGRAM_BINS)
    if method == "border_median":
        return estimate_background_border_median(image, BORDER_FRACTION)
    if method == "roi_median":
        if BACKGROUND_ROI is None:
            raise ValueError("Debes definir BACKGROUND_ROI.")
        return estimate_background_roi_median(image, BACKGROUND_ROI)
    raise ValueError(f"Método de fondo no reconocido: {method}")


def subtract_background(
    image: np.ndarray, background_value: float, clip_negative: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Resta un nivel de fondo escalar."""
    corrected_raw = image - background_value
    corrected = (
        np.clip(corrected_raw, 0, None)
        if clip_negative
        else corrected_raw.copy()
    )
    return corrected_raw, corrected.astype(np.float32, copy=False)


def crop_visible_top_square(image: np.ndarray, crop_size: int) -> np.ndarray:
    """Conserva el cuadrado de la parte superior visible."""
    if crop_size <= 0:
        raise ValueError("FINAL_CROP_SIZE debe ser mayor que cero.")

    height, width = image.shape
    if height < crop_size or width < crop_size:
        raise ValueError(
            f"No se puede recortar {crop_size}x{crop_size} desde {image.shape}."
        )

    return image[-crop_size:, :crop_size].copy()


def preprocess_edf(edf_path: Path, return_intermediate: bool = False) -> dict:
    """
    Ejecuta el flujo validado sobre un EDF.

    EDF -> recorte 175 -> P99.5 -> fondo -> resta -> 960x960.
    """
    original = load_edf_image(edf_path)
    cropped_initial = crop_visible_top_band(original, TOP_CROP_PIXELS)

    normalized, normalization_scale = normalize_image(
        cropped_initial,
        NORMALIZATION_PERCENTILE,
        NORMALIZATION_MAX,
    )

    background_value = estimate_background(normalized, BACKGROUND_METHOD)
    corrected_raw, corrected = subtract_background(
        normalized,
        background_value,
        CLIP_NEGATIVE_VALUES,
    )
    final_cropped = crop_visible_top_square(corrected, FINAL_CROP_SIZE)

    result = {
        "path": edf_path,
        "name": edf_path.name,
        "folder": edf_path.parent.name,
        "normalization_scale": normalization_scale,
        "background_value": background_value,
        "final_cropped": final_cropped,
    }

    if return_intermediate:
        result.update(
            {
                "image": cropped_initial,
                "normalized": normalized,
                "corrected_raw": corrected_raw,
                "corrected": corrected,
            }
        )
    return result


# ============================================================
# VISTA PREVIA
# ============================================================


def create_original_display_norm(image: np.ndarray) -> SymLogNorm:
    """Escala de visualización para la imagen sin normalizar."""
    valid_values = image[np.isfinite(image) & (image >= 0)]
    vmax = float(np.percentile(valid_values, 99.5))
    if vmax <= 0:
        vmax = 1.0
    return SymLogNorm(linthresh=1, base=10, vmin=0, vmax=vmax)


def show_image_grid(
    images: list[dict],
    image_key: str,
    figure_title: str,
    display_mode: str,
    n_columns: int,
) -> None:
    """Muestra una etapa del preprocesamiento en cuadrícula."""
    n_images = len(images)
    n_rows = int(np.ceil(n_images / n_columns))

    figure, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(4 * n_columns, 4 * n_rows),
        constrained_layout=True,
    )
    axes = np.atleast_1d(axes).ravel()

    for axis, item in zip(axes, images):
        image = item[image_key]

        if display_mode == "original":
            axis.imshow(
                image,
                origin="lower",
                cmap="inferno",
                norm=create_original_display_norm(image),
            )
        elif display_mode == "normalized":
            axis.imshow(
                image,
                origin="lower",
                cmap="inferno",
                vmin=0,
                vmax=NORMALIZATION_MAX,
            )
        elif display_mode == "corrected":
            vmax = float(np.percentile(image, 99.5))
            if vmax <= 0:
                vmax = 1.0
            axis.imshow(
                image,
                origin="lower",
                cmap="inferno",
                vmin=0,
                vmax=vmax,
            )
        else:
            raise ValueError(f"display_mode desconocido: {display_mode}")

        title = item["name"]
        if display_mode == "corrected":
            title += f"\nFondo = {item['background_value']:.4f}"
        axis.set_title(title, fontsize=8)
        axis.axis("off")

    for axis in axes[n_images:]:
        axis.axis("off")

    figure.suptitle(figure_title, fontsize=16)
    plt.show()


def run_preprocessing_preview(edf_paths: list[Path]) -> None:
    """Muestra las cuatro etapas para una muestra reproducible."""
    preview_paths = select_sample_paths(
        edf_paths,
        N_PREVIEW_IMAGES,
        RANDOM_SEED,
    )
    preview_images = [
        preprocess_edf(path, return_intermediate=True)
        for path in tqdm(preview_paths, desc="Preprocesando vista previa")
    ]

    show_image_grid(
        preview_images,
        "image",
        f"1. Sin normalizar — eliminados {TOP_CROP_PIXELS} píxeles superiores",
        "original",
        N_COLUMNS,
    )
    show_image_grid(
        preview_images,
        "normalized",
        f"2. Normalizadas con P{NORMALIZATION_PERCENTILE}",
        "normalized",
        N_COLUMNS,
    )
    show_image_grid(
        preview_images,
        "corrected",
        f"3. Normalizadas sin fondo ({BACKGROUND_METHOD})",
        "corrected",
        N_COLUMNS,
    )
    show_image_grid(
        preview_images,
        "final_cropped",
        f"4. Recorte final {FINAL_CROP_SIZE}x{FINAL_CROP_SIZE}",
        "corrected",
        N_COLUMNS,
    )


# ============================================================
# RESNET18
# ============================================================


def prepare_resnet_input(
    images: list[np.ndarray], output_size: tuple[int, int]
) -> torch.Tensor:
    """
    Convierte una lista de imágenes 2D en un tensor ImageNet.

    (N, 960, 960) -> (N, 1, 960, 960) -> (N, 3, 224, 224).
    """
    if not images:
        raise ValueError("El lote de imágenes está vacío.")
    if any(image.ndim != 2 for image in images):
        raise ValueError("Todas las imágenes del lote deben ser 2D.")

    batch_array = np.stack(images).astype(np.float32, copy=False)
    batch = torch.from_numpy(batch_array).unsqueeze(1)

    batch = F.interpolate(
        batch,
        size=output_size,
        mode="bilinear",
        align_corners=False,
        antialias=True,
    )
    batch = batch.repeat(1, 3, 1, 1)

    mean = torch.tensor(
        [0.485, 0.456, 0.406], dtype=batch.dtype
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        [0.229, 0.224, 0.225], dtype=batch.dtype
    ).view(1, 3, 1, 1)

    return (batch - mean) / std


def create_resnet18_feature_extractor(device: torch.device) -> nn.Module:
    """Carga ResNet18 preentrenada y devuelve embeddings de 512 valores."""
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device)
    model.eval()
    return model


def extract_resnet_embeddings(
    edf_paths: list[Path],
    batch_size: int,
    embeddings_csv_path: Path,
    errors_csv_path: Path,
    device: str | torch.device | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Preprocesa todos los EDF y extrae embeddings ResNet18."""
    if not edf_paths:
        raise ValueError("La lista de EDF está vacía.")
    if batch_size < 1:
        raise ValueError("batch_size debe ser al menos 1.")

    selected_device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device is None
        else torch.device(device)
    )

    print(f"\nDispositivo seleccionado: {selected_device}")
    if selected_device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(selected_device)}")

    model = create_resnet18_feature_extractor(selected_device)

    all_embeddings = []
    processed_metadata = []
    errors = []

    for start in tqdm(
        range(0, len(edf_paths), batch_size),
        desc="Extrayendo embeddings ResNet18",
    ):
        batch_paths = edf_paths[start:start + batch_size]
        batch_images = []
        batch_metadata = []

        for file_path in batch_paths:
            try:
                processed = preprocess_edf(file_path)
                batch_images.append(processed["final_cropped"])
                batch_metadata.append(
                    {
                        "archivo": processed["name"],
                        "carpeta": processed["folder"],
                        "ruta": str(processed["path"]),
                        "normalization_scale": processed["normalization_scale"],
                        "background_value": processed["background_value"],
                    }
                )
            except Exception as error:
                errors.append(
                    {
                        "archivo": file_path.name,
                        "carpeta": file_path.parent.name,
                        "ruta": str(file_path),
                        "error": f"{type(error).__name__}: {error}",
                    }
                )

        if not batch_images:
            continue

        batch_tensor = prepare_resnet_input(
            batch_images,
            RESNET_INPUT_SIZE,
        ).to(
            selected_device,
            non_blocking=(selected_device.type == "cuda"),
        )

        with torch.inference_mode():
            batch_embeddings = model(batch_tensor)

        batch_embeddings = (
            batch_embeddings.detach().cpu().numpy().astype(np.float32, copy=False)
        )

        if np.isnan(batch_embeddings).any():
            raise ValueError("Los embeddings contienen NaN.")
        if np.isinf(batch_embeddings).any():
            raise ValueError("Los embeddings contienen infinitos.")

        all_embeddings.append(batch_embeddings)
        processed_metadata.extend(batch_metadata)

        del batch_tensor, batch_embeddings, batch_images
        if selected_device.type == "cuda":
            torch.cuda.empty_cache()

    if not all_embeddings:
        raise RuntimeError("No se pudo extraer ningún embedding.")

    embeddings = np.concatenate(all_embeddings, axis=0)
    if embeddings.shape[0] != len(processed_metadata):
        raise RuntimeError("No coincide el número de embeddings y metadatos.")

    embedding_columns = [f"emb_{i}" for i in range(embeddings.shape[1])]
    df_embeddings = pd.concat(
        [
            pd.DataFrame(processed_metadata),
            pd.DataFrame(embeddings, columns=embedding_columns),
        ],
        axis=1,
    )
    df_errors = pd.DataFrame(
        errors,
        columns=["archivo", "carpeta", "ruta", "error"],
    )

    embeddings_csv_path.parent.mkdir(parents=True, exist_ok=True)
    errors_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_embeddings.to_csv(embeddings_csv_path, index=False)
    df_errors.to_csv(errors_csv_path, index=False)

    print("\nExtracción finalizada")
    print(f"Imágenes encontradas: {len(edf_paths)}")
    print(f"Imágenes procesadas: {len(df_embeddings)}")
    print(f"Imágenes con error: {len(df_errors)}")
    print(f"Dimensión del embedding: {embeddings.shape[1]}")
    print(f"Shape del DataFrame: {df_embeddings.shape}")
    print(f"Embeddings guardados en: {embeddings_csv_path}")
    print(f"Errores guardados en: {errors_csv_path}")

    return df_embeddings, df_errors


# ============================================================
# PROGRAMA PRINCIPAL
# ============================================================


def main() -> None:
    print(f"Buscando imágenes en:\n{RAW_DIR}\n")
    all_edf_paths = find_edf_paths(RAW_DIR)

    # Las cuatro figuras deben cerrarse para que el programa continúe.
    if SHOW_PREVIEW:
        run_preprocessing_preview(all_edf_paths)

    df_embeddings, df_errors = extract_resnet_embeddings(
        edf_paths=all_edf_paths,
        batch_size=BATCH_SIZE,
        embeddings_csv_path=EMBEDDINGS_CSV_PATH,
        errors_csv_path=ERRORS_CSV_PATH,
        device=DEVICE,
    )

    print("\nPrimeras filas de los embeddings:")
    print(df_embeddings.head())

    if not df_errors.empty:
        print("\nPrimeros errores:")
        print(df_errors.head())


if __name__ == "__main__":
    main()
