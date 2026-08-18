from pathlib import Path

import fabio
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------
# 1. Parámetros
# --------------------------------------------------

IMAGE_PATH = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/d1612_1_10/"
    "rayonix_d1612_1_10_002_0000.edf"
)

# Centro estimado de los anillos
CX = 119.5
CY = 2698.0

# Límites de la corona circular
R_MIN = 465.0
R_MAX = 532.0

# Intervalo angular válido
ANGLE_START = 0.0
ANGLE_END = 88.0

# 88 sectores de un grado
N_SECTORS = int(ANGLE_END - ANGLE_START)


# --------------------------------------------------
# 2. Cargar la imagen
# --------------------------------------------------

if not IMAGE_PATH.exists():
    raise FileNotFoundError(
        f"No se encontró la imagen:\n{IMAGE_PATH}"
    )

image = fabio.open(str(IMAGE_PATH)).data.astype(np.float32)

height, width = image.shape

print(f"Dimensiones originales: {image.shape}")
print(f"Centro estimado: ({CX}, {CY})")
print(f"Corona radial: [{R_MIN}, {R_MAX}]")
print(f"Intervalo angular: [{ANGLE_START}, {ANGLE_END})")
print(f"Número de sectores: {N_SECTORS}")


# Contraste usado solamente para visualizar
vmin, vmax = np.percentile(image, [1, 99.7])


# --------------------------------------------------
# 3. Coordenadas de los píxeles
# --------------------------------------------------

y, x = np.ogrid[:height, :width]

dx = x - CX
dy = CY - y


# --------------------------------------------------
# 4. Radio y ángulo de cada píxel
# --------------------------------------------------

radius = np.sqrt(dx**2 + dy**2)

# Convención:
# 0°  -> dirección vertical hacia abajo desde el centro
# 90° -> dirección horizontal hacia la derecha
angle = np.degrees(
    np.arctan2(dx, dy)
)


# --------------------------------------------------
# 5. Máscara de la corona
# --------------------------------------------------

annulus_mask = (
    (radius >= R_MIN)
    & (radius <= R_MAX)
)


# --------------------------------------------------
# 6. Máscara angular
# --------------------------------------------------

angular_mask = (
    (angle >= ANGLE_START)
    & (angle < ANGLE_END)
)


# Máscara final
final_mask = annulus_mask & angular_mask


# --------------------------------------------------
# 7. Mostrar imagen completa con el centro
# --------------------------------------------------

plt.figure(figsize=(9, 9))

plt.imshow(
    image,
    cmap="inferno",
    origin="lower",
    vmin=vmin,
    vmax=vmax
)

plt.scatter(
    CX,
    CY,
    marker="+",
    s=250,
    linewidths=2.5,
    label="Centro"
)

plt.title("1. Imagen completa con el centro")
plt.xlabel("x [píxeles]")
plt.ylabel("y [píxeles]")
plt.legend()
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 8. Recortar el cuadrante desde el centro
# --------------------------------------------------

x0 = int(round(CX))
y0 = int(round(CY))

# Lado igual al ancho restante desde el centro
side = width - x0

x_start = x0
x_end = width

# Con origin="lower", bajar visualmente significa
# disminuir el índice de fila
y_start = y0 - side
y_end = y0

real_y_start = max(0, y_start)


cropped_image = image[
    real_y_start:y_end,
    x_start:x_end
]

cropped_mask = final_mask[
    real_y_start:y_end,
    x_start:x_end
]


# --------------------------------------------------
# 9. Completar con ceros si fuera necesario
# --------------------------------------------------

missing_rows = side - cropped_image.shape[0]

if missing_rows > 0:

    cropped_image = np.pad(
        cropped_image,
        pad_width=((missing_rows, 0), (0, 0)),
        mode="constant",
        constant_values=0
    )

    cropped_mask = np.pad(
        cropped_mask,
        pad_width=((missing_rows, 0), (0, 0)),
        mode="constant",
        constant_values=False
    )


print(f"Dimensiones del recorte: {cropped_image.shape}")


# Contraste del recorte
valid_crop_pixels = cropped_image[cropped_image > 0]

if valid_crop_pixels.size > 0:
    crop_vmin, crop_vmax = np.percentile(
        valid_crop_pixels,
        [1, 99.7]
    )
else:
    crop_vmin, crop_vmax = vmin, vmax


# --------------------------------------------------
# 10. Mostrar imagen recortada
# --------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(
    cropped_image,
    cmap="inferno",
    origin="lower",
    vmin=crop_vmin,
    vmax=crop_vmax
)

plt.title("2. Imagen recortada al cuadrante")
plt.xlabel("x local [píxeles]")
plt.ylabel("y local [píxeles]")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 11. Mostrar máscara en el recorte
# --------------------------------------------------

plt.figure(figsize=(8, 8))

plt.imshow(
    cropped_mask.astype(np.float32),
    cmap="inferno",
    origin="lower",
    vmin=0,
    vmax=1
)

plt.title("3. Máscara de la corona en el recorte")
plt.xlabel("x local [píxeles]")
plt.ylabel("y local [píxeles]")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 12. Aplicar la máscara
# --------------------------------------------------

masked_cropped_image = np.where(
    cropped_mask,
    cropped_image,
    0
)


plt.figure(figsize=(8, 8))

plt.imshow(
    masked_cropped_image,
    cmap="inferno",
    origin="lower",
    vmin=crop_vmin,
    vmax=crop_vmax
)

plt.title("4. Máscara aplicada en el cuadrante")
plt.xlabel("x local [píxeles]")
plt.ylabel("y local [píxeles]")
plt.tight_layout()
plt.show()


# --------------------------------------------------
# 13. Construir el vector angular
# --------------------------------------------------

angular_embedding = np.full(
    N_SECTORS,
    np.nan,
    dtype=np.float32
)

pixels_per_sector = np.zeros(
    N_SECTORS,
    dtype=np.int32
)


for i in range(N_SECTORS):

    angle_min = ANGLE_START + i
    angle_max = angle_min + 1.0

    sector_mask = (
        annulus_mask
        & (angle >= angle_min)
        & (angle < angle_max)
    )

    # Intensidades originales dentro del sector.
    # Los ceros exteriores a la máscara no participan.
    sector_values = image[sector_mask]

    pixels_per_sector[i] = sector_values.size

    if sector_values.size > 0:
        angular_embedding[i] = np.mean(sector_values)


# --------------------------------------------------
# 14. Mostrar resultados
# --------------------------------------------------

print("\nVector angular:")
print(angular_embedding)

print("\nForma del vector:")
print(angular_embedding.shape)

print("\nPíxeles utilizados por sector:")
print(pixels_per_sector)


# --------------------------------------------------
# 15. Representar el perfil angular
# --------------------------------------------------

sector_centers = (
    ANGLE_START
    + np.arange(N_SECTORS)
    + 0.5
)

plt.figure(figsize=(11, 5))

plt.plot(
    sector_centers,
    angular_embedding,
    marker="o",
    markersize=3
)

plt.title("Perfil angular del anillo exterior")
plt.xlabel("Ángulo [grados]")
plt.ylabel("Intensidad media")
plt.xlim(ANGLE_START, ANGLE_END)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
