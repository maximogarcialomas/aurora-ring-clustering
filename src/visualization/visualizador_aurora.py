#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Visualización de imágenes EDF.

- Una imagen por página.
- Recorte superior de 960 x 960 píxeles.
- Sin modificar los datos originales.
- Escala de visualización SymLogNorm.
- No guarda imágenes.
"""

from pathlib import Path

import fabio
import numpy as np
import matplotlib.pyplot as plt

from matplotlib.colors import SymLogNorm


# ============================================================
# CONFIGURACIÓN PRINCIPAL
# ============================================================

RAW_DIR = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW"
)


# ============================================================
# ARCHIVOS A VISUALIZAR
# ============================================================

ARCHIVOS = [
    "d0805_03_10_003_0002",
    "d0820_3_1_001_0001",
    "d2420_003_03_003_0002",
    "d0812_01_01_001_0002",
    "d0820_1_10_001_0000",
    "d0805_10_01_000_0000",
    "d0820_5_3_001_0001",
    "d0805_3_3_000_0004",
    "d2412_03_10_003_0002",
    "d1605_3_5_003_0002",
    "d2405_5_1_001_0004",
    "d1605_3_1_003_0002",
    "d1605_3_3_001_0002",
    "d2412_01_3_001_0003",
    "d0812_3_3_002_0002",
    "d0805_03_5_000_0004",
    "d0820_10_10_002_0001",
    "d2412_3_01_003_0004",
    "d1612_03_1_002_0002",
    "d0805_5_03_002_0003",
    "d0805_03_10_000_0004",
    "d0820_03_5_003_0001",
    "d1605_01_1_003_0002",
    "d0812_3_03_002_0003",
    "d1605_01_1_003_0001",
    "d1605_01_03_002_0003",
    "d0820_1_03_001_0001",
    "d2405_01_3_003_0002",
    "d2420_10_1_002_0002",
    "d1612_03_1_000_0000",
]


# ============================================================
# CONFIGURACIÓN DE VISUALIZACIÓN
# ============================================================

# Recorte del cuadrado superior
# Eliminar los 175 píxeles superiores antes del recorte

PIXEL_SUPERIORES = 175

FILA_INICIO = 1920 - PIXEL_SUPERIORES  # 1745
FILA_FIN = 2880 - PIXEL_SUPERIORES     # 2705

COLUMNA_INICIO = 0
COLUMNA_FIN = 960

# Escala de visualización
CMAP = "inferno"
DISPLAY_PERCENTILE = 99.7

# Tamaño de cada figura
FIGSIZE = (9, 9)

# False: no guardar imágenes
GUARDAR = True

CARPETA_SALIDA = Path(
    "/home/mgarcia/2026-Aurora_IA_Scattering/RAW/evaluacion_aurora/imagenes_aurora_clasificacionmanual"
)


# ============================================================
# LOCALIZACIÓN DE ARCHIVOS
# ============================================================

def localizar_edf(identificador):

    nombre = Path(identificador).name

    if nombre.lower().endswith(".edf"):
        nombre = nombre[:-4]

    if nombre.startswith("rayonix_"):
        nombre = nombre[len("rayonix_"):]

    nombre_edf = f"rayonix_{nombre}.edf"

    partes = nombre.split("_")

    if len(partes) != 5:
        raise ValueError(
            f"Identificador incorrecto: {identificador}"
        )

    carpeta = "_".join(partes[:3])

    ruta = RAW_DIR / carpeta / nombre_edf

    if ruta.is_file():
        return ruta

    coincidencias = list(RAW_DIR.rglob(nombre_edf))

    if len(coincidencias) == 1:
        return coincidencias[0]

    if len(coincidencias) > 1:
        raise ValueError(
            f"Varias coincidencias para {nombre_edf}"
        )

    raise FileNotFoundError(
        f"No se encontró {nombre_edf}"
    )


# ============================================================
# LECTURA Y RECORTE
# ============================================================

def cargar_edf(ruta):

    edf = fabio.open(str(ruta))

    try:

        imagen = edf.data

        if imagen.ndim != 2:
            raise ValueError(
                f"Imagen no bidimensional: {ruta.name}"
            )

        if (
            imagen.shape[0] < FILA_FIN
            or imagen.shape[1] < COLUMNA_FIN
        ):
            raise ValueError(
                f"Dimensiones incorrectas: {imagen.shape}"
            )

        # Recorte sin procesamiento
        recorte = imagen[
            FILA_INICIO:FILA_FIN,
            COLUMNA_INICIO:COLUMNA_FIN
        ].copy()

    finally:
        edf.close()

    return recorte


# ============================================================
# ESCALA DE VISUALIZACIÓN
# ============================================================

def calcular_escala(imagen):

    # Píxeles válidos para determinar la escala
    valores = imagen[
        np.isfinite(imagen) & (imagen >= 0)
    ]

    if valores.size == 0:
        raise ValueError(
            "La imagen no contiene intensidades válidas."
        )

    # Límite superior de visualización
    vmax = float(
        np.percentile(valores, DISPLAY_PERCENTILE)
    )

    # Umbral de la escala simétrica logarítmica
    linthresh = max(
        1.0,
        float(np.percentile(valores, 50.0))
    )

    if vmax <= 0:
        vmax = float(np.max(valores))

    if vmax <= 0:
        vmax = 1.0

    norm = SymLogNorm(
        linthresh=linthresh,
        vmin=0.0,
        vmax=vmax
    )

    return norm


# ============================================================
# VISUALIZACIÓN
# ============================================================

def visualizar_edf():

    total = len(ARCHIVOS)

    if total == 0:
        print("No hay archivos seleccionados.")
        return

    if GUARDAR:
        CARPETA_SALIDA.mkdir(
            parents=True,
            exist_ok=True
        )

    for i, identificador in enumerate(ARCHIVOS, start=1):

        ruta = localizar_edf(identificador)

        imagen = cargar_edf(ruta)

        norm = calcular_escala(imagen)

        # Una única imagen por figura
        fig, ax = plt.subplots(
            figsize=FIGSIZE,
            constrained_layout=True
        )

        ax.imshow(
            imagen,
            origin="lower",
            cmap=CMAP,
            norm=norm,
            interpolation="none",
            aspect="equal"
        )

        # Título: nombre de la imagen
        ax.set_title(
            ruta.stem,
            fontsize=13,
            fontweight="bold",
            pad=12
        )

        ax.axis("off")

        # Título de la ventana
        if fig.canvas.manager is not None:
            fig.canvas.manager.set_window_title(
                f"EDF {i}/{total} - {ruta.stem}"
            )

        print(
            f"[{i}/{total}] {ruta.name} "
            f"| intensidad mínima: {np.min(imagen):.2f} "
            f"| máxima: {np.max(imagen):.2f}"
        )

        # Guardado opcional
        if GUARDAR:

            salida = CARPETA_SALIDA / f"{ruta.stem}.png"

            fig.savefig(
                salida,
                dpi=200,
                bbox_inches="tight"
            )

        # Mostrar una imagen y esperar a que se cierre
        plt.show(block=True)

        plt.close(fig)


# ============================================================
# EJECUCIÓN
# ============================================================

if __name__ == "__main__":

    visualizar_edf()