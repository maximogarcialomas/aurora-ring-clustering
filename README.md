# GIWAXS Pattern Detection, Classification and Unsupervised Learning

## 1. Project overview

This research project focuses on the development of computational methods for the automatic detection, characterization and classification of scattering patterns in Grazing-Incidence Wide-Angle X-ray Scattering (GIWAXS) images.

The project combines unsupervised machine learning, digital image processing, statistical analysis, geometric reconstruction and physics-based characterization.

The experimental dataset consists of 6,740 GIWAXS images stored in EDF format.

The main challenge is to identify physically meaningful scattering structures and characterize their angular intensity distributions while minimizing the influence of secondary factors such as background, noise, global intensity and contrast.

## 2. Scientific objectives

The main objectives of this project are:

- Automatically detect rings, arcs and localized intensity structures in GIWAXS images.
- Determine the presence or absence of scattering signals within radial families.
- Distinguish isotropic from anisotropic intensity distributions.
- Characterize the preferential orientation of anisotropic structures.
- Investigate unsupervised clustering based on physically meaningful image representations.
- Transform experimental detector images into reciprocal-space coordinates.
- Develop alternative detection methods without predefined radial families.
- Evaluate methodological robustness using synthetic and experimental data.

## 3. Methodological evolution

The project is organized into three complementary research lines.

| Research line | Methodology | Status |
| --- | --- | --- |
| Unsupervised clustering | ResNet embeddings, PCA, background removal and angular embeddings | Initial exploratory research |
| Radial-family classification | Geometric detection, statistical signal characterization and rule-based classification | Current main methodology |
| Reciprocal-space analysis | Geometric transformation, MaximumFinder and Region Growing | Ongoing research |

The initial approach investigated whether unsupervised learning could automatically group GIWAXS images according to their scattering patterns.

However, image-based embeddings showed difficulties in separating physically relevant angular information from secondary image characteristics. This motivated the development of more interpretable representations and explicit characterization methods.

The current repository preserves these different methodological stages to document the scientific evolution of the project.

## 4. Unsupervised learning

The initial research explored different image representations for unsupervised clustering.

### 4.1. Image-based embeddings

Deep features were extracted using pretrained ResNet architectures.

The exploratory workflow included:

- Image preprocessing and intensity normalization.
- Feature extraction using pretrained neural networks.
- Embedding normalization.
- Principal Component Analysis (PCA).
- Unsupervised clustering.
- Visual inspection of the resulting clusters.

### 4.2. Background removal

To reduce the influence of irrelevant image regions, additional experiments investigated background removal and geometric masks restricting the analysis to scattering structures.

### 4.3. Angular embeddings

An alternative representation was developed using angular intensity profiles associated with radial families.

This representation was designed to emphasize the angular distribution of scattering intensity rather than global image appearance.

The angular representation consists of 440 features, obtained by concatenating 88 angular bins for each of the five radial families.

These experiments are preserved in the `exploratory/` directory.

## 5. Radial-family classification

The current main methodology is based on the explicit detection and characterization of scattering signals within predefined radial families.

Unlike the initial clustering experiments, this approach uses interpretable statistical and geometric criteria.

### 5.1. Robust center estimation

The geometric center of the scattering patterns is estimated using a representative subset of experimental images.

The procedure includes:

- Selection of experimental images.
- Identification of relevant scattering structures.
- Robust circle fitting.
- Rejection of unreliable estimates.
- Aggregation of valid center estimates.

The reference center currently used by the radial-family classifier is:

| Parameter | Value |
| --- | ---: |
| Center X | 119 px |
| Center Y | 2702 px |

### 5.2. Radial-family identification

Radial intensity profiles are analyzed to identify recurring scattering structures across the experimental dataset.

The detection methodology combines:

- Radial and angular intensity profiles.
- Local background estimation.
- Statistical peak detection.
- Angular support criteria.
- DBSCAN clustering of detected radial positions.

Five radial families were identified for the experimental dataset:

| Family | Minimum radius (px) | Maximum radius (px) |
| --- | ---: | ---: |
| A1 | 119.9 | 146.5 |
| A2 | 251.3 | 282.1 |
| A3 | 388.7 | 421.2 |
| A4 | 485.7 | 516.8 |
| A5 | 574.0 | 603.9 |

These radial intervals are specific to the experimental configuration analyzed in this project.

### 5.3. Hierarchical classification

Each radial family is characterized independently through three consecutive stages:

**Stage 1 — Presence**

- Detected
- Not detected

**Stage 2 — Intensity distribution**

- Isotropic
- Anisotropic

**Stage 3 — Preferential orientation**

- Meridional
- Equatorial
- Inclined
- Mixed

Distribution is evaluated when a scattering signal is detected. Orientation is evaluated when the detected distribution is anisotropic.

The angular convention is defined as:

- 0°: meridional direction.
- 90°: equatorial direction.

The classifier analyzes local background, signal-to-noise ratio, contrast and angular intensity profiles.

The resulting classification is rule-based and does not require supervised model training.

## 6. Synthetic validation

A synthetic GIWAXS image generator was developed to evaluate the robustness of the radial-family classifier under controlled conditions.

The synthetic images reproduce scattering structures with known presence, intensity distribution and preferential orientation.

The generator allows control of:

- Background intensity and radial variation.
- Scattering signal amplitude.
- Radial peak width.
- Angular intensity distribution.
- Angular peak width.
- Gaussian noise.
- Poisson noise.
- Combined Gaussian and Poisson noise.

Three difficulty levels are considered:

| Level | Number of images | Description |
| --- | ---: | --- |
| Easy (`01_facil`) | 1,000 | More favorable detection conditions |
| Intermediate (`02_intermedio`) | 1,000 | Intermediate signal and noise conditions |
| Difficult (`03_dificil`) | 1,000 | More challenging detection conditions |
| **Total** | **3,000** | |

The same underlying cases are preserved across the three difficulty levels, allowing paired comparisons of classifier performance under different signal conditions.

Ground-truth labels are generated automatically from the injected scattering structures.

### Evaluation methodology

The evaluation framework includes:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrices.
- Per-class and per-family metrics.
- Conditional evaluation of classification stages.
- End-to-end analysis of the hierarchical classification process.
- Comparison across difficulty levels.

Synthetic validation provides a controlled reference for evaluating algorithmic behavior. However, it does not replace experimental validation or fully reproduce detector-specific physical effects.

## 7. Experimental validation

The radial-family classification methodology has been applied to the dataset of 6,740 experimental GIWAXS images.

Experimental assessment includes:

- Global classification statistics.
- Analysis of individual radial families.
- Visual inspection of radial and angular intensity profiles.
- Manual assessment of 100 experimental images.
- Identification and inspection of classification discrepancies.
- Preparation of an additional independent visual assessment using 30 experimental images.

Dedicated visualization tools facilitate the comparison between automatic predictions and experimentally observed scattering structures.

The experimental dataset and complete generated results are not distributed as part of this repository.

## 8. Reciprocal-space reconstruction

An independent research line investigates the transformation of GIWAXS images from detector coordinates into physically meaningful reciprocal-space representations.

The transformation includes the following coordinate systems:

- Detector coordinates: `(x, y)`.
- Reciprocal-space coordinates: `(qIP, qOOP)`.
- Polar reciprocal-space coordinates: `(q, χGI)`.

Geometric reconstruction is performed using `pyFAI` and its `FiberIntegrator`, together with the experimental calibration file `WAXS_20cm.poni`.

The experimental angle of incidence is obtained from the EDF filename.

| Acquisition code | Incidence angle |
| --- | ---: |
| `0000` | 0.00° |
| `0001` | 0.15° |
| `0002` | 0.20° |
| `0003` | 0.30° |
| `0004` | 0.40° |

The selected sample orientation is `sample_orientation = 4`.

The current implementation preserves the measured reciprocal-space region without imposing additional symmetry, reflection or artificial duplication of experimental data.

## 9. MaximumFinder and Region Growing

An alternative detection methodology is being investigated to identify scattering structures without assuming predefined radial families.

The proposed workflow consists of:

1. Transformation into reciprocal space.
2. Construction of a `(q, Qχ)` intensity representation.
3. Robust intensity scaling.
4. Contrast Limited Adaptive Histogram Equalization (CLAHE).
5. Gaussian and local mean filtering.
6. Local maximum detection.
7. MaximumFinder and Region Growing segmentation.
8. Geometric and statistical characterization of detected regions.
9. Radial peak fitting using a Gaussian model with linear background.

Each detected region can be characterized through:

- Reciprocal-space position.
- Preferential angular position.
- Angular extension.
- Mean, maximum and summed intensity values.
- Radial peak position.
- Full Width at Half Maximum (FWHM).
- Preliminary morphological descriptors.

The morphological descriptors currently distinguish localized, arc-like and extended structures.

An exploratory evaluation has been implemented using 20 experimental images corresponding to four acquisitions with five incidence angles each.

This methodology remains under investigation and has not yet been established as a validated replacement for radial-family classification.

## 10. Repository structure

```text
aurora-ring-clustering/
├── README.md
├── .gitignore
├── requirements.txt
│
├── configs/
│   └── WAXS_20cm.poni
│
├── src/
│   ├── geometry/
│   │   ├── calcular_centro_robusto.py
│   │   └── deteccion_anillos.py
│   │
│   ├── classification/
│   │   └── clasificar_giwaxs_por_familia.py
│   │
│   ├── synthetic/
│   │   └── generar_sinteticos_clasificador_robustez.py
│   │
│   ├── evaluation/
│   │   └── evaluar_clasificador_sintetico.py
│   │
│   ├── visualization/
│   │   ├── visualizador_aurora.py
│   │   ├── visualizacion_perfiles_integrados_y_medios.py
│   │   └── diagnostico_visual_v1_1.py
│   │
│   └── reciprocal_space/
│       ├── visualizacion_transformacion_q_angular.py
│       ├── deteccion_region_growing_giwaxs.py
│       └── evaluar_region_growing_20_imagenes.py
│
└── exploratory/
    ├── 01_resnet/
    ├── 02_background_removal/
    └── 03_angular_clustering/
```

### Main scripts

| Script | Description |
| --- | --- |
| `calcular_centro_robusto.py` | Robust estimation of the scattering center |
| `deteccion_anillos.py` | Automatic identification of radial families |
| `clasificar_giwaxs_por_familia.py` | Presence, distribution and orientation classification |
| `generar_sinteticos_clasificador_robustez.py` | Synthetic GIWAXS image and ground-truth generation |
| `evaluar_clasificador_sintetico.py` | Classification performance evaluation |
| `visualizador_aurora.py` | Individual visualization of experimental EDF images |
| `visualizacion_perfiles_integrados_y_medios.py` | Radial and angular intensity profile analysis |
| `diagnostico_visual_v1_1.py` | Visual inspection and diagnosis of classification results |
| `visualizacion_transformacion_q_angular.py` | Reciprocal-space reconstruction and visualization |
| `deteccion_region_growing_giwaxs.py` | Automatic region detection and characterization |
| `evaluar_region_growing_20_imagenes.py` | Exploratory Region Growing evaluation on experimental images |

## 11. Installation

The project is implemented in Python.

The main dependencies include:

- NumPy
- SciPy
- pandas
- Matplotlib
- scikit-learn
- Fabio
- pyFAI
- OpenCV
- findmaxima2d
- tqdm

Install the main dependencies using:

```bash
pip install -r requirements.txt
```

The historical deep-learning experiments require additional dependencies, including PyTorch, torchvision and Jupyter.

Dependency versions are not yet fully pinned. Compatibility with the installed version of `pyFAI` and its `FiberIntegrator` implementation should be verified before running the reciprocal-space scripts.

## 12. Usage

The following examples assume execution from the repository root.

Some scripts still contain paths and configuration parameters specific to the original research environment. These must be adapted before execution on another system.

### 12.1. Robust center estimation

```bash
python src/geometry/calcular_centro_robusto.py \
    --root /path/to/experimental_data \
    --n-images 100 \
    --seed 42
```

### 12.2. Radial-family detection

```bash
python src/geometry/deteccion_anillos.py
```

The experimental data directory and detection parameters are configured within the script.

### 12.3. Experimental image classification

```bash
python src/classification/clasificar_giwaxs_por_familia.py \
    --input-dir /path/to/experimental_data \
    --output-dir results/classification
```

The classifier generates a CSV file containing the classification of each radial family for every processed image, together with statistical summaries and diagnostic information.

### 12.4. Synthetic dataset generation

Generate the easy dataset:

```bash
python src/synthetic/generar_sinteticos_clasificador_robustez.py \
    --nivel 01_facil \
    --output-root data/synthetic
```

Generate the intermediate dataset:

```bash
python src/synthetic/generar_sinteticos_clasificador_robustez.py \
    --nivel 02_intermedio \
    --output-root data/synthetic
```

Generate the difficult dataset:

```bash
python src/synthetic/generar_sinteticos_clasificador_robustez.py \
    --nivel 03_dificil \
    --output-root data/synthetic
```

### 12.5. Classification of synthetic images

Example for the easy dataset:

```bash
python src/classification/clasificar_giwaxs_por_familia.py \
    --input-dir data/synthetic/01_facil/edf \
    --output-dir data/synthetic/01_facil/resultados_clasificador \
    --all-folders
```

### 12.6. Classifier evaluation

```bash
python src/evaluation/evaluar_clasificador_sintetico.py \
    --ground-truth data/synthetic/01_facil/ground_truth.csv \
    --predictions data/synthetic/01_facil/resultados_clasificador/clasificacion_familias_radiales.csv \
    --output-dir data/synthetic/01_facil/evaluacion \
    --figuras-por-familia
```

The same procedure can be applied to the intermediate and difficult datasets.

The evaluation script can also be used with manually annotated experimental ground truth, provided that the expected CSV structure is respected.

### 12.7. Visual diagnosis

```bash
python src/visualization/diagnostico_visual_v1_1.py \
    --csv results/classification/clasificacion_familias_radiales.csv \
    --raw-dir /path/to/experimental_data \
    --sin-filtros \
    --n 10 \
    --fondo-angular
```

### 12.8. Reciprocal-space transformation

```bash
python src/reciprocal_space/visualizacion_transformacion_q_angular.py
```

### 12.9. MaximumFinder and Region Growing

```bash
python src/reciprocal_space/deteccion_region_growing_giwaxs.py
```

### 12.10. Region Growing evaluation

```bash
python src/reciprocal_space/evaluar_region_growing_20_imagenes.py
```

The reciprocal-space scripts require access to experimental EDF images and the corresponding PONI calibration file. Their internal path configuration must be reviewed before execution.

## 13. Reproducibility and data management

The repository preserves the source code associated with the different methodological stages of the research.

Large experimental datasets, synthetic EDF datasets and automatically generated outputs are excluded from version control.

Reproducibility is supported through:

- Fixed random seeds.
- Explicit geometric parameters.
- Synthetic ground-truth generation.
- Export of classification results in CSV format.
- Statistical evaluation tools.
- Visual diagnostic tools.
- Preservation of exploratory experiments.
- Experimental geometric calibration.

Further work is required to centralize configuration parameters, remove environment-specific paths and provide fully reproducible dependency environments.

## 14. Current limitations

The current methodologies have several limitations:

- Radial-family classification depends on predefined geometric intervals.
- Classification thresholds are specific to the experimental dataset and require further assessment before application to other experimental configurations.
- Weak scattering signals may be difficult to distinguish from background and noise.
- Synthetic images approximate experimental scattering patterns but do not constitute a complete physical detector simulation.
- Reciprocal-space reconstruction depends on the accuracy of the experimental calibration.
- Solid-angle correction is not applied in the current reciprocal-space implementation.
- Region Growing may fragment extended structures or merge neighboring intensity regions.
- Preliminary morphological descriptors do not constitute definitive physical classification.
- The initial clustering experiments are preserved as research experiments rather than validated classification methods.

## 15. Future work

Future research directions include:

- Further refinement of detection and classification criteria.
- Extension of experimental validation.
- Improved physical intensity normalization.
- Centralization of geometric and statistical parameters.
- Improved characterization of angular distributions.
- Development of detection methods without predefined radial families.
- Quantitative evaluation of Region Growing.
- Comparison between detector-space and reciprocal-space methodologies.
- Integration of physically meaningful descriptors into unsupervised learning workflows.
- Improved software modularity and reproducibility.

## 16. Research status

This repository contains research software under active development.

The implemented methodologies are intended to support the analysis and interpretation of experimental GIWAXS images. Their applicability to other datasets and experimental configurations must be independently assessed.

## 17. Author and affiliation

**Máximo García Lomas**

Instituto de Estructura de la Materia (IEM)  
Consejo Superior de Investigaciones Científicas (CSIC)  
Madrid, Spain
