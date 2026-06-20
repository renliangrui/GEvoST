# GEvoST

**Deciphering multicellular developmental patterns from spatiotemporal transcriptomics with GEvoST**

## Overview

![GEvoST Framework](Framework/GEvoST_overflow_refine.png)

GEvoST is a unified graph framework that reconstructs developmental programs across space and time by integrating within-slice spatial/expression context and learning cross-slice correspondences and state transitions. As an annotation-free framework, GEvoST jointly models transcriptional similarity and spatial proximity across spatially resolved tissue slices to simultaneously resolve cell-type composition, spatial domain organization, and cross-slice developmental correspondence. It supports diverse downstream analyses, such as spatial domain identification, cross-slice alignment, multi-perspective developmental pattern discovery, cell fate and uncertainty quantification, and tumour microenvironment (TME) characterization.

## Repository Structure

```
GEvoST/
├── model_multi.py              # GEvoST model architecture
├── gevost_multi.py             # Multi-slice training pipeline
├── preprocess.py               # Graph construction and preprocessing
├── utils.py                    # Clustering, visualization utilities
├── color.py                    # Color palettes
├── environment.yml             # Conda environment specification
│
├── Visium_DLPFC/               # Single-slice: 10x Visium human DLPFC
│   ├── model.py
│   ├── preprocess.py
│   ├── utils.py
│   ├── DyGETST.py
│   ├── Tutorial_DLPFC.py
│   └── Tutorial_DLPFC_imputation.py
│
├── Stereo_seq_Mouse_Embryo/    # Multi-slice: Stereo-seq mouse embryo
│   ├── GEvoST_cross_stage.py
│   └── GEvoST_in_stage.py
│
├── Stereo_seq_Axolotl_Brain/   # Multi-slice: Stereo-seq axolotl telencephalon
│   └── GEvoST_cross_stage.py
│
└── CosMX_Lung_Cancer/          # Multi-slice: CosMX human lung cancer
    ├── preprocess.py           # Sparse graph construction for large-scale data
    ├── utils.py
    ├── color.py
    ├── GEvoST_CosMX.py
    └── Tutorial_GEvoST_Lung5_1_Lung5_2.ipynb
```

## Installation

**1. Create the conda environment**

```bash
conda env create -f environment.yml
conda activate gevost
```

**2. Install R package for clustering**

After activating the environment, open R and run:

```r
install.packages("mclust", repos = "https://cran.r-project.org")
```

> The environment requires a CUDA-compatible GPU with CUDA 12.4. For CPU-only use, replace `pytorch-cuda=12.4` and `faiss-gpu` in `environment.yml` with `faiss-cpu` and remove the `nvidia` channel.

## Datasets

| Dataset | Description | Download |
|---------|-------------|----------|
| Visium DLPFC | 10x Visium human dorsolateral prefrontal cortex (3 donors, 4 sections each) | [spatialLIBD](http://spatial.libd.org/spatialLIBD/) |
| Stereo-seq Mouse Embryo | Mouse embryo spatiotemporal transcriptomics | [MOSTA](https://db.cngb.org/stomics/mosta/) |
| Stereo-seq Axolotl Brain | Axolotl telencephalon development | [ARTISTA](https://db.cngb.org/stomics/artista/) |
| CosMX Lung Cancer | Human NSCLC FFPE (Rep1 and Rep2) | [NanoString](https://nanostring.com/products/cosmx-spatial-molecular-imager/nsclc-ffpe-dataset) |

Place downloaded data in a `data/` folder within the corresponding experiment directory.

## Usage

### Visium DLPFC (single-slice)

```bash
cd Visium_DLPFC
python DyGETST.py
```

### Stereo-seq Mouse Embryo (multi-slice)

```bash
cd Stereo_seq_Mouse_Embryo
python GEvoST_cross_stage.py   # cross-stage alignment
python GEvoST_in_stage.py      # within-stage analysis
```

### Stereo-seq Axolotl Brain (multi-slice)

```bash
cd Stereo_seq_Axolotl_Brain
python GEvoST_cross_stage.py
```

### CosMX Lung Cancer (multi-slice, large-scale sparse)

Command-line:

```bash
cd CosMX_Lung_Cancer
python GEvoST_CosMX.py --epoch 600 --n_obs 60000
```

Or use the interactive notebook: `Tutorial_GEvoST_Lung5_1_Lung5_2.ipynb`
