# scloop - single-cell loop analysis

[![CI](https://github.com/stanfish06/scLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/stanfish06/scLoop/actions/workflows/ci.yml)
[![Test Import](https://github.com/stanfish06/scLoop/actions/workflows/test-import.yml/badge.svg)](https://github.com/stanfish06/scLoop/actions/workflows/test-import.yml)
[![Test Build](https://github.com/stanfish06/scLoop/actions/workflows/test-build.yml/badge.svg)](https://github.com/stanfish06/scLoop/actions/workflows/test-build.yml)
[![PyPI](https://img.shields.io/pypi/v/scloop)](https://pypi.org/project/scloop)
[![Docs](https://img.shields.io/badge/docs-docs.scloop.dev-blue)](https://docs.scloop.dev)

**Note: this package is in early stages of development. (manuscript in prep)**

scLoop is a library to identify statistically significant loops in single-cell RNA-seq data. In brief, it bootstraps the data points and matches loops across the bootstrapped samples through both image homology and topological equivalence, which assigns confidence to individual loops in the dataset. In addition, it supports cross datasets loop matching. The core computation routine is compiled and parallelized.

<table>
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/stanfish06/scloop/master/examples/loop.png" width="400" alt="persistent homology">
    </td>
    <td align="center">
      <img src="https://raw.githubusercontent.com/stanfish06/scloop/master/examples/demo.gif" width="400" alt="demo">
    </td>
  </tr>
  <tr>
    <td align="center" colspan="2">
      <img src="https://raw.githubusercontent.com/stanfish06/scloop/master/examples/monkey.png" width="800" alt="monkey">
    </td>
  </tr>
  <tr>
    <th>loop landscape</th>
    <th>loop rank</th>
  </tr>
  <tr>
    <td align="center">
      <img src="https://raw.githubusercontent.com/stanfish06/scloop/master/examples/landscape.png" width="275" alt="landscape">
    </td>
    <td align="center">
      <img src="https://raw.githubusercontent.com/stanfish06/scloop/master/examples/loop_rank.png" width="400" alt="loop rank">
    </td>
  </tr>
</table>

## Basic Usage
```python
import scloop as scl
# Preprocess anndata
scl.pp.prepare_adata(adata, downsample=True, n_downsample=500)
# Identify statistically significant loops
scl.tl.find_loops(adata, ...)
# Compute trajectories, gene trends, and important features of each loop
scl.tl.analyze_loops(adata, ...)
# Match loops across datasets
scl.tl.match_loops([adata1, adata2, ...], ...)
```

## Build Instructions
```bash
make build
```

or

```bash
make rebuild
```

## Virtual Envrionemnt
```bash
make sync
```

or

```bash
make full-sync
```

to prevent partial compilation of some modules

## Installation
**Note: this package is in early stages of development. The current build will have issues.**
```bash
pip install scloop
```

## Contribution
Feel free to contribute (prs, issues, discussions, ...)

## Project Structure
```
src/scloop/
├── analyzing
│   ├── bootstrap.py
│   ├── feature_selection.py
│   ├── gene_trend.py
│   ├── hodge.py
│   ├── __init__.py
│   └── stats.py
├── benchmarking
│   ├── benchmarking_slicer.R
│   ├── datasets.py
│   ├── hf_registry.yaml
│   ├── __init__.py
│   ├── install_r_packages.R
│   ├── lle_1.1.tar.gz
│   ├── renv
│   │   ├── activate.R
│   │   ├── library
│   │   ├── settings.json
│   │   └── staging
│   ├── renv.lock
│   ├── SLICER
│   │   ├── data
│   │   ├── DESCRIPTION
│   │   ├── man
│   │   ├── NAMESPACE
│   │   ├── R
│   │   ├── README.md
│   │   ├── SLICER.Rproj
│   │   └── vignettes
│   ├── slicer_results.csv
│   └── splatter
│       ├── codecov.yml
│       ├── DESCRIPTION
│       ├── index.md
│       ├── inst
│       ├── LICENSE
│       ├── man
│       ├── NAMESPACE
│       ├── NEWS.md
│       ├── pkgdown
│       ├── _pkgdown.yml
│       ├── R
│       ├── README.md
│       ├── tests
│       └── vignettes
├── computing
│   ├── boundary.py
│   ├── divergence.py
│   ├── embedding.py
│   ├── hodge_decomposition.py
│   ├── homology.py
│   ├── __init__.py
│   ├── loops.py
│   ├── matching.py
│   └── utils.py
├── data
│   ├── analysis_containers.py
│   ├── base_components.py
│   ├── boundary.py
│   ├── constants.py
│   ├── containers.py
│   ├── __init__.py
│   ├── metadata.py
│   ├── ripser.cpp
│   ├── ripser.hpp
│   ├── ripser_lib.cpp
│   ├── ripser_lib.pyx
│   ├── types.py
│   └── utils.py
├── __init__.py
├── io
│   └── __init__.py
├── matching
│   ├── cross_dataset.py
│   ├── data_modules.py
│   ├── __init__.py
│   ├── mlp.py
│   └── nf.py
├── plotting
│   ├── _cross_match.py
│   ├── custom_colormaps.py
│   ├── _hodge.py
│   ├── _homology.py
│   ├── __init__.py
│   ├── _trajectory.py
│   └── _utils.py
├── preprocessing
│   ├── delve
│   │   ├── delve.py
│   │   ├── __init__.py
│   │   └── kh.py
│   ├── downsample.py
│   ├── __init__.py
│   └── prepare.py
├── py.typed
├── tools
│   ├── _cross_match.py
│   ├── __init__.py
│   └── _loops.py
└── utils
    ├── distance_metrics
    │   ├── discrete-frechet-distance
    │   ├── frechet.cpp
    │   ├── frechet_py.py
    │   ├── frechet.pyx
    │   └── __init__.py
    ├── __init__.py
    ├── linear_algebra_gf2
    │   ├── GF2toolkit
    │   ├── gf2toolkit_lib.cpp
    │   ├── gf2toolkit_lib.pyx
    │   ├── gf2toolkit_wrapper.cpp
    │   ├── gf2toolkit_wrapper.hpp
    │   ├── __init__.py
    │   ├── m4ri_lib.c
    │   └── m4ri_lib.pyx
    ├── logging.py
    └── pvalues.py
```

## Citation
Manuscript in preparation. Until it is out, please cite the software:

```bibtex
@software{yu_scloop,
  author = {Yu, Zhiyuan and Heemskerk, Idse},
  title  = {scLoop: single-cell loop analysis},
  year   = {2026},
  url    = {https://github.com/stanfish06/scloop}
}
```
