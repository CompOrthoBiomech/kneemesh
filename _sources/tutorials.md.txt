# Tutorials

Four interactive Jupyter notebooks explain kneemesh's meshing strategies for readers new to computational geometry. Each runs on simplified, synthetic structures (`kneemesh.synthetic`) small enough to build and mesh in seconds, with sliders and menus bound to real configuration settings and 3D Plotly views of every stage (`kneemesh.tutorial`). Open one in Google Colab to run it in the browser with nothing to install:

| Notebook | Covers | |
|---|---|---|
| 1. Meshing basics | voxels, smoothing, B-reps, tetrahedra and hexahedra, element quality, element order | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CompOrthoBiomech/kneemesh/blob/master/notebooks/01_meshing_basics.ipynb) |
| 2. Meniscus strategies | centerline and contours, caps, rounding and clipping the inner edge, butterfly and swept hexahedra, optimization, horn grading | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CompOrthoBiomech/kneemesh/blob/master/notebooks/02_meniscus_strategies.ipynb) |
| 3. Cartilage sheets | articular and bone sides, sheet fitting, quasi-structured and Frontal-Delaunay hexahedra, layer and rim grading, tetrahedra around defects, the femoral cartilage | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CompOrthoBiomech/kneemesh/blob/master/notebooks/03_cartilage_sheets.ipynb) |
| 4. The pipeline end to end | label maps, `LabelMapBrep` and `BrepMesh` configurations, `run_brep` and `run_mesh`, node and element sets, the command line | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/CompOrthoBiomech/kneemesh/blob/master/notebooks/04_pipeline.ipynb) |

On Colab the first cell installs kneemesh from GitHub along with the system libraries gmsh needs, which takes a minute or two. To run the notebooks locally instead, install kneemesh with the `tutorials` extra, which adds Plotly and ipywidgets, and open `notebooks/` in Jupyter. From a checkout, `uv sync` installs it with the development tools.

```sh
pip install "kneemesh[tutorials] @ git+https://github.com/CompOrthoBiomech/kneemesh"
```

Every cell with controls shows a result for its starting values when it runs; change the values and press the button under them to build again.
