# ACRONYM grasps

Generate one-step gripper poses conditioned on an object's signed distance field. Run all commands from the R-WGF repository root.

## Setup

Install the main requirements first. We use [RMF](https://github.com/haolsun/Riemannian_MeanFlow) for the network, SDFs and collision checks. Set `PYTHONPATH` in each new shell.

```bash
python -m pip install -r grasp/requirements.txt
git clone https://github.com/haolsun/Riemannian_MeanFlow.git data/rmf
git -C data/rmf checkout 45d96bcd09a271ea3a770b2014865dabbac9eeeb
export PYTHONPATH="$PWD/data/rmf/grasp:$PYTHONPATH"
```

## Data

Download [ACRONYM and ShapeNetSem](https://github.com/NVlabs/acronym#using-the-full-acronym-dataset) separately. Put the 8,836 HDF5 files in `data/acronym/grasp/`. The [indices](indices.txt) select the paper's 2,000 objects from the sorted filenames.

Build [Manifold](https://github.com/hjwdzh/Manifold) with our fix for missing surface projections, then point `--raw` to the directory containing the original ShapeNetSem OBJ files.

```bash
git clone https://github.com/hjwdzh/Manifold.git data/Manifold
git -C data/Manifold checkout 81fd342e578e29fc15fb75d2b4d1e3c821fe33cb
git -C data/Manifold apply --unidiff-zero "$PWD/grasp/guard.patch"
cmake -S data/Manifold -B data/Manifold/build -DCMAKE_BUILD_TYPE=Release
cmake --build data/Manifold/build -j 2
export PATH="$PWD/data/Manifold/build:$PATH"
python -m grasp.data --raw /path/to/ShapeNetSem/models-OBJ/models
```

Preprocessing reuses existing meshes in `data/acronym/meshes/`. Keep this directory for the processed meshes only. If you already have them, run `python -m grasp.data` directly.

Once the data is ready, [train a grasp generator](../README.md#acronym-grasps) or [sample and evaluate](../README.md#acronym-grasps-1) a [released checkpoint](https://huggingface.co/kekchpek/R-WGF-Manifolds/tree/main/acronym).
