# laplace-thickness

Voxel-based cortical thickness by the Laplace / transport method, in 2D and 3D.

Bruno Mota, metaBIO lab, Instituto de Física, UFRJ.
Credits: the original Laplacian solver is by Victor Braga; the gradient
integration code is originally by Vaishaale Karthick (SGBC-IITM); the code
was inspired by code by Karoline Leiberg.

## What it does

Given two nested binary masks (white matter inside, pial boundary outside), the
code solves the Laplace equation in the region between them, with Dirichlet
values on the two boundaries. The potential defines a foliation of the cortex.
Thickness is obtained by solving a transport equation along the gradient of the
potential, from white matter to pial surface and from each boundary to the
medial band. The code is pixel/voxel based throughout; there is no mesh.

The pipeline, the numerical choices and the changes from version to version are
documented in the docstring at the top of `LaplaceND_gradient_thickness.py`.
That docstring is the reference; this file does not repeat it.

## Contents

| Path | Content |
| --- | --- |
| `LaplaceND_gradient_thickness.py` | Current code, v1.2.1. Dimension-agnostic: 2D CSV masks and 3D volumes go through the same functions. |
| `legacy/Laplace2D_gradient_thickness_v3_8.py` | Last 2D-only version, kept as the reference the ND code was validated against. |
| `tools/mask_maker.py` | Interactive mask editor (v4.2a). |
| `tools/PNG2binary_mask.py` | Splits a PNG into one CSV mask per colour cluster. |
| `masks/` | 2D test masks (CSV). See `masks/README.md`. |

## Usage

```
python LaplaceND_gradient_thickness.py masks/CB_wm.csv masks/CB_pial.csv
python LaplaceND_gradient_thickness.py WM.npy PIAL.npy --spacing 1 1 1
```

Mask formats: `.csv` (2D), `.npy` / `.npz`, `.nii` / `.nii.gz` (spacing read from
the header). The order of the two masks does not matter; inner and outer are
determined by containment. `--help` lists the options. `--export PREFIX` writes
`PREFIX_fields.npz`, `PREFIX.png` and, in 3D, `PREFIX_medial.ply`.
`--datum voxel` reproduces the boundary datum of 2D v3.8.
`--tmax_percentile P` caps the colour scale of the thickness map at the P-th
percentile of T over the region (default 99.5; 100 gives the full range). It
affects the figure only.

## Requirements

Python 3 with the packages in `requirements.txt`. NIfTI input additionally
needs `nibabel`. `tools/mask_maker.py` needs `tkinter`;
`tools/PNG2binary_mask.py` needs `pillow` and `scikit-learn`.

## Check

Results of this repository's copy on the included masks (Python 3.13,
torch 2.15 CPU, numpy 2.5, scipy 1.18, scikit-image 0.26), in pixels:

| Masks | Options | Pial-adjacent thickness ± SD | Medial thickness ± SD |
| --- | --- | --- | --- |
| `CB_wm`, `CB_pial` | default | 4.439 ± 1.920 | 4.615 ± 1.818 |
| `WM`, `GM` | default | 13.030 ± 3.787 | 12.860 ± 3.837 |
| `weirdWM`, `weirdGM` | `--datum voxel` | 50.616 ± 27.368 | 39.070 ± 16.691 |

On the `weird` pair, `legacy/Laplace2D_gradient_thickness_v3_8.py` prints the
same four numbers.

## License

MIT. See `LICENSE`.
