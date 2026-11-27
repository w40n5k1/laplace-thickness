# Masks

2D binary masks, CSV, one row per image row, entries 0 or 1.

| File | Grid (rows × columns) |
| --- | --- |
| `WM.csv`, `GM.csv` | 128 × 128 |
| `CB_wm.csv`, `CB_pial.csv` | 320 × 320 |
| `slice_148_masks_1.csv` … `_5.csv`, `_In.csv`, `_Out.csv`, `_OutCH.csv` | 513 × 610 |
| `weirdWM.csv`, `weirdGM.csv` | 622 × 622 |
| `WM1024.csv`, `WM1024b.csv`, `GM1024.csv`, `GM1024b.csv`, `GM1024c.csv` | 1024 × 1024 |
| `weirdWM2.csv`, `weirdGM2.csv` | 1100 × 1100 |

Most of the masks were drawn by Bruno Mota. The cerebellum pair (`CB_wm`,
`CB_pial`) was generated from an image published in:

York AR, Sherwood CC, Manger PR, Kaas JH, Mota B, Herculano-Houzel S (2024).
Folding of the cerebellar cortex is clade-specific in form but universal in
degree. *Journal of Comparative Neurology* 532(4): e25616.
https://doi.org/10.1002/cne.25616
