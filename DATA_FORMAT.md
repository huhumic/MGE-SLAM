# Input layouts

The loaders are preserved from the audited implementation. Data preparation and
dataset distribution are separate from this source release.

## C3VD

Each sequence is a directory under `--data-root`, for example `cecum_t1_b`.
The prepared directory layout consumed by `c3vd.py` is:

```text
<data-root>/<sequence>/
  color/*.png
  depth/*.tiff
  pose.txt
```

`pose.txt` contains comma-separated 16-value matrices; the preserved loader
reshapes each matrix and transposes it before base-class pose handling.
Color and depth files are naturally sorted. Calibrations for the ten selected
sequences are included under `configs/data/c3vd/`; the default image grid is
675 by 540. Depth and translation use the recorded millimetre convention.

## SCARED-C

Sequence names may be nested, for example `dataset_1/keyframe_1`. Each sequence
contains `PREPARATION_MANIFEST.json` and `camera_metadata.npz`. The manifest must
set `complete=true`, have matching `records` and `expected_frames`, and list
`rgb` / `depth` paths relative to the compact dataset root. Camera metadata must
provide `poses` with shape `(N,4,4)` and the calibrated `K_320` matrix (the
historical key name is preserved even for a larger grid). Intrinsics and depth
scale are loaded from these prepared records. The supplied configuration uses a 640 by 512
grid and continuous tracking with Mapping holdout stride 5, offset 4.

Paths, depth units, intrinsics, pose direction and prepared metadata must match
the loader. Changing only a directory name is not a substitute for preparation.
No raw images, depth maps or dataset credentials are included here.
