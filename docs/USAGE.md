# Installation and usage

Core source release for endoscopic RGB-D Gaussian tracking and mapping.
The implementation includes robust observation weighting, causal temporal
constraints and pose selection, radial appearance compensation, depth-gradient
mapping, adaptive keyframes, and the optional observation-motion guard.

This repository contains source, portable configuration templates and calibration
files. Datasets, experiment outputs, model checkpoints, environments and compiled
CUDA binaries are obtained separately.

## Source layout

- `core/scripts/main.py`: online Tracking and Mapping loop.
- `core/utils/`: method mechanisms and native evaluation utilities.
- `core/datasets/gradslam_datasets/`: C3VD and SCARED adapters.
- `configs/`: portable configurations derived from selected execution logs.
- `tools/prepare_runtime.py`: merge the overlay with hash-verified upstream modules.
- `tools/frame_checkpoint.py`: optional completed-frame state serialization.
- `evaluation/`: explicit W2C trajectory metric implementations and CLI.

The unchanged EndoGSLAM modules are external dependencies. This keeps the release
small and preserves their source/license boundary. Existing file headers and the
applicable Gaussian-Splatting license text are retained; see [NOTICE](../NOTICE.md).

## Setup

Use Python 3.10 and a CUDA GPU. The observed execution environment used PyTorch
2.6.0+cu118 and torchvision 0.21.0+cu118. Install that pair using the
[official previous-version instructions](https://pytorch.org/get-started/previous-versions/):

```bash
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt
git clone https://github.com/Loping151/EndoGSLAM.git external/EndoGSLAM
git -C external/EndoGSLAM checkout 37b07fb90f216562b4bd27c4cea2c2fa8dc14e34
python tools/prepare_runtime.py --upstream external/EndoGSLAM
git clone --recursive https://github.com/ingra14m/depth-diff-gaussian-rasterization.git external/depth-rasterizer
git -C external/depth-rasterizer checkout 9055fcfdde3c08e0ed602ded03d4379ee90b8986
python -m pip install --no-build-isolation ./external/depth-rasterizer
```

Building the rasterizer requires a compatible CUDA toolkit and C++ compiler.
LPIPS initializes a CUDA network at import time and requires its pretrained
weight cache. The CUDA package/build and complete SLAM execution of this portable
release have not been tested in a fresh environment. `ENVIRONMENT_OBSERVED.json`
is an observation record, not an installation lockfile. OpenCV 4.11 is selected
in the requirements to avoid the observed OpenCV 5 / NumPy 1.x metadata conflict.

## Run

Supply the dataset root and sequence explicitly; input files are not bundled.
The expected prepared layouts are described in [DATA_FORMAT](../DATA_FORMAT.md).

```bash
python run.py --dataset c3vd --data-root /path/to/C3VD --sequence cecum_t1_b --show-config
python run.py --dataset c3vd --data-root /path/to/C3VD --sequence cecum_t1_b
python run.py --dataset scared --data-root /path/to/scared_c_640 --sequence dataset_1/keyframe_1
```

Use `--dataset-config` for a different calibration YAML and `--output` for an
output directory. The launcher preserves optimization settings from the selected
log configurations. The optional descriptor frontend is disabled, as in the
selected runs; MASt3R and its old workspace layout are not part of this release.
Optional completed-frame debug serialization and auto-resume are disabled in the
portable templates; native lightweight output remains enabled.

## Evaluation and provenance

The core stores W2C matrices: `x_c = R_cw x_w + t_cw`. The physical camera center
is `-R_cw.T @ t_cw`. The retained historical ATE implementation evaluates the W2C
translation column after rigid alignment and takes mean Euclidean error, not RMSE.
RPE uses complete W2C relative transforms and reports translation/rotation RMSE.

```bash
python evaluation/pose_metrics.py --gt gt_w2c.txt --est est_w2c.txt --delta 1 8
```

Inputs must already contain corresponding frames in millimetres. Delta refers
to positions in that supplied pose list; this script does not silently resample,
drop frames, change scale or infer a holdout split. The native RGB evaluation
helper is retained for compatibility; its MS-SSIM must not be relabelled as true
single-scale SSIM.

`SOURCE_MANIFEST.json` records source hashes and the one core import-path change.
`CONFIG_PROVENANCE.json` identifies the source configurations and packaging-only
changes. The historical C3VD log does not specify `reference_lag`; the current
source falls back to 1. The selected SCARED configuration explicitly uses 8.
This release does not claim byte-identical reproduction of historical C204
execution or of every reported experiment.
