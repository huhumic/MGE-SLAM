# MGE-SLAM

Endoscopic RGB-D Gaussian SLAM with temporal tracking constraints and appearance–geometry mapping.

## Quick start

Requires Python 3.10, PyTorch 2.6.0 and CUDA. Follow the [installation guide](docs/USAGE.md#setup) to install dependencies and prepare the runtime.

```bash
python run.py --dataset c3vd --data-root /path/to/C3VD --sequence cecum_t1_b
python run.py --dataset scared --data-root /path/to/SCARED-C --sequence dataset_1/keyframe_1
```

See [data format](DATA_FORMAT.md) and [usage details](docs/USAGE.md) for dataset preparation, evaluation and configuration provenance.

## Code

- `core/`: Tracking, Mapping and dataset adapters.
- `configs/`: C3VD and SCARED-C configurations.
- `evaluation/`: W2C trajectory evaluation.

Built on [EndoGSLAM](https://github.com/Loping151/EndoGSLAM). See [third-party notices](NOTICE.md) for source and license terms.
