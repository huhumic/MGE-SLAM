# Source and third-party notices

The `core/` directory contains the method implementation overlay on
[EndoGSLAM](https://github.com/Loping151/EndoGSLAM), pinned at
`37b07fb90f216562b4bd27c4cea2c2fa8dc14e34`. File-level authorship and license
headers are retained. Unchanged upstream modules are external dependencies;
`tools/prepare_runtime.py` verifies their hashes and combines them locally.

`core/utils/slam_external.py` contains code with an Inria/MPII
research/non-commercial license, whose full text is retained under `licenses/`.
The external depth Gaussian rasterizer uses the same class of license. Obtain
and install it separately; no extension source tree, compiled binary or model
weights are bundled here. Its pinned source is recorded in `DEPENDENCIES.json`.

No new project-wide license is assigned by this packaging step. The absence of
a repository-level license grant must not be interpreted as an MIT grant over
upstream material. Follow the applicable source-file and dependency terms.
