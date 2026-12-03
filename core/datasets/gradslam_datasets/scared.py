"""Manifest-backed SCARED D8/D9 dataset for the frozen external runs."""
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from .basedataset import GradSLAMDataset


class ScaredDataset(GradSLAMDataset):
    def __init__(self, config_dict, basedir, sequence, train_or_test="all", **kwargs):
        self.input_folder = os.path.join(basedir, sequence)
        self.mode = train_or_test
        root = Path(self.input_folder)
        manifest_path = root / "PREPARATION_MANIFEST.json"
        if not manifest_path.is_file():
            raise ValueError(f"Missing SCARED manifest: {manifest_path}")
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("complete") is not True:
            raise ValueError(f"Incomplete SCARED scene: {sequence}")
        records = self.manifest.get("records", [])
        if len(records) != self.manifest.get("expected_frames"):
            raise ValueError(f"SCARED manifest count mismatch: {sequence}")
        compact_root = root.parents[1]
        self._colors = [str((compact_root / item["rgb"]).resolve()) for item in records]
        self._depths = [str((compact_root / item["depth"]).resolve()) for item in records]
        with np.load(root / "camera_metadata.npz") as metadata:
            self._poses = np.asarray(metadata["poses"], dtype=np.float64)
            k = np.asarray(metadata["K_320"], dtype=np.float64)
        if self._poses.shape != (len(records), 4, 4):
            raise ValueError(f"SCARED pose count mismatch: {sequence}")
        # Keep the online SLAM geometry in millimetres, matching the C3VD
        # operating scale and the tracking/mapping hyperparameters.
        # Keep mapping and held-out cameras in one world frame. The base class
        # otherwise normalizes each split after selection, so a 7::8 test split
        # is anchored at frame 7 while the mapping split is anchored at frame 0.
        pose0_inv = np.linalg.inv(self._poses[0])
        self._poses = np.einsum("ij,njk->nik", pose0_inv, self._poses)
        kwargs["relative_pose"] = False
        cfg = dict(config_dict)
        camera = dict(cfg.get("camera_params", {}))
        rgb_grid = self.manifest.get("rgb_grid", [320, 256])
        if (
            not isinstance(rgb_grid, list)
            or len(rgb_grid) != 2
            or any(not isinstance(value, int) or value <= 0 for value in rgb_grid)
        ):
            raise ValueError(f"Invalid SCARED rgb_grid: {rgb_grid!r}")
        image_width, image_height = rgb_grid
        depth_scale = float(self.manifest.get("depth_scale", 128.0))
        camera.update(
            image_height=image_height, image_width=image_width,
            fx=float(k[0, 0]), fy=float(k[1, 1]),
            cx=float(k[0, 2]), cy=float(k[1, 2]),
            png_depth_scale=depth_scale, crop_edge=0)
        cfg["camera_params"] = camera
        self.eval_stride = int(cfg.get("eval_stride", 5))
        self.eval_offset = int(cfg.get("eval_offset", self.eval_stride - 1))
        super().__init__(cfg, **kwargs)

    def get_filepaths(self):
        missing = [path for path in self._colors + self._depths if not Path(path).is_file()]
        if missing:
            raise ValueError(f"Missing SCARED frame file: {missing[0]}")
        return list(self._colors), list(self._depths), None

    def load_poses(self):
        return [torch.from_numpy(pose).float() for pose in self._poses]

    def train_test_split(self, stride):
        all_indices = list(range(self.start, self.end, stride))
        eval_indices = [i for i in all_indices if i % self.eval_stride == self.eval_offset]
        if self.mode == "test":
            selected = eval_indices
        elif self.mode == "train":
            eval_set = set(eval_indices)
            selected = [i for i in all_indices if i not in eval_set]
        else:
            selected = all_indices
        self.color_paths = [self.color_paths[i] for i in selected]
        self.depth_paths = [self.depth_paths[i] for i in selected]
        self.poses = [self.poses[i] for i in selected]
        self.retained_inds = torch.as_tensor(selected, dtype=torch.long)
