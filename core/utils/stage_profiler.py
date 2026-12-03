import json
import os
import time
from collections import defaultdict

import torch


class StageProfiler:
    """Opt-in synchronized stage profiler; synchronization adds overhead."""

    def __init__(self, enabled=False):
        self.enabled = bool(enabled)
        self.active = None
        self.started = None
        self.times = defaultdict(list)
        self.wall_started = time.perf_counter()
        if self.enabled and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    @staticmethod
    def synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start(self, name):
        if not self.enabled:
            return
        if self.active is not None:
            raise RuntimeError(f"stage {self.active} is still active")
        self.synchronize()
        self.active = name
        self.started = time.perf_counter()

    def stop(self, name):
        if not self.enabled:
            return
        if self.active != name:
            raise RuntimeError(f"stopping {name} while {self.active} is active")
        self.synchronize()
        self.times[name].append(time.perf_counter() - self.started)
        self.active = None
        self.started = None

    def write(self, path, frames):
        if not self.enabled:
            return
        self.synchronize()
        wall = time.perf_counter() - self.wall_started
        stages = {}
        for name, values in self.times.items():
            total = float(sum(values))
            stages[name] = {
                "count": len(values),
                "total_s": total,
                "mean_s": total / len(values),
                "wall_fraction": total / wall if wall else 0.0,
            }
        payload = {
            "synchronized_cuda": True,
            "processed_frames": int(frames),
            "wall_s": wall,
            "fps": float(frames) / wall if wall else 0.0,
            "stages": stages,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated() if torch.cuda.is_available() else 0,
            "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved() if torch.cuda.is_available() else 0,
            "memory_scope": "PyTorch allocator in this process; excludes other processes",
        }
        tmp = str(path) + ".part"
        with open(tmp, "w") as handle:
            json.dump(payload, handle, indent=2)
            handle.write("\n")
        os.replace(tmp, path)
