from pathlib import Path

import numpy as np
import pandas as pd
from torch.utils.data import Sampler

from src.common.paths import SPLITS_CSV

class PKBatchSampler(Sampler):
    def __init__(self, targets: list[int], classes_per_batch: int, samples_per_class: int, num_batches: int, seed: int):
        targets = np.asarray(targets)
        self.classes = np.unique(targets)
        self.indices = {c: np.flatnonzero(targets == c) for c in self.classes}
        self.classes_per_batch = classes_per_batch
        self.samples_per_class = samples_per_class
        self.num_batches = num_batches
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            batch = []
            for c in self.rng.choice(self.classes, self.classes_per_batch, replace=False):
                pool = self.indices[c]
                batch.extend(self.rng.choice(pool, self.samples_per_class, replace=len(pool) < self.samples_per_class).tolist())
            yield batch

    def stage_weights(samples: list[tuple[str, int]], stage: str, factor: float) -> list[float]:
        stages = pd.read_csv(SPLITS_CSV).set_index("stem")["stage"]
        return [factor if stages.get(Path(path).stem) == stage else 1.0 for path, _ in samples]