from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.common.config import load_data_config
from src.common.paths import CROPS_DIR, FOLDS_CSV

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])

def train_transform(img_size: int, aug: dict, techniques: tuple = ()) -> transforms.Compose:
    steps = [
        transforms.RandomResizedCrop(img_size, scale=tuple(aug["scale"]), ratio=tuple(aug["ratio"])),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(aug["rotation"]),
        transforms.ColorJitter(
            brightness=aug["brightness"], contrast=aug["contrast"], saturation=aug["saturation"]
        ),
        ]
    if "blur" in techniques:
        blur = aug["blur"]
        steps.append(transforms.RandomApply(
            [transforms.GaussianBlur(blur["kernel"], sigma=tuple(blur["sigma"]))], p=blur["p"]
        ))
    steps += [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    if "cutout" in techniques:
        cut = aug["cutout"]
        # depois do Normalize, value=0 equivale à cor média do ImageNet
        steps.append(transforms.RandomErasing(
            p=cut["p"], scale=tuple(cut["scale"]), ratio=tuple(cut["ratio"]), value=0
        ))
    return transforms.Compose(steps)

@lru_cache(maxsize=1)
def pooled_samples() -> list[tuple[str, int]]:
    train, val = ImageFolder(CROPS_DIR / "train"), ImageFolder(CROPS_DIR / "val")
    if train.classes != val.classes:
        raise ValueError("As classes de train e val diferem")
    return train.samples + val.samples


def fold_dataset(split: str, cfg: dict, transform) -> ImageFolder:
    # Na validação cruzada, "val" é o subconjunto do treino do fold usado só para escolher a época
    # e "heldout" é o fold de fora, que só serve para reportar a métrica.
    if not FOLDS_CSV.exists():
        raise FileNotFoundError(f"{FOLDS_CSV.name} não encontrado. Rode python -m src.data.make_folds primeiro.")
    samples = pooled_samples()
    folds = pd.read_csv(FOLDS_CSV).set_index("stem")["fold"]
    fold_of = np.array([folds[Path(path).stem] for path, _ in samples])

    if split == "heldout":
        chosen = np.flatnonzero(fold_of == cfg["fold"])
    else:
        data = load_data_config()
        rest = np.flatnonzero(fold_of != cfg["fold"])
        train_idx, select_idx = train_test_split(
            rest,
            test_size=data.cv_select_frac,
            stratify=[samples[i][1] for i in rest],
            random_state=data.seed + cfg["fold"],
        )
        chosen = train_idx if split == "train" else select_idx

    subset = [samples[i] for i in sorted(chosen)]
    dataset = ImageFolder(CROPS_DIR / "train", transform=transform)
    dataset.samples = dataset.imgs = subset
    dataset.targets = [target for _, target in subset]
    return dataset


def build_dataset(split: str, cfg: dict, augment: Optional[bool] = None) -> ImageFolder:
    if augment is None:
        augment = split == "train"
    if augment:
        transform = train_transform(cfg["img_size"], cfg["augmentation"], tuple(cfg.get("aug", ())))
    else:
        transform = eval_transform(cfg["img_size"])
    if cfg.get("fold") is not None and split != "test":
        return fold_dataset(split, cfg, transform)
    return ImageFolder(CROPS_DIR / split, transform=transform)