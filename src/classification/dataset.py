from typing import Optional

from torchvision import transforms
from torchvision.datasets import ImageFolder

from src.common.paths import CROPS_DIR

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

def build_dataset(split: str, cfg: dict, augment: Optional[bool] = None) -> ImageFolder:
    if augment is None:
        augment = split == "train"
    if augment:
        transform = train_transform(cfg["img_size"], cfg["augmentation"], tuple(cfg.get("aug", ())))
    else:
        transform = eval_transform(cfg["img_size"])
    return ImageFolder(CROPS_DIR / split, transform=transform)