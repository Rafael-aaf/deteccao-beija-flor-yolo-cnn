import shutil

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from src.classification.preprocessing import square_crop
from src.common.config import load_yaml
from src.common.paths import CROPS_DIR, ROOT, SPLITS_CSV


def main() -> None:
    crop_cfg = load_yaml("classifier")["crop"]
    df = pd.read_csv(SPLITS_CSV)

    if CROPS_DIR.exists():
        shutil.rmtree(CROPS_DIR)

    for row in tqdm(df.itertuples(), total=len(df)):
        with Image.open(ROOT / row.raw_path) as src:
            image = ImageOps.exif_transpose(src).convert("RGB")
        box = (row.x, row.y, row.x + row.w, row.y + row.h)
        crop = square_crop(image, box, crop_cfg["margin"], crop_cfg["max_side"])

        out_dir = CROPS_DIR / row.split / row.species
        out_dir.mkdir(parents=True, exist_ok=True)
        crop.save(out_dir / f"{row.stem}.jpg", quality=95)

    print(f"{len(df)} recortes salvos em {CROPS_DIR.relative_to(ROOT).as_posix()}")
    print(df.groupby("split").size().to_string())


if __name__ == "__main__":
    main()