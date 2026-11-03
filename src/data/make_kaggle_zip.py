import zipfile

from src.common.paths import CONFIGS_DIR, DATA_DIR, ROOT, YOLO_DIR


def main() -> None:
    if not YOLO_DIR.exists():
        raise FileNotFoundError(
            f"{YOLO_DIR.relative_to(ROOT).as_posix()} não existe. "
            "Rode python -m src.data.build_yolo_dataset primeiro."
        )

    zip_path = DATA_DIR / "kaggle_upload.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:
        for path in sorted(YOLO_DIR.rglob("*")):
            if path.is_file():
                z.write(path, path.relative_to(DATA_DIR).as_posix())
        z.write(CONFIGS_DIR / "detector.yaml", "detector.yaml")

    size_mb = zip_path.stat().st_size / 1e6
    print(f"{zip_path.relative_to(ROOT).as_posix()}: {size_mb:.0f} MB")


if __name__ == "__main__":
    main()