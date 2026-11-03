"""
Converte as anotações do CUB-200-2011 e do NABirds para o formato YOLO (classe única),
faz o split estratificado por pasta de origem e gera:
  - data/yolo/{images,labels}/{train,val,test}
  - data/yolo/data.yaml
  - data/splits.csv (reutilizado depois pela CNN de espécie)

Parâmetros em configs/data.yaml, caminhos em src/common/paths.py.

Uso, a partir da raiz do projeto:
    python -m src.data.build_yolo_dataset
"""
import csv
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image

from src.common.config import DataConfig, load_data_config
from src.common.paths import RAW_DIR, ROOT, SPLITS_CSV, YOLO_DIR
from src.common.seed import set_seed

# Valor fixo do padrão EXIF para a tag Orientation
EXIF_ORIENTATION_TAG = 274


def read_annotations(dataset_dir: Path) -> dict:
    """Junta images.txt e bounding_boxes.txt em {nome_do_arquivo_minusculo: (x, y, w, h)}."""
    id_to_name = {}
    for line in (dataset_dir / "images.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            img_id, rel_path = line.split(maxsplit=1)
            id_to_name[img_id] = Path(rel_path).name.lower()

    annotations = {}
    for line in (dataset_dir / "bounding_boxes.txt").read_text(encoding="utf-8").splitlines():
        if line.strip():
            img_id, *box = line.split()
            if img_id in id_to_name:
                annotations[id_to_name[img_id]] = tuple(float(v) for v in box)
    return annotations


def parse_folder(folder: str, dataset: str, aliases: dict[str, str]) -> tuple[str, str]:
    """'152_Annas_Hummingbird_F' -> ('Annas_Hummingbird', 'F'); no CUB o estágio é ''."""
    name = folder.split("_", 1)[1]
    stage = ""
    if dataset == "nabirds" and name[-2:] in ("_M", "_F"):
        stage, name = name[-1], name[:-2]
    return aliases.get(name, name), stage


def to_yolo(box: tuple, width: int, height: int):
    """(x, y, w, h) em pixels -> (cx, cy, w, h) normalizados. Retorna None se a caixa for inválida."""
    x, y, w, h = box
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(width), x + w), min(float(height), y + h)
    if x2 <= x1 or y2 <= y1:
        return None
    return (
        (x1 + x2) / 2 / width,
        (y1 + y2) / 2 / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def collect_samples(cfg: DataConfig) -> tuple[list[dict], dict]:
    samples, problems = [], defaultdict(list)
    for dataset in cfg.datasets:
        dataset_dir = RAW_DIR / dataset
        if not dataset_dir.is_dir():
            raise FileNotFoundError(
                f"Pasta não encontrada: {dataset_dir}. Mova os datasets para {RAW_DIR}."
            )
        annotations = read_annotations(dataset_dir)
        for class_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
            species, stage = parse_folder(class_dir.name, dataset, cfg.species_aliases)
            for img_path in sorted(class_dir.iterdir()):
                if img_path.suffix.lower() not in cfg.img_exts:
                    continue
                rel_path = img_path.relative_to(ROOT).as_posix()
                box = annotations.get(img_path.name.lower())
                if box is None:
                    problems["sem_bbox"].append(rel_path)
                    continue
                with Image.open(img_path) as im:
                    width, height = im.size
                    orientation = im.getexif().get(EXIF_ORIENTATION_TAG, 1)
                if orientation in (5, 6, 7, 8):
                    problems["exif_rotacionada"].append(rel_path)
                yolo_box = to_yolo(box, width, height)
                if yolo_box is None:
                    problems["bbox_invalida"].append(rel_path)
                    continue
                if box[0] < 0 or box[1] < 0 or box[0] + box[2] > width or box[1] + box[3] > height:
                    problems["bbox_fora_da_imagem_(cortada)"].append(rel_path)
                samples.append({
                    "dataset": dataset,
                    "source_class": class_dir.name,
                    "species": species,
                    "stage": stage,
                    "path": img_path,
                    "stem": f"{dataset}_{img_path.stem}",
                    "ext": img_path.suffix.lower(),
                    "width": width,
                    "height": height,
                    "box": box,
                    "yolo": yolo_box,
                })
    return samples, problems


def assign_splits(samples: list[dict], cfg: DataConfig) -> None:
    """Split estratificado: cada pasta de origem é dividida separadamente na mesma proporção."""
    rng = random.Random(cfg.seed)  # gerador local: o split não depende de outro uso do random global
    groups = defaultdict(list)
    for s in samples:
        groups[s["source_class"]].append(s)
    for items in groups.values():
        rng.shuffle(items)
        n_val = max(1, round(len(items) * cfg.split_ratios["val"]))
        n_test = max(1, round(len(items) * cfg.split_ratios["test"]))
        for i, s in enumerate(items):
            if i < n_val:
                s["split"] = "val"
            elif i < n_val + n_test:
                s["split"] = "test"
            else:
                s["split"] = "train"


def write_yolo(samples: list[dict], split_names: list[str]) -> None:
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)
    for split in split_names:
        (YOLO_DIR / "images" / split).mkdir(parents=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True)

    for s in samples:
        shutil.copy2(s["path"], YOLO_DIR / "images" / s["split"] / f"{s['stem']}{s['ext']}")
        cx, cy, bw, bh = s["yolo"]
        label_path = YOLO_DIR / "labels" / s["split"] / f"{s['stem']}.txt"
        label_path.write_text(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")

    data_yaml = {
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {0: "hummingbird"},
    }
    with open(YOLO_DIR / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)


def write_splits_csv(samples: list[dict]) -> None:
    fields = ["stem", "split", "dataset", "source_class", "species", "stage",
              "width", "height", "x", "y", "w", "h", "raw_path"]
    with open(SPLITS_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for s in samples:
            x, y, w, h = s["box"]
            writer.writerow({
                "stem": s["stem"], "split": s["split"], "dataset": s["dataset"],
                "source_class": s["source_class"], "species": s["species"], "stage": s["stage"],
                "width": s["width"], "height": s["height"], "x": x, "y": y, "w": w, "h": h,
                "raw_path": s["path"].relative_to(ROOT).as_posix(),
            })


def report(samples: list[dict], problems: dict, split_names: list[str]) -> None:
    print(f"\nImagens convertidas: {len(samples)}")
    counts = Counter(s["split"] for s in samples)
    for split in split_names:
        print(f"  {split}: {counts[split]}")
    print("\nPor espécie e split:")
    table = defaultdict(Counter)
    for s in samples:
        table[s["species"]][s["split"]] += 1
    for species, species_counts in sorted(table.items()):
        print(f"  {species:<28} " + "  ".join(f"{sp}={species_counts[sp]}" for sp in split_names))
    if problems:
        print("\nProblemas encontrados:")
        for kind, paths in problems.items():
            print(f"  {kind}: {len(paths)} (ex.: {paths[0]})")
    else:
        print("\nNenhum problema encontrado.")
    print(f"\ndata.yaml: {(YOLO_DIR / 'data.yaml').relative_to(ROOT).as_posix()}")
    print(f"splits.csv: {SPLITS_CSV.relative_to(ROOT).as_posix()}")


def main() -> None:
    cfg = load_data_config()
    set_seed(cfg.seed)
    split_names = list(cfg.split_ratios)

    samples, problems = collect_samples(cfg)
    assign_splits(samples, cfg)
    write_yolo(samples, split_names)
    write_splits_csv(samples)
    report(samples, problems, split_names)


if __name__ == "__main__":
    main()