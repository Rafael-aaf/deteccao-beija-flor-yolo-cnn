"""Leitura e validação dos arquivos YAML em configs/."""
from dataclasses import dataclass
from typing import Optional

import yaml

from src.common.paths import CONFIGS_DIR

SPLIT_NAMES = {"train", "val", "test"}


def load_yaml(name: str) -> dict:
    """Lê configs/<name>.yaml e devolve um dict. Reutilizável por detector.yaml e classifier.yaml."""
    path = CONFIGS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Config não encontrada: {path}")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)

CLASSIFIER_METHODS = ("ce", "triplet", "triplet_hnm", "arcface")
AUG_TECHNIQUES = ("blur", "cutout", "oversample")

def load_classifier_config(
    method: Optional[str] = None,
    seed: Optional[int] = None,
    experiment: Optional[str] = None,
    aug: Optional[list[str]] = None,
    fold: Optional[int] = None,
) -> dict:
    cfg = load_yaml("classifier")
    cfg["method"] = method or cfg.get("method", "ce")
    if cfg["method"] not in CLASSIFIER_METHODS:
        raise ValueError(f"method deve ser um de {CLASSIFIER_METHODS}, recebido: {cfg['method']}")
    if seed is not None:
        cfg["seed"] = seed
    if aug:
        cfg["aug"] = list(aug)
        experiment = experiment or "dataaug_" + "_".join(aug)
    if fold is not None:
        folds = load_data_config().cv_folds
        if not 0 <= fold < folds:
            raise ValueError(f"fold deve estar entre 0 e {folds - 1}, recebido: {fold}")
        cfg["fold"] = fold
        experiment = experiment or "cv"
    if experiment:
        cfg["experiment"] = experiment
    return cfg


def classifier_run_name(cfg: dict) -> str:
    method = "" if cfg["method"] == "ce" else f"_{cfg['method']}"
    if cfg.get("experiment"):
        run_name = f"{cfg['name']}_{cfg['arch']}{method}_{cfg['experiment']}_seed{cfg['seed']}"
    else:
        run_name = f"{cfg['name']}_{cfg['arch']}{method}_{cfg['version']}"
    return run_name if cfg.get("fold") is None else f"{run_name}_fold{cfg['fold']}"

@dataclass(frozen=True)
class DataConfig:
    seed: int
    datasets: list[str]
    img_exts: frozenset[str]
    split_ratios: dict[str, float]
    species_aliases: dict[str, str]
    cv_folds: int
    cv_select_frac: float


def load_data_config() -> DataConfig:
    raw = load_yaml("data")

    ratios = {k: float(v) for k, v in raw["split_ratios"].items()}
    if set(ratios) != SPLIT_NAMES:
        raise ValueError(f"split_ratios deve ter exatamente as chaves {sorted(SPLIT_NAMES)}")
    if any(r <= 0 for r in ratios.values()):
        raise ValueError("Todas as proporções de split_ratios devem ser maiores que 0")
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"split_ratios deve somar 1.0, soma atual: {sum(ratios.values())}")
    cv = raw["cv"]
    if int(cv["folds"]) < 2 or not 0 < float(cv["select_frac"]) < 1:
        raise ValueError("cv.folds deve ser >= 2 e cv.select_frac deve estar entre 0 e 1")

    return DataConfig(
        seed=int(raw["seed"]),
        datasets=list(raw["datasets"]),
        img_exts=frozenset(ext.lower() for ext in raw["img_exts"]),
        split_ratios=ratios,
        species_aliases=dict(raw.get("species_aliases") or {}),
        cv_folds=int(cv["folds"]),
        cv_select_frac=float(cv["select_frac"]),
    )
