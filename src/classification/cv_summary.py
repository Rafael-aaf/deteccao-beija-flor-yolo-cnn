import argparse

import numpy as np
import pandas as pd

from src.classification.metrics import confusion_matrix, per_class_metrics
from src.common.config import (
    AUG_TECHNIQUES,
    CLASSIFIER_METHODS,
    classifier_run_name,
    load_classifier_config,
    load_data_config,
)
from src.common.paths import RUNS_DIR


def scores(df: pd.DataFrame, index: dict[str, int]) -> tuple[float, np.ndarray]:
    targets, preds = df["true"].map(index).to_numpy(), df["pred"].map(index).to_numpy()
    _, _, f1 = per_class_metrics(confusion_matrix(targets, preds, len(index)))
    return float((targets == preds).mean()), f1


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume a validação cruzada do classificador")
    parser.add_argument("--method", choices=CLASSIFIER_METHODS, help="sobrescreve o method do classifier.yaml")
    parser.add_argument("--seed", type=int, help="sobrescreve o seed do classifier.yaml")
    parser.add_argument("--experiment", help="nome do experimento, usado no run_name")
    parser.add_argument("--aug", nargs="+", choices=AUG_TECHNIQUES, help="técnicas de augmentation a ligar")
    parser.add_argument("--test", action="store_true", help="resume as avaliações no teste em vez dos folds de fora")
    args = parser.parse_args()
    tag = "test" if args.test else "fold"

    frames = []
    for fold in range(load_data_config().cv_folds):
        cfg = load_classifier_config(args.method, args.seed, args.experiment, args.aug, fold)
        path = RUNS_DIR / "classify" / classifier_run_name(cfg) / f"{tag}_predictions.csv"
        frames.append(pd.read_csv(path).assign(fold=fold))

    classes = sorted(set().union(*[frame["true"] for frame in frames]))
    index = {name: i for i, name in enumerate(classes)}
    accs, f1s = zip(*(scores(frame, index) for frame in frames))
    macros = [f1.mean() for f1 in f1s]

    for fold, (acc, macro) in enumerate(zip(accs, macros)):
        print(f"fold {fold}: acurácia {acc:.3f} | F1 macro {macro:.3f}")
    print(
        f"média: acurácia {np.mean(accs):.3f} (dp {np.std(accs, ddof=1):.3f}) | "
        f"F1 macro {np.mean(macros):.3f} (dp {np.std(macros, ddof=1):.3f})"
    )

    if tag == "fold":
        pooled = pd.concat(frames)
        acc, class_f1 = scores(pooled, index)
        stage_acc = pooled.groupby("stage")["correct"].mean()
        print(f"\nPrevisões dos folds juntas ({len(pooled)} imagens): acurácia {acc:.3f} | F1 macro {class_f1.mean():.3f}")
    else:
        class_f1 = np.mean(f1s, axis=0)
        stage_acc = pd.concat(frames).groupby(["fold", "stage"])["correct"].mean().groupby("stage").mean()
        print("\nMédia dos modelos dos folds:")

    print("\nF1 por espécie:")
    for name, value in zip(classes, class_f1):
        print(f"  {name:<28} {value:.3f}")
    print("\nAcurácia por estágio:")
    print(stage_acc.round(3).to_string())


if __name__ == "__main__":
    main()