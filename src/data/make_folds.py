import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.common.config import load_data_config
from src.common.paths import FOLDS_CSV, ROOT, SPLITS_CSV


def main() -> None:
    cfg = load_data_config()
    df = pd.read_csv(SPLITS_CSV)
    pool = df[df["split"].isin(["train", "val"])][["stem", "species", "stage"]].reset_index(drop=True)
    pool["fold"] = -1

    splitter = StratifiedKFold(n_splits=cfg.cv_folds, shuffle=True, random_state=cfg.seed)
    for fold, (_, held) in enumerate(splitter.split(pool, pool["species"])):
        pool.loc[held, "fold"] = fold

    pool[["stem", "species", "fold"]].to_csv(FOLDS_CSV, index=False)
    print(f"{len(pool)} imagens (train + val) em {cfg.cv_folds} folds: {FOLDS_CSV.relative_to(ROOT).as_posix()}")
    print("\nPor espécie e fold:")
    print(pd.crosstab(pool["species"], pool["fold"]).to_string())
    print("\nPor estágio e fold:")
    print(pd.crosstab(pool["stage"].fillna("sem_estagio"), pool["fold"]).to_string())


if __name__ == "__main__":
    main()