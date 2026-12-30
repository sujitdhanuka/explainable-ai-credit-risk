"""Load, clean and split the Polish companies bankruptcy data (UCI 365)."""
from pathlib import Path

import pandas as pd
from scipy.io import arff
from sklearn.model_selection import train_test_split

RATIOS = [f"Attr{i}" for i in range(1, 65)]


def load(folder) -> pd.DataFrame:
    """Stack the five files. `horizon` is the number of years before the outcome."""
    frames = []
    for i in range(1, 6):
        df = pd.DataFrame(arff.loadarff(Path(folder) / f"{i}year.arff")[0])
        df["class"] = df["class"].astype(int)
        df["horizon"] = 6 - i
        frames.append(df)
    return clean(pd.concat(frames, ignore_index=True))


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop repeated statements, which could otherwise sit in both train and test.

    The files list every bankrupt firm last, so the row number reveals the label.
    The index is reset here and must never be used as a feature.
    """
    return df.drop_duplicates(subset=RATIOS).reset_index(drop=True)


def split(df: pd.DataFrame, seed=42):
    """60/20/20 train, validation, test, stratified by class and horizon."""
    key = df["class"].astype(str) + "_" + df["horizon"].astype(str)
    train, rest = train_test_split(df, test_size=0.4, stratify=key, random_state=seed)
    valid, test = train_test_split(rest, test_size=0.5, stratify=key[rest.index], random_state=seed)
    return train, valid, test
