"""Loading the Kaggle files, the train/validation split and the PyTorch Dataset.

Loading follows the Session 6 packaging deck (slide 14).
The Dataset follows the TextDataset class of the course Twitter baseline notebook.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

TRAIN_COLUMNS = ["id", "keyword", "location", "text", "target"]
TEST_COLUMNS = ["id", "keyword", "location", "text"]


def load_data(data_path: str | Path, expected_columns: list[str] | None = None) -> pd.DataFrame:
    """Read one Kaggle CSV file and check that it has the expected columns."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}. See data/README.md.")

    df = pd.read_csv(data_path)

    if expected_columns is not None:
        missing = [col for col in expected_columns if col not in df.columns]
        if missing:
            raise ValueError(f"{data_path.name} is missing columns: {missing}")

    return df


def load_train_test(data_dir: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read data/train.csv and data/test.csv with their column checks."""
    data_dir = Path(data_dir)
    train = load_data(data_dir / "train.csv", TRAIN_COLUMNS)
    test = load_data(data_dir / "test.csv", TEST_COLUMNS)
    return train, test


def make_grouped_folds(df: pd.DataFrame, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    """Stratified folds where all copies of the same tweet text stay in one fold.

    Stratified: every fold keeps the class ratio of the whole data.
    Grouped by text: a duplicated tweet is never in training and validation at the same time.
    Returns a list of (train_positions, validation_positions).
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return list(splitter.split(df, y=df["target"], groups=df["text"]))


def make_split(df: pd.DataFrame, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """One 80/20 hold-out split: the first of the 5 grouped, stratified folds."""
    train_positions, val_positions = make_grouped_folds(df, n_splits=5, seed=seed)[0]
    return train_positions, val_positions


class TextDataset(Dataset):
    """Padded index sequences, their true lengths and (for training data) the labels."""

    def __init__(self, sequences: torch.Tensor, lengths: torch.Tensor, labels=None):
        self.sequences = sequences
        self.lengths = lengths
        # np.array copies the labels, so the tensor never points at read-only pandas memory
        self.labels = None if labels is None else torch.tensor(np.array(labels), dtype=torch.long)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        if self.labels is None:
            return self.sequences[idx], self.lengths[idx]
        return self.sequences[idx], self.lengths[idx], self.labels[idx]
