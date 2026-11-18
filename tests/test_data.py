import pandas as pd
import pytest

from disaster_tweets import TRAIN_COLUMNS, load_data


def test_load_data_reads_csv_with_expected_columns(tmp_path):
    df = pd.DataFrame(
        {"id": [1], "keyword": ["fire"], "location": [None], "text": ["Forest fire"], "target": [1]}
    )
    path = tmp_path / "train.csv"
    df.to_csv(path, index=False)

    result = load_data(path, TRAIN_COLUMNS)

    assert list(result.columns) == TRAIN_COLUMNS
    assert len(result) == 1


def test_load_data_raises_on_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "does_not_exist.csv")


def test_load_data_raises_on_missing_column(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": [1], "text": ["hi"]}).to_csv(path, index=False)

    with pytest.raises(ValueError):
        load_data(path, TRAIN_COLUMNS)



def test_make_split_keeps_duplicate_texts_on_one_side():
    from disaster_tweets import make_split

    # 50 different texts, each appearing twice with the same label; labels alternate 0/1
    texts = [f"tweet {i // 2}" for i in range(100)]
    targets = [(i // 2) % 2 for i in range(100)]
    df = pd.DataFrame({"text": texts, "target": targets})

    train_pos, val_pos = make_split(df, seed=42)

    train_texts = set(df.iloc[train_pos]["text"])
    val_texts = set(df.iloc[val_pos]["text"])
    assert train_texts.isdisjoint(val_texts)
    assert len(train_pos) + len(val_pos) == len(df)
    assert 15 <= len(val_pos) <= 25  # about 20%
