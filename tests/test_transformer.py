import numpy as np

from disaster_tweets import compute_metrics, history_from_log


def test_compute_metrics_uses_argmax_of_logits_and_class_1_f1():
    logits = np.array([[0.1, 2.0], [3.0, 0.0], [0.0, 1.0], [2.0, 1.0]])  # predicts 1, 0, 1, 0
    labels = np.array([1, 0, 0, 1])
    scores = compute_metrics((logits, labels))
    assert scores["precision"] == 0.5
    assert scores["recall"] == 0.5
    assert scores["f1"] == 0.5


def test_history_from_log_gives_one_row_per_epoch():
    log = [
        {"loss": 0.6, "epoch": 1.0},
        {"eval_train_loss": 0.5, "eval_train_f1": 0.7, "epoch": 1.0},
        {"eval_val_loss": 0.55, "eval_val_f1": 0.68, "eval_val_precision": 0.7, "eval_val_recall": 0.66, "epoch": 1.0},
        {"loss": 0.4, "epoch": 2.0},
        {"eval_train_loss": 0.3, "eval_train_f1": 0.85, "epoch": 2.0},
        {"eval_val_loss": 0.5, "eval_val_f1": 0.75, "eval_val_precision": 0.8, "eval_val_recall": 0.7, "epoch": 2.0},
        {"train_runtime": 10.0},
    ]
    history = history_from_log(log)
    assert list(history["epoch"]) == [1, 2]
    assert list(history["val_f1"]) == [0.68, 0.75]
    assert list(history["train_loss_running"]) == [0.6, 0.4]
