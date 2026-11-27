"""Fine-tuning a pretrained transformer encoder from Hugging Face for tweet classification.

Uses the Hugging Face transformers library (AutoTokenizer,
AutoModelForSequenceClassification, Trainer, TrainingArguments,
DataCollatorWithPadding) and datasets (Dataset.from_dict); settings not shown in the
course material follow the Hugging Face documentation (outside the course material).
"""

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from .metrics import classification_scores

def quiet_huggingface_logs() -> None:
    """Hide the libraries' progress bars and expected notices so the notebook output stays readable.

    The main notice hidden is that the new classification layer is randomly initialised,
    which is expected: that layer is what fine-tuning trains. Real errors are still raised.
    """
    import datasets
    import transformers
    from huggingface_hub.utils import disable_progress_bars

    transformers.logging.set_verbosity_error()
    transformers.utils.logging.disable_progress_bar()
    datasets.disable_progress_bars()
    disable_progress_bars()


MODEL_CHECKPOINTS = {
    "roberta": "roberta-base",          # pretrained on general English text
    "bertweet": "vinai/bertweet-base",  # same architecture size, pretrained on English tweets
}


def load_tokenizer(model_key: str):
    """Tokenizer of the pretrained model. BERTweet gets its tweet normalisation switched on."""
    checkpoint = MODEL_CHECKPOINTS[model_key]
    if model_key == "bertweet":
        return AutoTokenizer.from_pretrained(checkpoint, normalization=True)
    return AutoTokenizer.from_pretrained(checkpoint)


def token_lengths(tokenizer, texts: list[str]) -> np.ndarray:
    """Number of subword tokens of each text, including the special start and end tokens."""
    return np.array([len(tokenizer(text)["input_ids"]) for text in texts])


def make_hf_dataset(tokenizer, texts: list[str], max_length: int, labels=None) -> Dataset:
    """Tokenised Hugging Face Dataset. Padding is done per batch by DataCollatorWithPadding."""
    data = {"text": list(texts)}
    if labels is not None:
        data["labels"] = [int(label) for label in labels]
    dataset = Dataset.from_dict(data)
    dataset = dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )
    return dataset


def compute_metrics(eval_prediction) -> dict[str, float]:
    """F1 of class 1 (the Kaggle metric), precision, recall and accuracy from the logits."""
    logits, labels = eval_prediction
    predictions = np.argmax(logits, axis=-1)
    return classification_scores(labels, predictions)


def history_from_log(log_history: list[dict]) -> pd.DataFrame:
    """One row per epoch: training loss (logged during the epoch) and the evaluation
    loss and F1 on the training and validation sets (measured after the epoch)."""
    rows = {}
    for entry in log_history:
        if "epoch" not in entry:
            continue
        epoch = int(round(entry["epoch"]))
        row = rows.setdefault(epoch, {"epoch": epoch})
        if "loss" in entry:
            row["train_loss_running"] = entry["loss"]
        for key in ["eval_train_loss", "eval_train_f1", "eval_val_loss", "eval_val_f1",
                    "eval_val_precision", "eval_val_recall"]:
            if key in entry:
                row[key.replace("eval_", "")] = entry[key]
    return pd.DataFrame(sorted(rows.values(), key=lambda r: r["epoch"]))


def probabilities_from_logits(logits: np.ndarray) -> np.ndarray:
    """Softmax probability of class 1."""
    return torch.softmax(torch.tensor(logits), dim=1)[:, 1].numpy()


def fine_tune(
    model_key: str,
    train_texts: list[str],
    train_labels,
    val_texts: list[str],
    val_labels,
    test_texts: list[str],
    output_dir: str | Path,
    seed: int = 0,
    max_length: int = 128,
    epochs: int = 3,
    learning_rate: float = 2e-5,
    batch_size: int = 16,
    weight_decay: float = 0.01,
    warmup_share: float = 0.1,
) -> dict:
    """Fine-tune one pretrained model and return its history and probabilities.

    After every epoch the model is evaluated on the training and validation sets, and the
    epoch with the best validation F1 is restored at the end. Checkpoints are written to
    output_dir (git-ignored) and deleted before returning, so no weights stay on disk.
    Returns a dict with the history per epoch, the best epoch and the probability of
    class 1 for every validation and test tweet.
    """
    output_dir = Path(output_dir)
    tokenizer = load_tokenizer(model_key)
    train_dataset = make_hf_dataset(tokenizer, train_texts, max_length, train_labels)
    val_dataset = make_hf_dataset(tokenizer, val_texts, max_length, val_labels)
    test_dataset = make_hf_dataset(tokenizer, test_texts, max_length)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_CHECKPOINTS[model_key], num_labels=2)

    steps_per_epoch = int(np.ceil(len(train_dataset) / batch_size))
    warmup_steps = int(warmup_share * steps_per_epoch * epochs)

    args = TrainingArguments(
        output_dir=str(output_dir),
        learning_rate=learning_rate,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=64,
        num_train_epochs=epochs,
        weight_decay=weight_decay,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="val_f1",
        greater_is_better=True,
        seed=seed,
        data_seed=seed,
        report_to="none",
        dataloader_pin_memory=False,  # pinned memory is not supported on the Apple GPU (MPS)
        disable_tqdm=True,            # per-epoch results are printed from the history instead
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset={"train": train_dataset, "val": val_dataset},
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    history = history_from_log(trainer.state.log_history)
    best_epoch = int(history.loc[history["val_f1"].idxmax(), "epoch"])
    val_probs = probabilities_from_logits(trainer.predict(val_dataset).predictions)
    test_probs = probabilities_from_logits(trainer.predict(test_dataset).predictions)

    del trainer, model
    shutil.rmtree(output_dir, ignore_errors=True)
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    return {"history": history, "best_epoch": best_epoch, "val_probs": val_probs, "test_probs": test_probs}
