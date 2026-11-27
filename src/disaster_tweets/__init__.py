"""Reusable code for the Disaster Tweets assignment (IE AI-ML, Assignment 3).

The notebook imports from here: from disaster_tweets import <function>
"""

from .baseline import cross_validate_baseline, make_baseline, tune_C
from .data import (
    TEST_COLUMNS,
    TRAIN_COLUMNS,
    TextDataset,
    load_data,
    load_train_test,
    make_grouped_folds,
    make_split,
)
from .embeddings import build_embedding_matrix, load_glove_vectors
from .metrics import classification_scores
from .models import GRUClassifier
from .text import (
    OOV_INDEX,
    PAD_INDEX,
    build_input_texts,
    build_vocab,
    clean_text,
    clean_text_light,
    decode_keyword,
    encode_tokens,
    tokenize,
)

from .transformer import (
    MODEL_CHECKPOINTS,
    compute_metrics,
    fine_tune,
    history_from_log,
    load_tokenizer,
    quiet_huggingface_logs,
    token_lengths,
)
from .train import evaluate, fit, get_device, predict_proba, seed_all, train_one_epoch

__version__ = "0.1.0"
