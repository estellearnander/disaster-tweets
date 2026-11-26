"""Pretrained GloVe word vectors (Twitter, 100 dimensions).

GloVe: Pennington, Socher and Manning (2014), https://nlp.stanford.edu/projects/glove/
(outside the course material). Pretrained embeddings are the course's suggested
option for small projects (lecture 18, slide 12).
"""

from pathlib import Path

import numpy as np
import torch

from .text import PAD_INDEX

# The Twitter GloVe corpus replaced links and mentions with these tokens,
# so our placeholder words are looked up under the GloVe spelling.
GLOVE_ALIASES = {"url": "<url>", "user": "<user>"}


def load_glove_vectors(glove_path: str | Path, words: set[str]) -> dict[str, np.ndarray]:
    """Read the GloVe text file and keep only the vectors of the requested words.

    Each line is "word v1 v2 ... vD". Keeping only the needed words keeps memory small.
    """
    glove_path = Path(glove_path)
    if not glove_path.exists():
        raise FileNotFoundError(f"GloVe file not found: {glove_path}. See data/README.md.")

    wanted = set(words) | {GLOVE_ALIASES[w] for w in words if w in GLOVE_ALIASES}
    vectors = {}
    with open(glove_path, encoding="utf-8") as f:
        for line in f:
            word, rest = line.split(" ", 1)
            if word in wanted:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    return vectors


def glove_lookup(word: str, vectors: dict[str, np.ndarray]) -> np.ndarray | None:
    """Vector of a word, using the GloVe spelling of our placeholder tokens."""
    if word in vectors:
        return vectors[word]
    alias = GLOVE_ALIASES.get(word)
    if alias is not None and alias in vectors:
        return vectors[alias]
    return None


def build_embedding_matrix(
    vocab: dict[str, int], vectors: dict[str, np.ndarray], embed_dim: int, seed: int = 42
) -> tuple[torch.Tensor, int]:
    """Matrix of shape [vocab size, embed_dim] to initialise the embedding layer.

    Words found in GloVe get their GloVe vector. Words not found get small random
    vectors with the same spread as the GloVe vectors, so they start on the same scale.
    The <PAD> row is all zeros. Returns the matrix and the number of words found.
    """
    found = {word: glove_lookup(word, vectors) for word in vocab}
    found = {word: vec for word, vec in found.items() if vec is not None}

    if found:
        scale = float(np.std(np.stack(list(found.values()))))
    else:
        scale = 0.1

    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, scale, size=(len(vocab), embed_dim)).astype(np.float32)
    for word, index in vocab.items():
        if word in found:
            matrix[index] = found[word]
    matrix[PAD_INDEX] = 0.0
    return torch.tensor(matrix), len(found)
