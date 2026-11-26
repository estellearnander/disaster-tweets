import numpy as np
import torch

from disaster_tweets import GRUClassifier, build_embedding_matrix, load_glove_vectors


def test_gru_returns_logits_of_shape_batch_by_2():
    model = GRUClassifier(vocab_size=50, embed_dim=8, hidden_dim=4)
    sequences = torch.randint(2, 50, (5, 12))
    lengths = torch.tensor([12, 7, 3, 1, 9])
    logits = model(sequences, lengths)
    assert logits.shape == (5, 2)


def test_gru_ignores_padding():
    torch.manual_seed(0)
    model = GRUClassifier(vocab_size=20, embed_dim=8, hidden_dim=4).eval()
    short = torch.tensor([[5, 6, 7, 0, 0]])
    long = torch.tensor([[5, 6, 7, 0, 0, 0, 0, 0, 0, 0]])
    length = torch.tensor([3])
    with torch.no_grad():
        assert torch.allclose(model(short, length), model(long, length), atol=1e-6)


def test_embedding_matrix_uses_glove_and_zero_pad(tmp_path):
    glove_file = tmp_path / "glove.txt"
    glove_file.write_text("fire 1 2 3\n<url> 4 5 6\nother 7 8 9\n", encoding="utf-8")
    vocab = {"<PAD>": 0, "<OOV>": 1, "fire": 2, "url": 3, "unseen": 4}

    vectors = load_glove_vectors(glove_file, set(vocab))
    matrix, n_found = build_embedding_matrix(vocab, vectors, embed_dim=3)

    assert matrix.shape == (5, 3)
    assert n_found == 2                               # "fire" and "url" (via "<url>")
    assert np.allclose(matrix[2].numpy(), [1, 2, 3])
    assert np.allclose(matrix[3].numpy(), [4, 5, 6])
    assert np.allclose(matrix[0].numpy(), 0.0)
    assert "other" not in vectors                     # only requested words are kept
