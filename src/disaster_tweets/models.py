"""Sequence model: embedding layer + bidirectional GRU + linear classifier.

Many-to-one recurrent model: the network reads the whole tweet and one output
is computed from the final hidden state (lecture 17, slides 26 to 28).
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence

from .text import PAD_INDEX


class GRUClassifier(nn.Module):
    """Embedding -> dropout -> bidirectional GRU -> [last forward ; last backward] -> dropout -> Linear.

    Returns logits of shape [B, num_classes]; CrossEntropyLoss applies the softmax.
    The GRU reads packed sequences, so it stops at each tweet's true length and the
    final hidden state is not computed over padding tokens (PyTorch documentation,
    torch.nn.utils.rnn.pack_padded_sequence; outside the course material).
    """

    def __init__(
        self,
        vocab_size: int,
        embed_dim: int = 100,
        hidden_dim: int = 64,
        num_classes: int = 2,
        dropout: float = 0.3,
        pretrained_embeddings: torch.Tensor | None = None,
    ):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_INDEX)
        if pretrained_embeddings is not None:
            if pretrained_embeddings.shape != (vocab_size, embed_dim):
                raise ValueError(
                    f"pretrained_embeddings has shape {tuple(pretrained_embeddings.shape)}, "
                    f"expected {(vocab_size, embed_dim)}"
                )
            # Starting point only: the vectors are still updated during training.
            self.embedding.weight.data.copy_(pretrained_embeddings)
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(embed_dim, hidden_dim, batch_first=True, bidirectional=True)
        self.output_dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, sequences: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding_dropout(self.embedding(sequences))       # [B, L, E]
        packed = pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        _, hidden = self.gru(packed)                                         # [2, B, H]
        last_forward = hidden[-2]                                            # read left to right
        last_backward = hidden[-1]                                           # read right to left
        combined = torch.cat([last_forward, last_backward], dim=1)           # [B, 2H]
        return self.fc(self.output_dropout(combined))                        # [B, num_classes]
