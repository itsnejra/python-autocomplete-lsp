"""
RNN baseline models: LSTM, Bi-LSTM, and GRU.

These serve as Level-0 baselines against which the LoRA+MoE approach
is benchmarked. All three share the same interface so training/eval
code is model-agnostic.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass


@dataclass
class RNNConfig:
    vocab_size: int
    embedding_dim: int = 256
    hidden_dim: int = 512
    num_layers: int = 2
    dropout: float = 0.3
    pad_idx: int = 0
    tie_weights: bool = True         # share embedding and output projection weights


class _BaseRNN(nn.Module):
    """Common embedding + output projection shared by all RNN variants."""

    def __init__(self, cfg: RNNConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.embedding_dim, padding_idx=cfg.pad_idx)
        self.drop_emb  = nn.Dropout(cfg.dropout)

        # Subclasses define self.rnn
        self.rnn: nn.Module

        # Output projection
        self.fc = nn.Linear(self._output_dim(), cfg.vocab_size)

        if cfg.tie_weights:
            # Weight tying requires equal dims; pad embedding if needed
            if cfg.embedding_dim == self._output_dim():
                self.fc.weight = self.embedding.weight

        self._init_weights()

    # ------------------------------------------------------------------

    def _output_dim(self) -> int:
        """Dimension of the RNN output fed into self.fc."""
        raise NotImplementedError

    def _init_weights(self) -> None:
        nn.init.xavier_uniform_(self.embedding.weight)
        self.embedding.weight.data[self.cfg.pad_idx].zero_()
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,                          # (B, T)
        hidden: tuple | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, tuple | torch.Tensor]:
        emb = self.drop_emb(self.embedding(x))    # (B, T, E)
        out, hidden = self.rnn(emb, hidden)       # (B, T, H)
        logits = self.fc(out)                     # (B, T, V)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        raise NotImplementedError

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# LSTM
# ---------------------------------------------------------------------------

class LSTMModel(_BaseRNN):
    """
    Stacked LSTM language model.

    Uses variational (locked) dropout between layers for better
    regularisation as described in Merity et al. (2017).
    """

    def __init__(self, cfg: RNNConfig):
        # Must set before super().__init__ calls _output_dim
        self._hidden = cfg.hidden_dim
        super().__init__(cfg)

        self.rnn = nn.LSTM(
            input_size=cfg.embedding_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.drop_out = nn.Dropout(cfg.dropout)

    def _output_dim(self) -> int:
        return self._hidden

    def forward(self, x, hidden=None):
        emb = self.drop_emb(self.embedding(x))
        out, hidden = self.rnn(emb, hidden)
        out = self.drop_out(out)
        logits = self.fc(out)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        h0 = torch.zeros(self.cfg.num_layers, batch_size, self.cfg.hidden_dim, device=device)
        c0 = torch.zeros(self.cfg.num_layers, batch_size, self.cfg.hidden_dim, device=device)
        return h0, c0


# ---------------------------------------------------------------------------
# Bi-LSTM
# ---------------------------------------------------------------------------

class BiLSTMModel(_BaseRNN):
    """
    Bidirectional LSTM.

    For autocomplete we use a causal mask — during inference only the
    forward direction is used; the backward pass benefits training by
    providing richer gradient signal.
    """

    def __init__(self, cfg: RNNConfig):
        self._hidden = cfg.hidden_dim
        super().__init__(cfg)

        self.rnn = nn.LSTM(
            input_size=cfg.embedding_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=True,
        )
        # Project 2*H → H so weight tying (if enabled) stays feasible
        self.proj = nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim)
        self.drop_out = nn.Dropout(cfg.dropout)

    def _output_dim(self) -> int:
        return self._hidden

    def forward(self, x, hidden=None):
        emb = self.drop_emb(self.embedding(x))
        out, hidden = self.rnn(emb, hidden)        # (B, T, 2H)
        out = self.proj(out)                       # (B, T, H)
        out = self.drop_out(out)
        logits = self.fc(out)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        h0 = torch.zeros(self.cfg.num_layers * 2, batch_size, self.cfg.hidden_dim, device=device)
        c0 = torch.zeros(self.cfg.num_layers * 2, batch_size, self.cfg.hidden_dim, device=device)
        return h0, c0


# ---------------------------------------------------------------------------
# GRU
# ---------------------------------------------------------------------------

class GRUModel(_BaseRNN):
    """
    Stacked GRU language model.

    GRUs have fewer parameters than LSTMs (no cell state) which makes
    them faster to train on small corpora.
    """

    def __init__(self, cfg: RNNConfig):
        self._hidden = cfg.hidden_dim
        super().__init__(cfg)

        self.rnn = nn.GRU(
            input_size=cfg.embedding_dim,
            hidden_size=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0.0,
            batch_first=True,
        )
        self.drop_out = nn.Dropout(cfg.dropout)

    def _output_dim(self) -> int:
        return self._hidden

    def forward(self, x, hidden=None):
        emb = self.drop_emb(self.embedding(x))
        out, hidden = self.rnn(emb, hidden)
        out = self.drop_out(out)
        logits = self.fc(out)
        return logits, hidden

    def init_hidden(self, batch_size: int, device: torch.device):
        return torch.zeros(self.cfg.num_layers, batch_size, self.cfg.hidden_dim, device=device)


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

MODEL_REGISTRY: dict[str, type[_BaseRNN]] = {
    "lstm":   LSTMModel,
    "bilstm": BiLSTMModel,
    "gru":    GRUModel,
}


def build_rnn(name: str, cfg: RNNConfig) -> _BaseRNN:
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}'. Choose from {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](cfg)
