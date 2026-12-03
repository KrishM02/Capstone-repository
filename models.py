"""
models.py
=========
PyTorch implementation of the two neural modules from the XDLTDS paper.

  1. LSTM-AE  – encoder (80→50) / RepeatVector / decoder (50→80), MSE loss
  2. AGRU     – 2 stacked GRUs (80→50) + additive attention + softmax

Changes vs. the previous version
--------------------------------
* Models take *flat* inputs (batch, n_features) and reshape internally, so no
  (N,1,F) copy of the dataset is ever materialised.
* seq_len > 1 splits the feature vector into `seq_len` time-steps
  (zero-padded). With seq_len == 1 (the old behaviour) the attention softmax
  runs over one element and is always 1.0, i.e. the attention layer was a no-op.
* The decoder now really uses a RepeatVector of the 50-d bottleneck (Table 2);
  the old decoder was fed the encoder's whole output sequence, so there was no
  bottleneck at all.
* Removed the unused XDLTDS wrapper (it ran the AE twice per forward pass).
"""

import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_device() -> torch.device:
    """MPS (Apple Silicon) → CUDA → CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = get_device()


# ═══════════════════════════════════════════════════════════════════════════════
#  1.  LSTM AutoEncoder
# ═══════════════════════════════════════════════════════════════════════════════

class LSTMAE(nn.Module):
    """
    Input  : (batch, n_features)           – flat
    forward: returns (reconstruction, target) both (batch, seq_len, step)
    encode : returns encoder sequence (batch, seq_len, 50) for the classifier
    """

    def __init__(self, n_features: int, seq_len: int = 1,
                 enc_h1: int = 80, enc_h2: int = 50):
        super().__init__()
        self.n_features = n_features
        self.seq_len = max(1, min(seq_len, n_features))
        self.step = math.ceil(n_features / self.seq_len)
        self.pad = self.step * self.seq_len - n_features
        self.latent_dim = enc_h2

        self.enc1 = nn.LSTM(self.step, enc_h1, batch_first=True)
        self.enc2 = nn.LSTM(enc_h1, enc_h2, batch_first=True)
        self.dec1 = nn.LSTM(enc_h2, enc_h2, batch_first=True)
        self.dec2 = nn.LSTM(enc_h2, enc_h1, batch_first=True)
        self.out = nn.Linear(enc_h1, self.step)

    def to_seq(self, x: torch.Tensor) -> torch.Tensor:
        if self.pad:
            x = F.pad(x, (0, self.pad))
        return x.reshape(x.shape[0], self.seq_len, self.step)

    def _encode_seq(self, xs: torch.Tensor) -> torch.Tensor:
        h, _ = self.enc1(xs)
        h, _ = self.enc2(F.relu(h))
        return F.relu(h)                                   # (B, T, 50)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xs = self.to_seq(x)
        enc = self._encode_seq(xs)
        latent = enc[:, -1]                                # (B, 50) bottleneck
        rep = latent.unsqueeze(1).repeat(1, self.seq_len, 1)   # RepeatVector
        d, _ = self.dec1(rep)
        d, _ = self.dec2(F.relu(d))
        return self.out(F.relu(d)), xs

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._encode_seq(self.to_seq(x))


# ═══════════════════════════════════════════════════════════════════════════════
#  2.  Attention-based GRU
# ═══════════════════════════════════════════════════════════════════════════════

class AdditiveAttention(nn.Module):
    """score_t = v·tanh(W h_t);  α = softmax(score);  context = Σ α_t h_t"""

    def __init__(self, hidden: int):
        super().__init__()
        self.W = nn.Linear(hidden, hidden)
        self.v = nn.Linear(hidden, 1, bias=False)

    def forward(self, H: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        a = F.softmax(self.v(torch.tanh(self.W(H))), dim=1)   # (B,T,1)
        return (a * H).sum(dim=1), a.squeeze(-1)


class AGRU(nn.Module):
    def __init__(self, input_size: int, n_classes: int,
                 gru_h1: int = 80, gru_h2: int = 50, dropout: float = 0.2):
        super().__init__()
        self.gru1 = nn.GRU(input_size, gru_h1, batch_first=True)
        self.gru2 = nn.GRU(gru_h1, gru_h2, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.attn = AdditiveAttention(gru_h2)
        self.fc = nn.Linear(gru_h2, n_classes)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h, _ = self.gru1(x)
        h, _ = self.gru2(F.relu(h))
        h = self.drop(F.relu(h))
        ctx, w = self.attn(h)
        return self.fc(ctx), w


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
