"""
models.py
----------
Neural-network architectures used in the paper.

Two networks are exposed:
    - DQN   : the baseline (CNN + FC), reproducing the comparison
              network used in the paper's experiments.
    - DTQN  : the proposed model (CNN -> Transformer encoder -> FC).

Both consume a state tensor of shape (B, FRAME_STACK, 84, 84) and
output Q-values of shape (B, N_ACTIONS).
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from config import cfg


# =====================================================================
# 1.  Convolutional feature extractor  (paper Fig.4)
# =====================================================================
class CNNFeatureExtractor(nn.Module):
    """
    Three Conv layers, strided (no pooling):
        Conv1 :  k=8  s=4  out_channels=32     -> 20x20x32
        Conv2 :  k=4  s=2  out_channels=64     ->  9x9x64
        Conv3 :  k=3  s=1  out_channels=64     ->  7x7x64
        Flatten                                -> 3136
    """
    def __init__(self, in_channels: int = 1):
        super().__init__()
        f1, f2, f3 = cfg.CNN_FILTERS
        k1, k2, k3 = cfg.CNN_KERNELS
        s1, s2, s3 = cfg.CNN_STRIDES

        self.conv1 = nn.Conv2d(in_channels, f1, kernel_size=k1, stride=s1)
        self.conv2 = nn.Conv2d(f1, f2, kernel_size=k2, stride=s2)
        self.conv3 = nn.Conv2d(f2, f3, kernel_size=k3, stride=s3)

        self.output_dim = cfg.CNN_FEATURE_DIM   # 7*7*64

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, 1, 84, 84)   -- single frame
        Returns : (B, 3136)
        """
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        return x.flatten(start_dim=1)


# =====================================================================
# 2.  Sinusoidal positional encoding
# =====================================================================
class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int = 16):
        super().__init__()
        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # Avoid divide-by-zero when embed_dim is huge - safe formulation
        div_term = torch.exp(torch.arange(0, embed_dim, 2).float()
                             * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        # (1, max_len, embed_dim)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, embed_dim)
        return x + self.pe[:, : x.size(1)]


# =====================================================================
# 3.  Transformer encoder block (paper Fig.5)
# =====================================================================
class TransformerEncoder(nn.Module):
    """
    Stack of vanilla Transformer-encoder layers.
    Embedding dim = CNN feature dim = 3136 (paper Table 2).
    """
    def __init__(self,
                 embed_dim:  int = cfg.TRANSFORMER_EMBED_DIM,
                 num_heads:  int = cfg.TRANSFORMER_NUM_HEADS,
                 ffn_dim:    int = cfg.TRANSFORMER_FFN_DIM,
                 num_layers: int = cfg.TRANSFORMER_NUM_LAYERS,
                 dropout:    float = cfg.TRANSFORMER_DROPOUT,
                 max_len:    int = cfg.FRAME_STACK):
        super().__init__()

        self.pos_encoder = PositionalEncoding(embed_dim, max_len=max_len)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="relu",
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (B, L=FRAME_STACK, embed_dim)
        Returns : (B, embed_dim)  -- representation of the latest frame
        """
        x = self.pos_encoder(x)
        h = self.encoder(x)
        # Use the *last* token (most recent frame) as the encoded state H_t
        return h[:, -1, :]


# =====================================================================
# 4.  Deep Transformer Q-Network  (proposed model)
# =====================================================================
class DTQN(nn.Module):
    """
    CNN per-frame -> Transformer over the frame sequence -> FC -> Q(s,a)
    """
    def __init__(self,
                 frame_stack: int = cfg.FRAME_STACK,
                 n_actions:   int = cfg.N_ACTIONS):
        super().__init__()
        self.frame_stack = frame_stack

        # The same CNN is applied to every frame (weight sharing)
        self.cnn = CNNFeatureExtractor(in_channels=1)

        self.transformer = TransformerEncoder()

        self.fc = nn.Sequential(
            nn.Linear(cfg.TRANSFORMER_EMBED_DIM, cfg.FC_HIDDEN),
            nn.ReLU(),
            nn.Linear(cfg.FC_HIDDEN, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        state : (B, k=FRAME_STACK, 84, 84)
        Returns Q-values: (B, n_actions)
        """
        B, K, H, W = state.shape
        # Process every frame through the CNN
        # Flatten to (B*K, 1, H, W) so the conv layers see one frame at a time
        x = state.view(B * K, 1, H, W)
        feats = self.cnn(x)                       # (B*K, 3136)
        feats = feats.view(B, K, -1)              # (B, K, 3136)

        h = self.transformer(feats)               # (B, 3136)
        q = self.fc(h)                            # (B, n_actions)
        return q


# =====================================================================
# 5.  Baseline DQN  (CNN only - same conv stack, no Transformer)
# =====================================================================
class DQN(nn.Module):
    """
    Classic Mnih-style DQN used as the baseline in the paper.
    The input is the full stacked-frame tensor fed straight to the CNN
    (channels = frame_stack).
    """
    def __init__(self,
                 frame_stack: int = cfg.FRAME_STACK,
                 n_actions:   int = cfg.N_ACTIONS):
        super().__init__()
        # In the baseline, all stacked frames are treated as channels.
        self.cnn = CNNFeatureExtractor(in_channels=frame_stack)

        self.fc = nn.Sequential(
            nn.Linear(cfg.CNN_FEATURE_DIM, cfg.FC_HIDDEN),
            nn.ReLU(),
            nn.Linear(cfg.FC_HIDDEN, n_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        feats = self.cnn(state)              # (B, 3136)
        return self.fc(feats)


# =====================================================================
# Convenience model factory
# =====================================================================
def build_model(name: str) -> nn.Module:
    """Returns an *un-initialised* model on cfg.DEVICE."""
    name = name.lower()
    if name == "dtqn":
        net = DTQN()
    elif name == "dqn":
        net = DQN()
    else:
        raise ValueError(f"Unknown model: {name}")
    return net.to(cfg.DEVICE)


# Quick self-test ------------------------------------------------------
if __name__ == "__main__":
    bsz = 4
    dummy = torch.zeros(bsz, cfg.FRAME_STACK, cfg.RESIZED_DIM, cfg.RESIZED_DIM)
    print("\n=== DQN ===")
    m = DQN()
    print(m)
    print("Output shape:", m(dummy).shape)
    print("\n=== DTQN ===")
    m = DTQN()
    print(m)
    print("Output shape:", m(dummy).shape)
    n_params = sum(p.numel() for p in m.parameters())
    print(f"#params (DTQN): {n_params/1e6:.2f}M")
