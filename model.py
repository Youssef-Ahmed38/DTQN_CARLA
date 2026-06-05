import torch
import torch.nn as nn
import torch.nn.functional as F

# -------- CNN Feature Extractor --------
class CNNEncoder(nn.Module):
    def __init__(self):
        super(CNNEncoder, self).__init__()

        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(32, 32, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=1)

        self.pool = nn.AdaptiveAvgPool2d((7, 7))

    def forward(self, x):
        x = F.relu(self.conv1(x))  
        x = F.relu(self.conv2(x))  
        x = F.relu(self.conv3(x))   

        x = self.pool(x)            #   (64, 7, 7)

        x = x.view(x.size(0), -1)   # -> (batch, 3136)
        return x


# -------- Transformer Block --------
class TransformerBlock(nn.Module):
    def __init__(self, input_dim=3136, nhead=4):
        super(TransformerBlock, self).__init__()

        self.embedding = nn.Linear(input_dim, 512)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=512,
            nhead=nhead,
            dim_feedforward=512,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, x_seq):
        # x_seq: (batch, seq_len, 3136)

        x = self.embedding(x_seq)        # -> (batch, seq, 512)
        x = self.transformer(x)          # -> (batch, seq, 512)

        return x[:, -1, :]               # last timestep


# -------- DTQN Network --------
class DTQN(nn.Module):
    def __init__(self, action_size=9):
        super(DTQN, self).__init__()

        self.cnn = CNNEncoder()
        self.transformer = TransformerBlock()

        self.fc = nn.Sequential(
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, action_size)
        )

    def forward(self, state_seq):
        # state_seq: (batch, seq, 4, 84, 84)

        batch, seq, c, h, w = state_seq.shape

        state_seq = state_seq.view(batch * seq, c, h, w)

        features = self.cnn(state_seq)  
        # -> (batch*seq, 3136)

        features = features.view(batch, seq, -1)  
        # -> (batch, seq, 3136)

        x = self.transformer(features)
        q = self.fc(x)

        return q