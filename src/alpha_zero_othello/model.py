import torch
import torch.nn as nn
import torch.nn.functional as F

from alpha_zero_othello.othello import NUM_ACTIONS


# bitをtensorに
def encode(state):
    bits = [[(b >> i) & 1 for i in range(64)] for b in (state.me, state.opp)]
    return torch.tensor(bits, dtype=torch.float32).reshape(2, 8, 8)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.relu(x + self.layers(x))


class Net(nn.Module):
    def __init__(self, channels=128, num_blocks=10):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.blocks = nn.Sequential(*[ResBlock(channels) for _ in range(num_blocks)])

        # 方策のlogit
        self.policy = nn.Sequential(
            nn.Conv2d(channels, 2, 1, bias=False),
            nn.BatchNorm2d(2),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2 * 64, NUM_ACTIONS),
        )
        # 勝敗予測
        self.value = nn.Sequential(
            nn.Conv2d(channels, 1, 1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, x):
        x = self.blocks(self.conv(x))
        return self.policy(x), self.value(x).squeeze(1)
