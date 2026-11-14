import torch
import torch.nn as nn
import torch.nn.functional as F

from alpha_zero_othello.othello import NUM_ACTIONS


# bitをtensorに
def encode(state):
    board = torch.zeros(2, 8, 8)
    for i in range(64):
        row = i // 8
        col = i % 8
        if state.me & (1 << i):
            board[0, row, col] = 1
        if state.opp & (1 << i):
            board[1, row, col] = 1
    return board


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
    def __init__(self, channels=64, num_blocks=6):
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
