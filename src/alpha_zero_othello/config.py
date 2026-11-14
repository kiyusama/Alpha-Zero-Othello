from pathlib import Path

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# MCTS
C_PUCT = 1.5

# 学習
NUM_ITERATIONS = 100
NUM_GAMES = 10  # iterあたりの対局数
NUM_STEPS = 100  # iterあたりのステップ
BATCH_SIZE = 64
BUFFER_SIZE = 20000
LR = 1e-3
WEIGHT_DECAY = 1e-4
MODEL_DIR = Path("runs")
