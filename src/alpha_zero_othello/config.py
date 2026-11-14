from pathlib import Path

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# MCTS
NUM_SIMULATIONS = 100
C_PUCT = 1.5
DIRICHLET_ALPHA = 0.3
DIRICHLET_EPS = 0.25  # ノイズの割合

# 学習
NUM_ITERATIONS = 100
NUM_GAMES = 40  # iterあたりの対局数
NUM_SAMPLING_MOVES = 30  # 確率サンプリングを使う序盤
NUM_STEPS = 100  # iterあたりのステップ
BATCH_SIZE = 64
BUFFER_SIZE = 20000
LR = 1e-3
WEIGHT_DECAY = 1e-4
MODEL_DIR = Path("runs")
