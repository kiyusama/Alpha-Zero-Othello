from pathlib import Path

import torch

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# MCTS
NUM_SIMULATIONS = 200
C_PUCT = 1.5
DIRICHLET_ALPHA = 0.5
DIRICHLET_EPS = 0.25  # ノイズの割合
NUM_PLAY_SIMULATIONS = 1600  # 対局時

# 学習
NUM_ITERATIONS = 500
NUM_WORKERS = 4
NUM_GAMES = 200  # スレッドあたりの対局数
NUM_SAMPLING_MOVES = 20  # 確率サンプリングを使う序盤
NUM_STEPS = 600  # iterあたりのステップ
BATCH_SIZE = 256
BUFFER_SIZE = 1000000
LR_BEGIN = 1e-3
LR_END = 1e-5
WEIGHT_DECAY = 1e-4
CHECKPOINT_INTERVAL = 10
MODEL_DIR = Path("runs")
