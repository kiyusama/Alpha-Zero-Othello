import random
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from alpha_zero_othello.mcts import search
from alpha_zero_othello.model import Net, encode
from alpha_zero_othello.othello import Othello

NUM_ITERATIONS = 100
NUM_GAMES = 10  # iterあたりの対局数
NUM_STEPS = 100  # iterあたりのステップ
BATCH_SIZE = 64
BUFFER_SIZE = 20000
LR = 1e-3
WEIGHT_DECAY = 1e-4
MODEL_DIR = Path("runs")


def self_play(net):
    state = Othello()
    history = []
    while state.legal_actions():
        policy = search(net, state)
        history.append((encode(state), policy))

        action = torch.multinomial(policy, 1).item()
        state = state.apply(action)

    # 勝敗
    value = state.result()
    data = []
    for board, policy in reversed(history):
        # 1手ごとにプレイヤーが入れ替わる
        value *= -1
        data.append((board, policy, value))
    return data


def train():
    net = Net()
    optimizer = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    buffer = []

    # チェックポイントの保存先
    save_dir = MODEL_DIR / f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(range(NUM_ITERATIONS))
    for _ in pbar:
        # BatchNormを推論モードに
        net.eval()
        for _ in range(NUM_GAMES):
            buffer += self_play(net)
        # 古いデータは捨てる
        buffer = buffer[-BUFFER_SIZE:]

        net.train()
        for _ in range(NUM_STEPS):
            batch = random.sample(buffer, BATCH_SIZE)
            boards = torch.stack([board for board, _, _ in batch])
            policies = torch.stack([policy for _, policy, _ in batch])
            values = torch.tensor([value for _, _, value in batch], dtype=torch.float32)

            logits, value_preds = net(boards)

            loss = F.cross_entropy(logits, policies) + F.mse_loss(value_preds, values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        pbar.set_postfix(loss=loss.item())
        torch.save(net.state_dict(), save_dir / "model.pt")


if __name__ == "__main__":
    train()
