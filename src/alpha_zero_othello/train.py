import random
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import torch
import torch.nn.functional as F
from tqdm import tqdm

from alpha_zero_othello.config import (
    BATCH_SIZE,
    BUFFER_SIZE,
    CHECKPOINT_INTERVAL,
    DEVICE,
    LR_BEGIN,
    LR_END,
    MODEL_DIR,
    NUM_GAMES,
    NUM_ITERATIONS,
    NUM_SAMPLING_MOVES,
    NUM_STEPS,
    NUM_WORKERS,
    WEIGHT_DECAY,
)
from alpha_zero_othello.mcts import Node, search
from alpha_zero_othello.model import Net, encode
from alpha_zero_othello.othello import Othello


def self_play(net, num_games):
    states = [Othello() for _ in range(num_games)]
    roots = [Node(state, None) for state in states]
    histories = [[] for _ in range(num_games)]

    # 対局中の番号
    active = list(range(num_games))
    move = 0
    while active:
        policies = search(net, [roots[i] for i in active])
        for i, policy in zip(active, policies, strict=True):
            histories[i].append((encode(states[i]), policy))

            # 序盤は確率サンプリング、以降は最大値の手
            action = torch.multinomial(policy, 1).item() if move < NUM_SAMPLING_MOVES else policy.argmax().item()
            states[i] = states[i].apply(action)
            # 選んだ手の先の探索木を次の手に引き継ぐ
            roots[i] = roots[i].children[action]
        # 終局した対局は外す
        active = [i for i in active if states[i].legal_actions()]
        move += 1

    data = []
    for state, history in zip(states, histories, strict=True):
        # 勝敗
        value = state.result()
        for board, policy in reversed(history):
            # 1手ごとにプレイヤーが入れ替わる
            value *= -1
            data.append((board, policy, value))
    return data


# 回転・反転(8通り)からランダムに1つ
def augment(board, policy, value):
    k = random.randrange(4)
    board = torch.rot90(board, k, (1, 2))
    grid = torch.rot90(policy[:64].reshape(8, 8), k)
    if random.random() < 0.5:
        board = board.flip(2)
        grid = grid.flip(1)

    return board, torch.cat([grid.flatten(), policy[64:]]), value


def train():
    net = Net().to(DEVICE)
    optimizer = torch.optim.Adam(net.parameters(), lr=LR_BEGIN, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, NUM_ITERATIONS, eta_min=LR_END)
    buffer = []

    # チェックポイントの保存先
    save_dir = MODEL_DIR / f"{datetime.now():%Y%m%d_%H%M%S}"
    save_dir.mkdir(parents=True, exist_ok=True)

    pbar = tqdm(range(NUM_ITERATIONS))
    for i in pbar:
        # BatchNormを推論モードに
        net.eval()
        # スレッドごとに並列自己対局
        with ThreadPoolExecutor(NUM_WORKERS) as executor:
            for data in executor.map(lambda _: self_play(net, NUM_GAMES), range(NUM_WORKERS)):
                buffer += data
        # 古いデータは捨てる
        buffer = buffer[-BUFFER_SIZE:]

        net.train()
        for _ in range(NUM_STEPS):
            batch = [augment(*sample) for sample in random.sample(buffer, BATCH_SIZE)]
            boards = torch.stack([board for board, _, _ in batch]).to(DEVICE)
            policies = torch.stack([policy for _, policy, _ in batch]).to(DEVICE)
            values = torch.tensor([value for _, _, value in batch], dtype=torch.float32).to(DEVICE)

            logits, value_preds = net(boards)

            loss = F.cross_entropy(logits, policies) + F.mse_loss(value_preds, values)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        pbar.set_postfix(loss=loss.item())
        scheduler.step()

        if (i + 1) % CHECKPOINT_INTERVAL == 0:
            torch.save(net.state_dict(), save_dir / f"model_{i + 1:04d}.pt")
            # 再開用
            torch.save(
                {
                    "iteration": i + 1,
                    "net": net.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "boards": torch.stack([board for board, _, _ in buffer]).bool(),
                    "policies": torch.stack([policy for _, policy, _ in buffer]),
                    "values": torch.tensor([value for _, _, value in buffer], dtype=torch.int8),
                },
                save_dir / "model.pt",
            )


if __name__ == "__main__":
    train()
