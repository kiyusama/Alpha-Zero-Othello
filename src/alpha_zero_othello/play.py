import torch

from alpha_zero_othello.config import DEVICE, MODEL_DIR, NUM_PLAY_SIMULATIONS
from alpha_zero_othello.mcts import Node, search
from alpha_zero_othello.model import Net
from alpha_zero_othello.othello import PASS, Othello

# マスの名前
SQUARES = [col + row for row in "12345678" for col in "abcdefgh"]


def show(state, black):
    x, o = (state.me, state.opp) if black else (state.opp, state.me)
    print("\n  a b c d e f g h")
    for row in range(8):
        cells = []
        for col in range(8):
            bit = 1 << (row * 8 + col)
            cells.append("X" if x & bit else "O" if o & bit else ".")
        print(row + 1, " ".join(cells))
    print(f"X {x.bit_count()} - O {o.bit_count()}")


def play():
    # 最新のチェックポイント
    path = sorted(MODEL_DIR.glob("*/model_*.pt"))[-1]
    # path = MODEL_DIR  / "20261115_200938/model_0290.pt"
    net = Net().to(DEVICE)
    net.load_state_dict(torch.load(path, map_location=DEVICE))
    net.eval()

    state = Othello()
    # 手番
    black = True
    while actions := state.legal_actions():
        show(state, black)
        if actions == [PASS]:
            print("pass")
            action = PASS
        elif black:
            # 合法手が入力されるまで聞き直す
            while (move := input("player ")) not in [SQUARES[a] for a in actions]:
                pass
            action = SQUARES.index(move)
        else:
            action = search(net, [Node(state, None)], NUM_PLAY_SIMULATIONS, noise=False)[0].argmax().item()
            print("agent", SQUARES[action])
        state = state.apply(action)
        black = not black
    show(state, black)


if __name__ == "__main__":
    play()
