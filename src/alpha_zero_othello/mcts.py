import math

import torch

from alpha_zero_othello.config import C_PUCT, DEVICE
from alpha_zero_othello.model import encode
from alpha_zero_othello.othello import NUM_ACTIONS


class Node:
    def __init__(self, state, prior):
        self.state = state
        self.prior = prior  # Netの推測
        self.children = {}
        self.n = 0  # 訪問回数
        self.w = 0  # 価値の合計

    def q(self):
        return self.w / self.n if self.n else 0


# PUCTが最大の子を選ぶ
def select(node):
    best_score = -math.inf
    best_child = None
    for child in node.children.values():
        # 子のqは相手から見た値なので符号を反転
        score = -child.q() + C_PUCT * child.prior * math.sqrt(node.n) / (1 + child.n)
        if score > best_score:
            best_score = score
            best_child = child
    return best_child


def expand(net, node):
    actions = node.state.legal_actions()
    # 終局
    if not actions:
        return node.state.result()

    with torch.no_grad():
        logits, value = net(encode(node.state).unsqueeze(0).to(DEVICE))

    # 合法手だけ計算
    priors = torch.softmax(logits[0, actions], dim=0).tolist()
    for i, action in enumerate(actions):
        node.children[action] = Node(node.state.apply(action), priors[i])
    return value.item()


def search(net, state, num_simulations=100):
    root = Node(state, None)
    for _ in range(num_simulations):
        node = root
        path = [node]
        while node.children:
            node = select(node)
            path.append(node)
        value = expand(net, node)
        for node in reversed(path):
            node.n += 1
            node.w += value
            # 1手ごとにプレイヤーが入れ替わる
            value *= -1

    # 訪問回数の分布 = policyの教師データ
    policy = torch.zeros(NUM_ACTIONS)
    for action, child in root.children.items():
        policy[action] = child.n
    return policy / policy.sum()
