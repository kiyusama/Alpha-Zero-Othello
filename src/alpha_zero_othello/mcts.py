import math

import torch

from alpha_zero_othello.config import C_PUCT, DEVICE, DIRICHLET_ALPHA, DIRICHLET_EPS, NUM_SIMULATIONS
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
    best_action = None
    for action, child in node.children.items():
        # 子のqは相手から見た値なので符号を反転
        score = -child.q() + C_PUCT * child.prior * math.sqrt(node.n) / (1 + child.n)
        if score > best_score:
            best_score = score
            best_action = action

    child = node.children[best_action]
    if child.state is None:
        child.state = node.state.apply(best_action)
    return child


def expand(net, nodes):
    with torch.no_grad(), torch.autocast(DEVICE):
        logits, values = net(torch.stack([encode(node.state) for node in nodes]).to(DEVICE))
    logits = logits.float().cpu()
    values = values.tolist()

    for i, node in enumerate(nodes):
        actions = node.state.legal_actions()
        # 終局
        if not actions:
            values[i] = node.state.result()
            continue

        # 合法手だけ計算
        priors = torch.softmax(logits[i, actions], dim=0).tolist()
        for j, action in enumerate(actions):
            node.children[action] = Node(None, priors[j])
    return values


def search(net, roots, num_simulations=NUM_SIMULATIONS, noise=True):
    fresh = [root for root in roots if not root.children]
    if fresh:
        expand(net, fresh)
        for root in fresh:
            root.n = 1

    # priorにディリクレノイズを混ぜる
    if noise:
        for root in roots:
            etas = torch.distributions.Dirichlet(torch.full((len(root.children),), DIRICHLET_ALPHA)).sample().tolist()
            for child, eta in zip(root.children.values(), etas, strict=True):
                child.prior = (1 - DIRICHLET_EPS) * child.prior + DIRICHLET_EPS * eta

    for _ in range(num_simulations - 1):
        paths = []
        for root in roots:
            # 引き継いだ分と合わせてnum_simulations回まで
            if root.n >= num_simulations:
                continue
            node = root
            path = [node]
            while node.children:
                node = select(node)
                path.append(node)
            paths.append(path)
        if not paths:
            break

        values = expand(net, [path[-1] for path in paths])

        for path, value in zip(paths, values, strict=True):
            for node in reversed(path):
                node.n += 1
                node.w += value
                # 1手ごとにプレイヤーが入れ替わる
                value *= -1

    # 訪問回数の分布 = policyの教師データ
    policies = []
    for root in roots:
        policy = torch.zeros(NUM_ACTIONS)
        for action, child in root.children.items():
            policy[action] = child.n
        policies.append(policy / policy.sum())
    return policies
