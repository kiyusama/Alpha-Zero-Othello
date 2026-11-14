PASS = 64
NUM_ACTIONS = 65

FULL = 0xFFFF_FFFF_FFFF_FFFF
NOT_A = 0xFEFE_FEFE_FEFE_FEFE  # a列以外
NOT_H = 0x7F7F_7F7F_7F7F_7F7F  # h列以外

DIRS = (
    (1, NOT_A),  # 右
    (9, NOT_A),  # 右下
    (8, FULL),  # 下
    (7, NOT_H),  # 左下
    (-1, NOT_H),  # 左
    (-9, NOT_H),  # 左上
    (-8, FULL),  # 上
    (-7, NOT_A),  # 右上
)


def shift(bits, d, mask):
    return (bits << d if d > 0 else bits >> -d) & mask


def legal_mask(me, opp):
    empty = ~(me | opp) & FULL
    moves = 0
    for d, mask in DIRS:
        # 自分の石の隣にある相手の石
        t = shift(me, d, mask) & opp
        # はさめる石は最大6個
        # あと5個探索
        for _ in range(5):
            t |= shift(t, d, mask) & opp
        # 連なりの1つ先が空きマスなら合法
        moves |= shift(t, d, mask) & empty
    return moves


def flips(me, opp, bit):
    flipped = 0
    for d, mask in DIRS:
        line = 0
        t = shift(bit, d, mask)
        while t & opp:
            line |= t
            t = shift(t, d, mask)
        # 先が自分の石ならはさめている
        if t & me:
            flipped |= line
    return flipped


class Othello:
    # 初期配置
    def __init__(self, me=(1 << 28) | (1 << 35), opp=(1 << 27) | (1 << 36)):
        self.me = me
        self.opp = opp

    def legal_actions(self):
        moves = legal_mask(self.me, self.opp)
        actions = []
        for i in range(64):
            if moves & (1 << i):
                actions.append(i)
        if not actions and legal_mask(self.opp, self.me):
            actions.append(PASS)
        return actions

    def apply(self, action):
        # meとopp入れ替えて次の盤面
        if action == PASS:
            return Othello(self.opp, self.me)
        bit = 1 << action
        flipped = flips(self.me, self.opp, bit)
        # opp - 裏返った石と、me + 打った石 + 裏返った石
        return Othello(self.opp & ~flipped, self.me | bit | flipped)

    def result(self):
        # 勝敗
        diff = self.me.bit_count() - self.opp.bit_count()
        return (diff > 0) - (diff < 0)
