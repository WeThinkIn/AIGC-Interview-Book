from collections import defaultdict


class Solution:
    def gobang(self, pieces):
        board = {(x, y): c for x, y, c in pieces}
        wins = [set(), set()]
        threats = defaultdict(set)
        for x, y, c in pieces:
            for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                # 以窗口中第一枚棋子为锚点，只枚举可能有至少三枚棋子的窗口。
                for left in range(3 if c == 0 else 2):
                    if left and (x - left * dx, y - left * dy) in board:
                        break
                    blanks = []
                    for k in range(-left, 5 - left):
                        p = (x + k * dx, y + k * dy)
                        color = board.get(p)
                        if color is None:
                            blanks.append(p)
                            if len(blanks) > 2 - c:
                                break
                        elif color != c:
                            break
                    else:
                        if len(blanks) == 1:
                            if c == 0:
                                return "Black"
                            wins[1].add(blanks[0])
                        elif len(blanks) == 2:
                            a, b = blanks
                            threats[a].add(b)
                            threats[b].add(a)
        if len(wins[1]) >= 2:
            return "White"
        choices = wins[1] or threats
        return "Black" if any(len(threats.get(p, ())) >= 2 for p in choices) else "None"
