class Solution:
    def queensAttacktheKing(self, queens, king):
        q = set(map(tuple, queens))
        out = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                if not i and not j:
                    continue
                x, y = king
                x += i
                y += j
                while 0 <= x < 8 and 0 <= y < 8:
                    if (x, y) in q:
                        out.append([x, y])
                        break
                    x += i
                    y += j
        return out
