class Solution:
    def numMovesStones(self, a, b, c):
        x, y, z = sorted((a, b, c))
        total = z - x - 2
        if not total:
            return [0, 0]
        return [1 if min(y - x, z - y) <= 2 else 2, total]
