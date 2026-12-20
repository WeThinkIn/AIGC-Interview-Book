class Solution:
    def bicycleYard(self, position, terrain, obstacle):
        h, w = len(terrain), len(terrain[0])
        x, y = position
        total = 1 + terrain[x][y]
        seen = [[0] * w for _ in range(h)]
        seen[x][y] = 1 << total
        pending = [(x, y, total)]
        while pending:
            i, j, e = pending.pop()
            for u, v in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if 0 <= u < h and 0 <= v < w:
                    nxt = e - obstacle[u][v]
                    if nxt > terrain[u][v] and not seen[u][v] >> nxt & 1:
                        seen[u][v] |= 1 << nxt
                        pending.append((u, v, nxt))
        return [
            [i, j]
            for i in range(h)
            for j in range(w)
            if (i, j) != (x, y) and seen[i][j] >> (terrain[i][j] + 1) & 1
        ]
