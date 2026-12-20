from collections import deque


class Solution:
    def canMouseWin(self, grid, catJump, mouseJump):
        pos = {
            c: (i, j)
            for i, row in enumerate(grid)
            for j, c in enumerate(row)
            if c in "MCF"
        }
        cells = {
            (i, j): k
            for k, (i, j) in enumerate(
                (i, j)
                for i, row in enumerate(grid)
                for j, c in enumerate(row)
                if c != "#"
            )
        }

        def moves(jump):
            adj = []
            for i, j in cells:
                options = [cells[i, j]]
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    for step in range(1, jump + 1):
                        v = cells.get((i + step * di, j + step * dj))
                        if v is None:
                            break
                        options.append(v)
                adj.append(options)
            return adj

        mouse, cat = moves(mouseJump), moves(catJump)
        start = cells[pos["M"]], cells[pos["C"]], 0
        food = cells[pos["F"]]
        n = len(cells)
        pending = [[len(options) for options in cat] for _ in range(n)]
        q = deque()
        win = set()
        for c in range(n):
            if c != food:
                for turn in (0, 1):
                    win.add((food, c, turn))
                    q.append((food, c, turn, 0))
        while q:
            m, c, turn, d = q.popleft()
            if (m, c, turn) == start:
                return True
            if d == 1000:
                continue
            if turn:
                for p in mouse[m]:
                    if p != c and (p, c, 0) not in win:
                        win.add((p, c, 0))
                        q.append((p, c, 0, d + 1))
            else:
                for p in cat[c]:
                    if p == m or p == food or (m, p, 1) in win:
                        continue
                    pending[m][p] -= 1
                    if pending[m][p] == 0:
                        win.add((m, p, 1))
                        q.append((m, p, 1, d + 1))
        return False
