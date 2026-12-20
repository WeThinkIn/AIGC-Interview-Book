class Solution:
    def containVirus(self, isInfected):
        m, n = len(isInfected), len(isInfected[0])
        grid = isInfected
        answer = 0
        while True:
            groups = []
            seen = set()
            for i in range(m):
                for j in range(n):
                    if grid[i][j] != 1 or (i, j) in seen:
                        continue
                    area = [(i, j)]
                    seen.add((i, j))
                    border = set()
                    sides = 0
                    for x, y in area:
                        for u, v in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                            if 0 <= u < m and 0 <= v < n:
                                if grid[u][v] == 0:
                                    sides += 1
                                    border.add((u, v))
                                elif grid[u][v] == 1 and (u, v) not in seen:
                                    area.append((u, v))
                                    seen.add((u, v))
                    groups.append((area, border, sides))
            if not groups:
                break
            chosen = max(range(len(groups)), key=lambda k: len(groups[k][1]))
            area, border, cost = groups.pop(chosen)
            if not border:
                break
            answer += cost
            for x, y in area:
                grid[x][y] = -1
            for _, border, _ in groups:
                for x, y in border:
                    grid[x][y] = 1
        return answer
