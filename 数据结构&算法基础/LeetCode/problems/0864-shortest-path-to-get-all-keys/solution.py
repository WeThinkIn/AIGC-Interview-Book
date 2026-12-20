from collections import deque


class Solution:
    def shortestPathAllKeys(self, grid):
        m, n = len(grid), len(grid[0])
        target = 0
        for i, row in enumerate(grid):
            for j, c in enumerate(row):
                if c == "@":
                    start = (i, j, 0)
                elif "a" <= c <= "f":
                    target |= 1 << (ord(c) - 97)
        q = deque([start])
        seen = {start}
        distance = 0
        while q:
            for _ in range(len(q)):
                i, j, mask = q.popleft()
                if mask == target:
                    return distance
                for x, y in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
                    if not (0 <= x < m and 0 <= y < n):
                        continue
                    c = grid[x][y]
                    if c == "#" or (
                        "A" <= c <= "F" and not mask & (1 << (ord(c) - 65))
                    ):
                        continue
                    new = mask | (1 << (ord(c) - 97)) if "a" <= c <= "f" else mask
                    state = (x, y, new)
                    if state not in seen:
                        seen.add(state)
                        q.append(state)
            distance += 1
        return -1
