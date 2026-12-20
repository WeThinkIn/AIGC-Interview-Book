from collections import deque


class Solution:
    def minStepsToTarget(self, grid: list[list[int]], target: list[int]) -> int:
        rows, cols = len(grid), len(grid[0])
        seen = [bytearray(cols) for _ in range(rows)]
        x, y = target
        seen[x][y] = 1
        queue = deque([(x, y)])
        step = 0
        directions = ((1, -1, 0), (2, 0, 1), (4, 1, 0), (8, 0, -1))
        while queue:
            step += 1
            for _ in range(len(queue)):
                i, j = queue.popleft()
                for bit, di, dj in directions:
                    if not (grid[i][j] & bit):
                        continue
                    r, c = i + di, j + dj
                    if not (0 <= r < rows and 0 <= c < cols):
                        return step
                    if not seen[r][c]:
                        seen[r][c] = 1
                        queue.append((r, c))
        return -1
