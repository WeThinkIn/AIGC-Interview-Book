from collections import deque


class Solution:
    def conveyorBelt(self, matrix: list[str], start: list[int], end: list[int]) -> int:
        h, w = len(matrix), len(matrix[0])
        sr, sc = start
        er, ec = end
        dist = [[h * w] * w for _ in matrix]
        dist[sr][sc] = 0
        queue = deque([(0, sr, sc)])
        while queue:
            cost, r, c = queue.popleft()
            if cost != dist[r][c]:
                continue
            if r == er and c == ec:
                return cost
            for dr, dc, sign in ((-1, 0, "^"), (1, 0, "v"), (0, 1, ">"), (0, -1, "<")):
                i, j = r + dr, c + dc
                if 0 <= i < h and 0 <= j < w:
                    change = sign != matrix[r][c]
                    alt = cost + change
                    if alt < dist[i][j]:
                        dist[i][j] = alt
                        if change:
                            queue.append((alt, i, j))
                        else:
                            queue.appendleft((alt, i, j))
        return -1
