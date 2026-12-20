class Solution:
    def hitBricks(self, grid, hits):
        m, n = len(grid), len(grid[0])
        board = [row[:] for row in grid]
        for i, j in hits:
            board[i][j] -= 1

        def attach(i, j):
            board[i][j] = 2
            stack = [(i, j)]
            count = 0
            while stack:
                x, y = stack.pop()
                count += 1
                for a, b in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)):
                    if 0 <= a < m and 0 <= b < n and board[a][b] == 1:
                        board[a][b] = 2
                        stack.append((a, b))
            return count

        for j in range(n):
            if board[0][j] == 1:
                attach(0, j)
        ans = [0] * len(hits)
        for k in range(len(hits) - 1, -1, -1):
            i, j = hits[k]
            board[i][j] += 1
            if board[i][j] != 1:
                continue
            if (
                i == 0
                or board[i - 1][j] == 2
                or (i + 1 < m and board[i + 1][j] == 2)
                or (j and board[i][j - 1] == 2)
                or (j + 1 < n and board[i][j + 1] == 2)
            ):
                ans[k] = attach(i, j) - 1
        return ans
