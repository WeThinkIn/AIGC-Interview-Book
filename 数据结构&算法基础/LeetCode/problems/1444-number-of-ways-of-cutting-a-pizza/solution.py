class Solution:
    def ways(self, pizza, k):
        m, n = len(pizza), len(pizza[0])
        mod = 1000000007
        row = [[m] * (n + 1) for _ in range(m + 1)]
        col = [[n] * (n + 1) for _ in range(m + 1)]
        for i in range(m - 1, -1, -1):
            for j in range(n - 1, -1, -1):
                if pizza[i][j] == "A":
                    row[i][j], col[i][j] = i, j
                else:
                    row[i][j] = min(row[i + 1][j], row[i][j + 1])
                    col[i][j] = min(col[i + 1][j], col[i][j + 1])
        dp = [[int(row[i][j] < m) for j in range(n)] for i in range(m)]
        for _ in range(1, k):
            down = [[0] * (n + 1) for _ in range(m + 2)]
            right = [[0] * (n + 2) for _ in range(m)]
            for i in range(m - 1, -1, -1):
                for j in range(n - 1, -1, -1):
                    down[i][j] = down[i + 1][j] + dp[i][j]
                    right[i][j] = right[i][j + 1] + dp[i][j]
            dp = [
                [
                    (down[row[i][j] + 1][j] + right[i][col[i][j] + 1]) % mod
                    for j in range(n)
                ]
                for i in range(m)
            ]
        return dp[0][0]
