class Solution:
    def orderOfLargestPlusSign(self, n, mines):
        blocked = {i * n + j for i, j in mines}
        order = [[n] * n for _ in range(n)]
        for i in range(n):
            left = right = up = down = 0
            for j in range(n):
                t = n - 1 - j
                left = 0 if i * n + j in blocked else left + 1
                right = 0 if i * n + t in blocked else right + 1
                up = 0 if j * n + i in blocked else up + 1
                down = 0 if t * n + i in blocked else down + 1
                order[i][j] = min(order[i][j], left)
                order[i][t] = min(order[i][t], right)
                order[j][i] = min(order[j][i], up)
                order[t][i] = min(order[t][i], down)
        return max(map(max, order))
