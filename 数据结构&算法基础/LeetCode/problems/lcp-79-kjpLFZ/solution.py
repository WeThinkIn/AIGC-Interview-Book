class Solution:
    def extractMantra(self, matrix, mantra):
        m, n = len(matrix), len(matrix[0])
        if not set(mantra) <= set("".join(matrix)):
            return -1
        inf = 10**8
        cost = [inf] * (m * n)
        cost[0] = 0
        letters = "".join(matrix)
        prev = None
        for c in mantra:
            if c == prev:
                continue
            prev = c
            for i in range(m * n):
                value = cost[i]
                if i >= n and cost[i - n] + 1 < value:
                    value = cost[i - n] + 1
                if i % n and cost[i - 1] + 1 < value:
                    value = cost[i - 1] + 1
                cost[i] = value
            for i in range(m * n - 1, -1, -1):
                value = cost[i]
                if i + n < m * n and cost[i + n] + 1 < value:
                    value = cost[i + n] + 1
                if i % n < n - 1 and cost[i + 1] + 1 < value:
                    value = cost[i + 1] + 1
                cost[i] = value
            for i, ch in enumerate(letters):
                if c != ch:
                    cost[i] = inf
        return min(cost) + len(mantra)
