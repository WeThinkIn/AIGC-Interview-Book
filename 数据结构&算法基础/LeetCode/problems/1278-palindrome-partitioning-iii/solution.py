class Solution:
    def palindromePartition(self, s, k):
        n = len(s)
        cost = [[0] * n for _ in range(n)]
        for i in range(n - 2, -1, -1):
            for j in range(i + 1, n):
                cost[i][j] = cost[i + 1][j - 1] + (s[i] != s[j])
        prev = [0] + cost[0][:]
        for p in range(2, k + 1):
            row = [n] * (n + 1)
            for j in range(p, n + 1):
                row[j] = min(prev[i] + cost[i][j - 1] for i in range(p - 1, j))
            prev = row
        return prev[n]
