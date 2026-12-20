class Solution:
    def partition(self, s):
        n = len(s)
        pal = [[False] * n for _ in s]
        ways = [[] for _ in range(n + 1)]
        ways[n] = [[]]
        for i in range(n - 1, -1, -1):
            for j in range(i, n):
                if s[i] == s[j] and (j - i <= 1 or pal[i + 1][j - 1]):
                    pal[i][j] = True
                    head = s[i : j + 1]
                    ways[i].extend([head] + tail for tail in ways[j + 1])
        return ways[0]
