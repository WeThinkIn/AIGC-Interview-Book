class Solution:
    def findJudge(self, n, trust):
        delta = [0] * (n + 1)
        for a, b in trust:
            delta[a] -= 1
            delta[b] += 1
        for i in range(1, n + 1):
            if delta[i] == n - 1:
                return i
        return -1
