class Solution:
    def minimumScore(self, s, t):
        m = len(t)
        pos = [-1] * m
        j = m - 1
        for i in range(len(s) - 1, -1, -1):
            if s[i] == t[j]:
                pos[j] = i
                j -= 1
                if j < 0:
                    return 0
        j += 1
        best = j
        p = 0
        for i, c in enumerate(s):
            if c != t[p]:
                continue
            p += 1
            while j < m and pos[j] <= i:
                j += 1
            best = min(best, j - p)
            if best == 0 or p == m:
                return 0
        return best
