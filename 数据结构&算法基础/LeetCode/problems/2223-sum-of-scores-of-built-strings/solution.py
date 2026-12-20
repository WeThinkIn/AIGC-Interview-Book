class Solution:
    def sumScores(self, s):
        n = len(s)
        z = [0] * n
        l = r = 0
        total = n
        for i in range(1, n):
            j = min(r - i, z[i - l]) if i < r else 0
            while i + j < n and s[j] == s[i + j]:
                j += 1
            z[i] = j
            total += j
            if i + j > r:
                l, r = i, i + j
        return total
