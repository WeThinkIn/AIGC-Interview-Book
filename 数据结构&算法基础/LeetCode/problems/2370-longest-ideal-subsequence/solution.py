class Solution:
    def longestIdealString(self, s, k):
        best = [0] * 26
        for ch in s:
            i = ord(ch) - 97
            best[i] = 1 + max(best[max(0, i - k) : i + k + 1])
        return max(best)
