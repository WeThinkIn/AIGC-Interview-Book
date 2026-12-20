class Solution:
    def maxScore(self, s):
        score = s.count("1")
        best = 0
        for i in range(len(s) - 1):
            score += 1 if s[i] == "0" else -1
            best = max(best, score)
        return best
