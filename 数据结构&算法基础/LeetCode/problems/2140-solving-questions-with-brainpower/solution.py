class Solution:
    def mostPoints(self, questions):
        n = len(questions)
        best = [0] * (n + 1)
        for i in range(n - 1, -1, -1):
            score, skip = questions[i]
            j = i + 1 + skip
            if j < n:
                score += best[j]
            best[i] = max(best[i + 1], score)
        return best[0]
