class Solution:
    def maxScore(self, cardPoints, k):
        current = sum(cardPoints[i] for i in range(k))
        ans = current
        for j in range(1, k + 1):
            current += cardPoints[-j] - cardPoints[k - j]
            ans = max(ans, current)
        return ans
