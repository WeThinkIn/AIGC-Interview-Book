class Solution:
    def maxScoreSightseeingPair(self, values):
        prev = values[0]
        ans = 0
        for j in range(1, len(values)):
            v = values[j]
            ans = max(ans, prev + v - j)
            prev = max(prev, v + j)
        return ans
