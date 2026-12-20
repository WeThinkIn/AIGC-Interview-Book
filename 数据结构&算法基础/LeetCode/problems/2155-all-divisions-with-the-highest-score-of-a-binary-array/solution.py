class Solution:
    def maxScoreIndices(self, nums):
        score = best = 0
        ans = [0]
        for i, x in enumerate(nums, 1):
            score += 1 - 2 * x
            if score > best:
                best = score
                ans = [i]
            elif score == best:
                ans.append(i)
        return ans
