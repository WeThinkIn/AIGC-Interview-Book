class Solution:
    def maximumSum(self, nums):
        best = [0] * 82
        ans = -1
        for x in nums:
            key = sum(map(int, str(x)))
            y = best[key]
            if y and y + x > ans:
                ans = x + y
            if x > y:
                best[key] = x
        return ans
