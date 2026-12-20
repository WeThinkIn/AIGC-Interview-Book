class Solution:
    def findMaxConsecutiveOnes(self, nums):
        ans = current = 0
        for v in nums:
            if v:
                current += 1
                if current > ans:
                    ans = current
            else:
                current = 0
        return ans
