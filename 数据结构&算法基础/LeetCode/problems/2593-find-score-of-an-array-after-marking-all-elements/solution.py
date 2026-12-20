class Solution:
    def findScore(self, nums):
        i = ans = 0
        n = len(nums)
        while i < n:
            left = i
            while i + 1 < n and nums[i + 1] < nums[i]:
                i += 1
            j = i
            while j >= left:
                ans += nums[j]
                j -= 2
            i += 2
        return ans
