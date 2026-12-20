class Solution:
    def checkSubarraySum(self, nums, k):
        if len(nums) >= 2 * k:
            return True
        seen = {0: -1}
        s = 0
        for i, x in enumerate(nums):
            s = (s + x) % k
            first = seen.setdefault(s, i)
            if i - first >= 2:
                return True
        return False
