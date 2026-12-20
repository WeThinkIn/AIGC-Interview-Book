class Solution:
    def checkSubarraySum(self, nums, k):
        seen = set()
        prev = cur = 0
        for v in nums:
            cur = (cur + v) % k
            if cur in seen:
                return True
            seen.add(prev)
            prev = cur
        return False
