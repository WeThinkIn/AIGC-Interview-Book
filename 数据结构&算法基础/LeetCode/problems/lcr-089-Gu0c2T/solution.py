class Solution:
    def rob(self, nums):
        older = prev = 0
        for value in nums:
            older, prev = prev, max(prev, older + value)
        return prev
