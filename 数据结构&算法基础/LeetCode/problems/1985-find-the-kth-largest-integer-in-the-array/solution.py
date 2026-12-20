class Solution:
    def kthLargestNumber(self, nums, k):
        order = sorted(nums, key=lambda s: (len(s), s))
        return order[-k]
