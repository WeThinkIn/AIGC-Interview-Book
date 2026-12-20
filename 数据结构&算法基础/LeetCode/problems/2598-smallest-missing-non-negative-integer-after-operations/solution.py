class Solution:
    def findSmallestInteger(self, nums, value):
        counts = [0] * value
        for x in nums:
            counts[x % value] += 1
        r = min(range(value), key=counts.__getitem__)
        return r + value * counts[r]
