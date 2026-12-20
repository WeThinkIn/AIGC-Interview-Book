class Solution:
    def numSubarrayBoundedMax(self, nums, left, right):
        bad = valid = -1
        total = 0
        for i, x in enumerate(nums):
            if x > right:
                bad = i
            if x >= left:
                valid = i
            total += valid - bad
        return total
