class Solution:
    def targetIndices(self, nums, target):
        left = sum(x < target for x in nums)
        return list(range(left, left + nums.count(target)))
