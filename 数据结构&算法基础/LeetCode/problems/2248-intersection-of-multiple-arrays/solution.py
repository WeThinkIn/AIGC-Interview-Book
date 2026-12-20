class Solution:
    def intersection(self, nums):
        common = set(nums[0])
        for row in nums:
            common.intersection_update(row)
            if not common:
                break
        return sorted(common)
