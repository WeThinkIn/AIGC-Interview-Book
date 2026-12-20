class Solution:
    def partitionArray(self, nums, k):
        nums.sort()
        limit = nums[0] + k
        count = 1
        for x in nums:
            if x > limit:
                count += 1
                limit = x + k
        return count
