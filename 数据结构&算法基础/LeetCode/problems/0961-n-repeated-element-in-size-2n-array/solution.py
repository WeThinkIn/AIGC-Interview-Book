class Solution:
    def repeatedNTimes(self, nums):
        for d in (1, 2, 3):
            for i in range(d, len(nums)):
                if nums[i] == nums[i - d]:
                    return nums[i]
