class Solution:
    def findDuplicates(self, nums):
        out = []
        for v in nums:
            j = abs(v) - 1
            if nums[j] < 0:
                out.append(j + 1)
            else:
                nums[j] = -nums[j]
        return out
