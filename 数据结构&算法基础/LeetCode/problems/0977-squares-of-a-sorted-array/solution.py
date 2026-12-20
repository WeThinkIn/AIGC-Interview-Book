class Solution:
    def sortedSquares(self, nums):
        out = [0] * len(nums)
        i, j = 0, len(nums) - 1
        for k in range(j, -1, -1):
            if -nums[i] > nums[j]:
                out[k] = nums[i] * nums[i]
                i += 1
            else:
                out[k] = nums[j] * nums[j]
                j -= 1
        return out
