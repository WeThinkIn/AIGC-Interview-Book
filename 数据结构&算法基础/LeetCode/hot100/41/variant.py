class Solution:
    def firstMissingPositive(self, nums: list[int]) -> int:
        m = 0
        for i, x in enumerate(nums):
            if x > 0:
                if m != i:
                    nums[m], nums[i] = x, nums[m]
                m += 1
        for i in range(m):
            x = abs(nums[i])
            if x <= m and nums[x - 1] > 0:
                nums[x - 1] = -nums[x - 1]
        for j in range(m):
            if nums[j] > 0:
                return j + 1
        return m + 1
