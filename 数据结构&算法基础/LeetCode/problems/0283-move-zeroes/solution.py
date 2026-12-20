class Solution:
    def moveZeroes(self, nums: list[int]) -> None:
        write = 0
        for read, value in enumerate(nums):
            if value:
                if write != read:
                    nums[write] = value
                write += 1
        for i in range(write, len(nums)):
            nums[i] = 0
