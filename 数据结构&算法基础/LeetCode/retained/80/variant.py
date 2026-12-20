class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = i = 0
        while i < len(nums):
            x = nums[i]
            start = i
            while i < len(nums) and nums[i] == x:
                i += 1
            nums[write] = x
            write += 1
            if i - start > 1:
                nums[write] = x
                write += 1
        return write
