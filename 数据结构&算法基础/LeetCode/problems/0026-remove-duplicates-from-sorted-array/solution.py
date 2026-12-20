class Solution:
    def removeDuplicates(self, nums: list[int]) -> int:
        write = 0
        for x in nums:
            if not write or x != nums[write - 1]:
                nums[write] = x
                write += 1
        return write
