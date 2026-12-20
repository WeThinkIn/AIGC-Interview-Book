class Solution:
    def removeElement(self, nums: list[int], val: int) -> int:
        size = len(nums)
        i = 0
        while i < size:
            if nums[i] == val:
                size -= 1
                nums[i] = nums[size]
            else:
                i += 1
        return size
