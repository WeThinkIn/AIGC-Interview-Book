class Solution:
    def removeDuplicates(self, nums):
        if not nums:
            return 0
        last = nums[0]
        end = 1
        for x in nums:
            if x != last:
                last = x
                nums[end] = x
                end += 1
        return end
