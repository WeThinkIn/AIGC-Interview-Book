class Solution:
    def partitionDisjoint(self, nums):
        end = 0
        left = mx = nums[0]
        for i, x in enumerate(nums):
            if x < left:
                end = i
                left = mx
            elif x > mx:
                mx = x
        return end + 1
