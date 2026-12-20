class Solution:
    def arrayChange(self, nums, operations):
        pos = {x: i for i, x in enumerate(nums)}
        for x, y in operations:
            i = pos.pop(x)
            pos[y] = i
            nums[i] = y
        return nums
