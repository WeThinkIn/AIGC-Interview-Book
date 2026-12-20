class Solution:
    def jump(self, nums):
        jumps = border = reach = 0
        for i in range(len(nums) - 1):
            reach = max(reach, i + nums[i])
            if i == border:
                jumps += 1
                border = reach
                if border >= len(nums) - 1:
                    break
        return jumps
