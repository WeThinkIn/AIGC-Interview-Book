class Solution:
    def jump(self, nums):
        last = len(nums) - 1
        left = right = steps = 0
        while right < last:
            far = right
            for i in range(left, right + 1):
                p = i + nums[i]
                if p >= last:
                    return steps + 1
                if p > far:
                    far = p
            left, right = right + 1, far
            steps += 1
        return steps
