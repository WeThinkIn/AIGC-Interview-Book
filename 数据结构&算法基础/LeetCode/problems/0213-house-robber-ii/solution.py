class Solution:
    def rob(self, nums):
        if len(nums) == 1:
            return nums[0]

        def best(left, right):
            a = b = 0
            for i in range(left, right):
                a, b = b, max(b, a + nums[i])
            return b

        return max(best(0, len(nums) - 1), best(1, len(nums)))
