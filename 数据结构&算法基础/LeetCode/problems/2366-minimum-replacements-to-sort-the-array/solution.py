class Solution:
    def minimumReplacement(self, nums):
        bound = nums[-1]
        ans = 0
        for i in range(len(nums) - 2, -1, -1):
            x = nums[i]
            count = (x + bound - 1) // bound
            ans += count - 1
            bound = x // count
        return ans
