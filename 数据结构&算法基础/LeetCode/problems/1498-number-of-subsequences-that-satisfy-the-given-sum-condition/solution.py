class Solution:
    def numSubseq(self, nums, target):
        mod = 1000000007
        nums.sort()
        power = [1] * len(nums)
        for i in range(1, len(nums)):
            power[i] = power[i - 1] * 2 % mod
        l, r = 0, len(nums) - 1
        ans = 0
        while l <= r:
            if nums[l] + nums[r] > target:
                r -= 1
            else:
                ans += power[r - l]
                l += 1
        return ans % mod
