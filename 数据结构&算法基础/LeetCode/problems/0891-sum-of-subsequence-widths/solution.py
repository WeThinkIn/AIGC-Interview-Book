class Solution:
    def sumSubseqWidths(self, nums):
        a = sorted(nums)
        mod = 10**9 + 7
        ans = 0
        power = 1
        for i, x in enumerate(a):
            ans = (ans + (x - a[-1 - i]) * power) % mod
            power = power * 2 % mod
        return ans
