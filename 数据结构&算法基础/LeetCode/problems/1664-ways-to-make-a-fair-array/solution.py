class Solution:
    def waysToMakeFair(self, nums):
        alt = sum(v if i % 2 == 0 else -v for i, v in enumerate(nums))
        left = ans = 0
        for i, x in enumerate(nums):
            v = -x if i % 2 else x
            alt -= v
            ans += left == alt
            left += v
        return ans
