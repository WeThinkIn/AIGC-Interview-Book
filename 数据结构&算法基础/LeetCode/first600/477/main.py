class Solution:
    def totalHammingDistance(self, nums):
        n = len(nums)
        ans = 0
        for i in range(max(nums).bit_length()):
            ones = sum((x >> i) & 1 for x in nums)
            ans += ones * (n - ones)
        return ans
