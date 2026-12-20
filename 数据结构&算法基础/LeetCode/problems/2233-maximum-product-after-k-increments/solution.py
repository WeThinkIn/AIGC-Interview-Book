class Solution:
    def maximumProduct(self, nums, k):
        nums.sort()
        n = len(nums)
        total = 0
        mod = 1000000007
        for i, x in enumerate(nums):
            if i * x > total + k:
                break
            total += x
        else:
            i = n
        level, extra = divmod(total + k, i)
        ans = pow(level, i - extra, mod) * pow(level + 1, extra, mod) % mod
        for j in range(i, n):
            ans = ans * nums[j] % mod
        return ans
