class Solution:
    def sumBase(self, n, k):
        ans = 0
        while n:
            n, d = divmod(n, k)
            ans += d
        return ans
