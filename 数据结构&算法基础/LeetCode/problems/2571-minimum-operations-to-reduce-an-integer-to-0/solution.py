class Solution:
    def minOperations(self, n):
        ans = 0
        while n:
            low = n & -n
            n = n + low if n & (low << 1) else n - low
            ans += 1
        return ans
