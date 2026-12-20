from collections import Counter


class Solution:
    def squareFreeSubsets(self, nums):
        mod = 1000000007
        cnt = Counter(nums)
        dp = [0] * 1024
        dp[0] = pow(2, cnt.pop(1, 0), mod)
        for v, c in cnt.items():
            if any(v % q == 0 for q in (4, 9, 25)):
                continue
            mask = 0
            for j, p in enumerate((2, 3, 5, 7, 11, 13, 17, 19, 23, 29)):
                if v % p == 0:
                    mask |= 1 << j
            avail = 1023 ^ mask
            s = avail
            while True:
                dp[s | mask] = (dp[s | mask] + dp[s] * c) % mod
                if s == 0:
                    break
                s = (s - 1) & avail
        return (sum(dp) - 1) % mod
