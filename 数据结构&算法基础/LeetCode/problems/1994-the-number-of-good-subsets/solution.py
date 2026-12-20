from collections import Counter


class Solution:
    def numberOfGoodSubsets(self, nums):
        freq = Counter(nums)
        primes = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29)
        dp = [0] * 1024
        dp[0] = 1
        mod = 1000000007
        for x, c in freq.items():
            if x == 1 or x % 4 == 0 or x % 9 == 0 or x % 25 == 0:
                continue
            mask = sum(1 << i for i, p in enumerate(primes) if x % p == 0)
            allowed = 1023 ^ mask
            s = allowed
            while True:
                dp[s | mask] = (dp[s | mask] + dp[s] * c) % mod
                if not s:
                    break
                s = (s - 1) & allowed
        return sum(dp[1:]) * pow(2, freq[1], mod) % mod
