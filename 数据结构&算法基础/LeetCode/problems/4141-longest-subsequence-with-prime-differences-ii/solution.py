from math import isqrt


class Solution:
    def longestGoodSubsequence(self, nums: list[int]) -> int:
        upper = max(nums) - min(nums)
        if upper < 2:
            return 1
        prime = bytearray(b"\x01") * (upper + 1)
        prime[:2] = b"\x00\x00"
        for p in range(2, isqrt(upper) + 1):
            if prime[p]:
                prime[p * p :: p] = bytes((upper - p * p) // p + 1)

        # only the best subsequence per distinct ending value can improve an answer
        ends = {}
        for x in nums:
            best = ends.get(x, 1)
            for prev, size in ends.items():
                if size >= best and prime[abs(x - prev)]:
                    best = size + 1
            ends[x] = best
        return max(ends.values())
