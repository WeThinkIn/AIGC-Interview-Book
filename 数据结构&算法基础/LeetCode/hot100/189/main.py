from math import gcd


class Solution:
    def rotate(self, nums: list[int], k: int) -> None:
        n = len(nums)
        k %= n
        if not k:
            return
        for start in range(gcd(k, n)):
            i, carry = start, nums[start]
            while True:
                i = (i + k) % n
                nums[i], carry = carry, nums[i]
                if i == start:
                    break
