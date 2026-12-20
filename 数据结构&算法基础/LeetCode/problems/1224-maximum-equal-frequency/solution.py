from collections import defaultdict


class Solution:
    def maxEqualFreq(self, nums):
        freq = defaultdict(int)
        counts = [0] * (len(nums) + 1)
        mx = ans = 0
        for i, x in enumerate(nums, 1):
            old = freq[x]
            if old:
                counts[old] -= 1
            freq[x] = old + 1
            counts[old + 1] += 1
            if old + 1 > mx:
                mx = old + 1
            if (
                mx == 1
                or counts[1] == 1
                and counts[mx] * mx + 1 == i
                or counts[mx] == 1
                and counts[mx - 1] * (mx - 1) + mx == i
            ):
                ans = i
        return ans
