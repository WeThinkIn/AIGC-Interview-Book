from bisect import bisect_left, bisect_right
from math import isqrt


class Solution:
    def subarrayMajority(self, nums, queries):
        n = len(nums)
        width = max(1, min(n, 2 * n // isqrt(len(queries))))
        positions = {}
        for i, v in enumerate(nums):
            positions.setdefault(v, []).append(i)
        modes = []
        for start in range(0, n, width):
            freq = {}
            best = 0
            candidate = None
            row = {}
            for j in range(start, n):
                x = nums[j]
                value = freq[x] = freq.get(x, 0) + 1
                if value > best or value == best and x < candidate:
                    best, candidate = value, x
                if (j + 1) % width == 0:
                    row[j + 1] = candidate
            modes.append(row)
        out = []
        for lo, hi, threshold in queries:
            left = (lo + width - 1) // width * width
            right = (hi + 1) // width * width
            if left < right:
                options = set(nums[lo:left])
                options.update(nums[right : hi + 1])
                options.add(modes[left // width][right])
            else:
                options = set(nums[lo : hi + 1])
            best = threshold - 1
            winner = -1
            for x in options:
                ids = positions[x]
                if len(ids) < best:
                    continue
                count = bisect_right(ids, hi) - bisect_left(ids, lo)
                if count > best or count == best and x < winner:
                    best, winner = count, x
            out.append(winner)
        return out
