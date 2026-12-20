from itertools import pairwise


class Solution:
    def maxValueAfterReverse(self, nums):
        base = gain = 0
        low, high = -float("inf"), float("inf")
        first, last = nums[0], nums[-1]
        for x, y in pairwise(nums):
            diff = abs(x - y)
            base += diff
            gain = max(gain, abs(first - y) - diff, abs(last - x) - diff)
            if x > y:
                x, y = y, x
            low = max(low, x)
            high = min(high, y)
        return base + max(gain, 2 * (low - high))
