class Solution:
    def isCovered(self, ranges, left, right):
        mask = 0
        for a, b in ranges:
            mask |= ((1 << (b - a + 1)) - 1) << a
        span = (1 << (right - left + 1)) - 1
        return (mask >> left) & span == span
