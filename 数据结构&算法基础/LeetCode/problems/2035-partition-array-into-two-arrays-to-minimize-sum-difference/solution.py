from bisect import bisect_left


class Solution:
    def minimumDifference(self, nums):
        def sums(row):
            buckets = [{0}] + [set() for _ in row]
            for i, x in enumerate(row):
                for k in range(i, -1, -1):
                    buckets[k + 1].update(y + x for y in buckets[k])
            return buckets

        n = len(nums) // 2
        a, b = sums(nums[:n]), sums(nums[n:])
        total = sum(nums)
        best = float("inf")
        for k, left in enumerate(a):
            right = sorted(b[n - k])
            for x in left:
                y = total - 2 * x
                i = bisect_left(right, (y + 1) // 2)
                if i:
                    best = min(best, abs(2 * right[i - 1] - y))
                if i < len(right):
                    best = min(best, abs(2 * right[i] - y))
                if best == total % 2:
                    return best
        return best
