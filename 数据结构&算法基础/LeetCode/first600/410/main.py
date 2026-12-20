class Solution:
    def splitArray(self, nums, k):
        lo, hi = max(nums), sum(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            parts = 1
            total = 0
            for x in nums:
                if total + x > mid:
                    parts += 1
                    if parts > k:
                        break
                    total = 0
                total += x
            if parts <= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
