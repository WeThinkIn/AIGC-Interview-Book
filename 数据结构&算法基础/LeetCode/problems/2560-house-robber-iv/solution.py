class Solution:
    def minCapability(self, nums, k):
        lo, hi = min(nums), max(nums)
        while lo < hi:
            mid = (lo + hi) // 2
            last = -2
            cnt = 0
            for i, x in enumerate(nums):
                if x <= mid and i > last + 1:
                    cnt += 1
                    last = i
                    if cnt == k:
                        break
            if cnt >= k:
                hi = mid
            else:
                lo = mid + 1
        return lo
