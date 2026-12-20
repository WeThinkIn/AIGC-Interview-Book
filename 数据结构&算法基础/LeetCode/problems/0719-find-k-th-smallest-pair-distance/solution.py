class Solution:
    def smallestDistancePair(self, nums, k):
        a = sorted(nums)
        lo, hi = 0, a[-1] - a[0]
        while lo < hi:
            d = (lo + hi) // 2
            left = count = 0
            for right, x in enumerate(a):
                while x - a[left] > d:
                    left += 1
                count += right - left
                if count >= k:
                    break
            if count >= k:
                hi = d
            else:
                lo = d + 1
        return lo
