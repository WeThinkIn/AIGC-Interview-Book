from bisect import bisect_left


class Solution:
    def minAbsoluteSumDiff(self, nums1, nums2):
        order = sorted(set(nums1))
        total = save = 0
        for x, y in zip(nums1, nums2):
            d = abs(x - y)
            total += d
            if d <= save:
                continue
            i = bisect_left(order, y)
            if i < len(order):
                save = max(save, d - order[i] + y)
            if i:
                save = max(save, d - y + order[i - 1])
        return (total - save) % 1000000007
