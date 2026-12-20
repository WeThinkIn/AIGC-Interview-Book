from bisect import bisect_left, bisect_right


class Solution:
    def numberOfPairs(self, nums1, nums2, diff):
        data = [x - y for x, y in zip(nums1, nums2)]
        values = sorted(set(data))
        n = len(values)
        bit = [0] * (n + 1)
        total = 0
        for x in data:
            j = bisect_right(values, x + diff)
            while j:
                total += bit[j]
                j -= j & -j
            j = bisect_left(values, x) + 1
            while j <= n:
                bit[j] += 1
                j += j & -j
        return total
