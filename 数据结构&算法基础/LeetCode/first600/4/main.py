class Solution:
    def findMedianSortedArrays(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        m, n = len(nums1), len(nums2)
        half = (m + n + 1) // 2
        lo, hi = 0, m
        while lo <= hi:
            i = (lo + hi) // 2
            j = half - i
            a = nums1[i - 1] if i else float("-inf")
            b = nums1[i] if i < m else float("inf")
            c = nums2[j - 1] if j else float("-inf")
            d = nums2[j] if j < n else float("inf")
            if a > d:
                hi = i - 1
            elif c > b:
                lo = i + 1
            elif (m + n) % 2:
                return float(max(a, c))
            else:
                return (max(a, c) + min(b, d)) / 2
