from collections import Counter


class Solution:
    def intersect(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        remaining = Counter(nums1)
        out = []
        for v in nums2:
            if remaining[v]:
                out.append(v)
                remaining[v] -= 1
        return out
