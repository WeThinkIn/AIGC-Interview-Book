class Solution:
    def intersection(self, nums1, nums2):
        if len(nums1) > len(nums2):
            nums1, nums2 = nums2, nums1
        left = set(nums1)
        out = []
        for x in nums2:
            if x in left:
                out.append(x)
                left.remove(x)
                if not left:
                    break
        return out
