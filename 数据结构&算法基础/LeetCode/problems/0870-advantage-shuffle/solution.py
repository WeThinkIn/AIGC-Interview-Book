class Solution:
    def advantageCount(self, nums1, nums2):
        a = sorted(nums1)
        order = sorted(range(len(nums2)), key=nums2.__getitem__, reverse=True)
        left, right = 0, len(a) - 1
        out = [0] * len(a)
        for i in order:
            if a[right] > nums2[i]:
                out[i] = a[right]
                right -= 1
            else:
                out[i] = a[left]
                left += 1
        return out
