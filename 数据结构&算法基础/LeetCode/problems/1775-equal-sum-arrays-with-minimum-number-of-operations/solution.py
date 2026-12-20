class Solution:
    def minOperations(self, nums1, nums2):
        d = sum(nums1) - sum(nums2)
        if d < 0:
            nums1, nums2 = nums2, nums1
            d = -d
        if not d:
            return 0
        freq = [0] * 6
        for x in nums1:
            freq[x - 1] += 1
        for x in nums2:
            freq[6 - x] += 1
        ops = 0
        for step in range(5, 0, -1):
            if step * freq[step] >= d:
                return ops + (d + step - 1) // step
            ops += freq[step]
            d -= step * freq[step]
        return -1
