class Solution:
    def goodTriplets(self, nums1, nums2):
        n = len(nums1)
        pos = [0] * n
        for i, x in enumerate(nums2):
            pos[x] = i
        bit = [0] * (n + 1)
        ans = 0
        for i, x in enumerate(nums1):
            p = pos[x]
            left = 0
            j = p
            while j:
                left += bit[j]
                j -= j & -j
            right = n - 1 - p - (i - left)
            ans += left * right
            j = p + 1
            while j <= n:
                bit[j] += 1
                j += j & -j
        return ans
