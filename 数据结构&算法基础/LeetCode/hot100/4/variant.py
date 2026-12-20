class Solution:
    def findMedianSortedArrays(self, nums1, nums2):
        m, n = len(nums1), len(nums2)

        def kth(k):
            i = j = 0
            while True:
                if i == m:
                    return nums2[j + k - 1]
                if j == n:
                    return nums1[i + k - 1]
                if k == 1:
                    return min(nums1[i], nums2[j])
                x = min(m, i + k // 2)
                y = min(n, j + k // 2)
                if nums1[x - 1] <= nums2[y - 1]:
                    k -= x - i
                    i = x
                else:
                    k -= y - j
                    j = y

        k = (m + n + 1) // 2
        if (m + n) % 2:
            return float(kth(k))
        return (kth(k) + kth(k + 1)) / 2
