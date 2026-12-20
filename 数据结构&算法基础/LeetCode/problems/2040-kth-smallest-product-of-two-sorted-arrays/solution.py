from bisect import bisect_left, bisect_right


class Solution:
    def kthSmallestProduct(self, nums1, nums2, k):
        def split(a):
            l, r = bisect_left(a, 0), bisect_right(a, 0)
            return [-a[i] for i in range(l - 1, -1, -1)], a[r:], r - l

        an, ap, az = split(nums1)
        bn, bp, bz = split(nums2)
        neg = len(an) * len(bp) + len(ap) * len(bn)
        zeros = az * len(nums2) + bz * (len(nums1) - az)
        if neg < k <= neg + zeros:
            return 0
        if k <= neg:
            pairs = ((an, bp), (ap, bn))
            k = neg + 1 - k
            sign = -1
        else:
            pairs = ((an, bn), (ap, bp))
            k -= neg + zeros
            sign = 1
        pairs = [(a, b) if len(a) <= len(b) else (b, a) for a, b in pairs if a and b]
        lo = 1
        hi = max(a[-1] * b[-1] for a, b in pairs)
        while lo < hi:
            mid = (lo + hi) // 2
            count = 0
            for a, b in pairs:
                j = len(b)
                for x in a:
                    while j and b[j - 1] * x > mid:
                        j -= 1
                    if not j:
                        break
                    count += j
                if count >= k:
                    break
            if count >= k:
                hi = mid
            else:
                lo = mid + 1
        return sign * lo
