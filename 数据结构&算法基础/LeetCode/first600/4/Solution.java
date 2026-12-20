class Solution {
    public double findMedianSortedArrays(int[] nums1, int[] nums2) {
        if (nums1.length > nums2.length)
            return findMedianSortedArrays(nums2, nums1);
        int m = nums1.length, n = nums2.length, lo = 0, hi = m;
        while (lo <= hi) {
            int i = (lo + hi) / 2, j = (m + n + 1) / 2 - i;
            int a = i > 0 ? nums1[i - 1] : Integer.MIN_VALUE,
                b = i < m ? nums1[i] : Integer.MAX_VALUE;
            int c = j > 0 ? nums2[j - 1] : Integer.MIN_VALUE,
                d = j < n ? nums2[j] : Integer.MAX_VALUE;
            if (a > d)
                hi = i - 1;
            else if (c > b)
                lo = i + 1;
            else
                return (m + n) % 2 == 1 ? Math.max(a, c)
                                        : ((double) Math.max(a, c) + Math.min(b, d)) / 2;
        }
        throw new IllegalArgumentException();
    }
}
