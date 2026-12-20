class Solution {
public:
    double findMedianSortedArrays(vector<int>& nums1, vector<int>& nums2) {
        if (nums1.size() > nums2.size()) return findMedianSortedArrays(nums2, nums1);
        int m = nums1.size(), n = nums2.size(), lo = 0, hi = m;
        while (lo <= hi) {
            int i = (lo + hi) / 2, j = (m + n + 1) / 2 - i;
            int a = i ? nums1[i - 1] : INT_MIN, b = i < m ? nums1[i] : INT_MAX;
            int c = j ? nums2[j - 1] : INT_MIN, d = j < n ? nums2[j] : INT_MAX;
            if (a > d)
                hi = i - 1;
            else if (c > b)
                lo = i + 1;
            else
                return (m + n) % 2 ? max(a, c) : (double(max(a, c)) + min(b, d)) / 2;
        }
        return 0;
    }
};
