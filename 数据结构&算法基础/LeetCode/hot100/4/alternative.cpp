class Solution {
    int kth(const vector<int>& a, const vector<int>& b, int k) {
        int i = 0, j = 0, m = a.size(), n = b.size();
        while (true) {
            if (i == m) return b[j + k - 1];
            if (j == n) return a[i + k - 1];
            if (k == 1) return min(a[i], b[j]);
            int x = min(m, i + k / 2), y = min(n, j + k / 2);
            if (a[x - 1] <= b[y - 1]) {
                k -= x - i;
                i = x;
            } else {
                k -= y - j;
                j = y;
            }
        }
    }

public:
    double findMedianSortedArrays(vector<int>& nums1, vector<int>& nums2) {
        int n = nums1.size() + nums2.size(), k = (n + 1) / 2;
        double x = kth(nums1, nums2, k);
        if (n % 2 == 1) return x;
        return (x + kth(nums1, nums2, k + 1)) / 2;
    }
};
