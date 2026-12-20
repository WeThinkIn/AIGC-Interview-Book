class Solution {
public:
    int splitArray(vector<int>& nums, int k) {
        int lo = 0, hi = 0;
        for (int x : nums) {
            lo = max(lo, x);
            hi += x;
        }
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2, count = 1, sum = 0;
            for (int x : nums) {
                if (sum + x > mid) {
                    count++;
                    sum = 0;
                }
                sum += x;
            }
            if (count <= k)
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
};
