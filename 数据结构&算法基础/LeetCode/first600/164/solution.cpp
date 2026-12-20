class Solution {
public:
    int maximumGap(vector<int>& nums) {
        int n = nums.size();
        if (n < 2) return 0;
        int low = nums[0], high = nums[0];
        for (int v : nums) {
            low = min(low, v);
            high = max(high, v);
        }
        if (low == high) return 0;
        int width = (high - low - 1) / (n - 1) + 1, count = (high - low) / width + 1;
        vector<int> lo(count, INT_MAX), hi(count, INT_MIN);
        for (int x : nums) {
            int k = (x - low) / width;
            lo[k] = min(lo[k], x);
            hi[k] = max(hi[k], x);
        }
        int best = 0, prev = low;
        for (int i = 0; i < count; i++)
            if (lo[i] != INT_MAX) {
                best = max(best, lo[i] - prev);
                prev = hi[i];
            }
        return best;
    }
};
