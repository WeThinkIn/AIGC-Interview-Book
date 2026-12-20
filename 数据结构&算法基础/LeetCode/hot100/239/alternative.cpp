class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        int n = nums.size();
        vector<int> prefix(n), suffix(n), ans(n - k + 1);
        for (int i = 0; i < n; i++) {
            prefix[i] = i % k == 0 ? nums[i] : max(prefix[i - 1], nums[i]);
            int h = n - 1 - i;
            suffix[h] = (h == n - 1 || (h + 1) % k == 0) ? nums[h] : max(suffix[h + 1], nums[h]);
        }
        for (int i = 0; i + k <= n; i++)
            ans[i] = max(suffix[i], prefix[i + k - 1]);
        return ans;
    }
};
