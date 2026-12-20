class Solution {
public:
    int rob(vector<int>& nums) {
        int n = nums.size();
        if (n == 1) return nums[0];
        int ans = 0;
        for (int start = 0; start <= 1; start++) {
            int prev = 0, best = 0;
            for (int i = start; i < n - 1 + start; i++) {
                int cur = max(best, prev + nums[i]);
                prev = best;
                best = cur;
            }
            ans = max(ans, best);
        }
        return ans;
    }
};
