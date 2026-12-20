class Solution {
public:
    int numberOfArithmeticSlices(vector<int>& nums) {
        int n = nums.size();
        vector<unordered_map<long long, long long>> dp(n);
        long long ans = 0;
        for (int i = 0; i < n; i++)
            for (int j = 0; j < i; j++) {
                long long d = (long long)nums[i] - nums[j];
                auto pos = dp[j].find(d);
                long long count = pos == dp[j].end() ? 0 : pos->second;
                dp[i][d] += count + 1;
                ans += count;
            }
        return (int)ans;
    }
};
