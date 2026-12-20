class Solution {
public:
    int maxRotateFunction(vector<int>& nums) {
        int n = nums.size();
        long long sum = 0, f = 0;
        for (int i = 0; i < n; i++) {
            sum += nums[i];
            f += (long long)i * nums[i];
        }
        long long ans = f;
        for (int j = n - 1; j > 0; j--) {
            f += sum - (long long)n * nums[j];
            ans = max(ans, f);
        }
        return (int)ans;
    }
};
