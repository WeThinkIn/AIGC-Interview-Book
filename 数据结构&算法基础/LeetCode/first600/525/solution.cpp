class Solution {
public:
    int findMaxLength(vector<int>& nums) {
        int n = nums.size(), sum = n, ans = 0;
        vector<int> first(2 * n + 1, -2);
        first[n] = -1;
        for (int i = 0; i < n; i++) {
            sum += nums[i] == 0 ? -1 : 1;
            if (first[sum] == -2)
                first[sum] = i;
            else
                ans = max(ans, i - first[sum]);
        }
        return ans;
    }
};
