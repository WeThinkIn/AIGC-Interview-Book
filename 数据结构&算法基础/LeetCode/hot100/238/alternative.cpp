class Solution {
public:
    vector<int> productExceptSelf(vector<int>& nums) {
        int n = nums.size();
        vector<int> ans(n, 1);
        int left = 1, right = 1;
        for (int i = 0; i < n; ++i) {
            int j = n - 1 - i;
            ans[i] *= left;
            ans[j] *= right;
            if (i + 1 < n) {
                left *= nums[i];
                right *= nums[j];
            }
        }
        return ans;
    }
};
