class Solution {
public:
    vector<int> sortTransformedArray(vector<int>& nums, int a, int b, int c) {
        int n = nums.size(), l = 0, r = n - 1;
        vector<int> ans(n);
        for (int j = 0; j < n; j++) {
            int x = nums[l], y = nums[r];
            int u = (a * x + b) * x + c, v = (a * y + b) * y + c;
            bool takeLeft = a >= 0 ? u >= v : u <= v;
            ans[a >= 0 ? n - 1 - j : j] = takeLeft ? u : v;
            if (takeLeft)
                l++;
            else
                r--;
        }
        return ans;
    }
};
