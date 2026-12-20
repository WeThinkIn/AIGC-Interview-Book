class Solution {
public:
    vector<vector<int>> subsets(vector<int>& nums) {
        vector<vector<int>> ans(1);
        ans.reserve(1 << nums.size());
        for (int x : nums) {
            int k = ans.size();
            for (int j = 0; j < k; ++j) {
                ans.push_back(ans[j]);
                ans.back().push_back(x);
            }
        }
        return ans;
    }
};
