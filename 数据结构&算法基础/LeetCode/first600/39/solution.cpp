class Solution {
public:
    vector<vector<int>> combinationSum(vector<int>& candidates, int target) {
        sort(candidates.begin(), candidates.end());
        vector<vector<int>> ans;
        vector<int> stack;
        auto dfs = [&](auto&& self, int start, int left) -> void {
            if (!left) {
                ans.push_back(stack);
                return;
            }
            for (int i = start; i < candidates.size() && candidates[i] <= left; ++i) {
                stack.push_back(candidates[i]);
                self(self, i, left - candidates[i]);
                stack.pop_back();
            }
        };
        dfs(dfs, 0, target);
        return ans;
    }
};
