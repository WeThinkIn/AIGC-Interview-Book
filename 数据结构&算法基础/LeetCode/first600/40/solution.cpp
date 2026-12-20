class Solution {
public:
    vector<vector<int>> combinationSum2(vector<int>& candidates, int target) {
        sort(candidates.begin(), candidates.end());
        vector<vector<int>> ans;
        vector<int> path;
        auto search = [&](auto&& self, int start, int balance) -> void {
            if (!balance) {
                ans.push_back(path);
                return;
            }
            for (int i = start; i < candidates.size() && candidates[i] <= balance; i++) {
                if (i > start && candidates[i] == candidates[i - 1]) continue;
                path.push_back(candidates[i]);
                self(self, i + 1, balance - candidates[i]);
                path.pop_back();
            }
        };
        search(search, 0, target);
        return ans;
    }
};
