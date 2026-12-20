class Solution {
public:
    vector<vector<int>> findSubsequences(vector<int>& nums) {
        vector<vector<int>> ans;
        vector<int> path;
        auto dfs = [&](auto&& self, int start) -> void {
            if (path.size() >= 2) ans.push_back(path);
            bool seen[201] = {};
            for (int i = start; i < nums.size(); i++) {
                int x = nums[i];
                if ((!path.empty() && x < path.back()) || seen[x + 100]) continue;
                seen[x + 100] = true;
                path.push_back(x);
                self(self, i + 1);
                path.pop_back();
            }
        };
        dfs(dfs, 0);
        return ans;
    }
};
