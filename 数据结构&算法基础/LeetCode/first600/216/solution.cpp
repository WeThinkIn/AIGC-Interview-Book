class Solution {
public:
    vector<vector<int>> combinationSum3(int k, int n) {
        vector<vector<int>> out;
        vector<int> path;
        auto dfs = [&](auto&& self, int start, int left, int sum) -> void {
            if (!left) {
                if (!sum) out.push_back(path);
                return;
            }
            if (left * (2 * start + left - 1) > 2 * sum || left * (19 - left) < 2 * sum) return;
            for (int x = start; x <= 10 - left && x <= sum; x++) {
                path.push_back(x);
                self(self, x + 1, left - 1, sum - x);
                path.pop_back();
            }
        };
        dfs(dfs, 1, k, n);
        return out;
    }
};
