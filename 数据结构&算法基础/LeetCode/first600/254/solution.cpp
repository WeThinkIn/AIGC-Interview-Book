class Solution {
public:
    vector<vector<int>> getFactors(int n) {
        vector<vector<int>> out;
        vector<int> path;
        auto dfs = [&](auto&& self, int v, int start) -> void {
            for (int d = start; d <= v / d; d++)
                if (v % d == 0) {
                    path.push_back(d);
                    path.push_back(v / d);
                    out.push_back(path);
                    path.pop_back();
                    self(self, v / d, d);
                    path.pop_back();
                }
        };
        dfs(dfs, n, 2);
        return out;
    }
};
