class Solution {
public:
    Node* construct(vector<vector<int>>& grid) {
        int n = grid.size();
        vector<vector<int>> s(n + 1, vector<int>(n + 1));
        for (int i = 0; i < n; i++) {
            int sum = 0;
            for (int j = 0; j < n; j++) {
                sum += grid[i][j];
                s[i + 1][j + 1] = s[i][j + 1] + sum;
            }
        }
        auto dfs = [&](auto&& self, int i, int j, int w) -> Node* {
            int count = s[i + w][j + w] - s[i + w][j] - s[i][j + w] + s[i][j];
            if (!count || count == w * w) return new Node(count != 0, true);
            int h = w / 2;
            return new Node(false, false, self(self, i, j, h), self(self, i, j + h, h),
                            self(self, i + h, j, h), self(self, i + h, j + h, h));
        };
        return dfs(dfs, 0, 0, n);
    }
};
