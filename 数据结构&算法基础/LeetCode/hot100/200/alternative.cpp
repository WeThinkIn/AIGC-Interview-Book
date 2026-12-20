class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int m = grid.size(), n = grid[0].size(), total = 0;
        vector<pair<int, int>> seeds;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] != '1') continue;
                ++total;
                seeds.emplace_back(i, j);
                while (!seeds.empty()) {
                    auto [r, c] = seeds.back();
                    seeds.pop_back();
                    auto& row = grid[r];
                    if (row[c] != '1') continue;
                    while (c > 0 && row[c - 1] == '1')
                        --c;
                    while (c < n && row[c] == '1') {
                        row[c] = '0';
                        if (r > 0 && grid[r - 1][c] == '1') seeds.emplace_back(r - 1, c);
                        if (r + 1 < m && grid[r + 1][c] == '1') seeds.emplace_back(r + 1, c);
                        ++c;
                    }
                }
            }
        return total;
    }
};
