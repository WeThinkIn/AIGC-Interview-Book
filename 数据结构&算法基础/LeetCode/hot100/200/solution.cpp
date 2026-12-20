class Solution {
public:
    int numIslands(vector<vector<char>>& grid) {
        int m = grid.size(), n = grid[0].size(), count = 0;
        vector<int> pending;
        int dir[] = {-1, 0, 1, 0, -1};
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] != '1') continue;
                ++count;
                grid[i][j] = '0';
                pending.push_back(i * n + j);
                while (!pending.empty()) {
                    int p = pending.back();
                    pending.pop_back();
                    for (int k = 0; k < 4; k++) {
                        int r = p / n + dir[k], c = p % n + dir[k + 1];
                        if (r >= 0 && r < m && c >= 0 && c < n && grid[r][c] == '1') {
                            grid[r][c] = '0';
                            pending.push_back(r * n + c);
                        }
                    }
                }
            }
        return count;
    }
};
