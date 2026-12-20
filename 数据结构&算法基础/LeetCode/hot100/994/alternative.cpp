class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        int rows = grid.size(), cols = grid[0].size();
        vector<pair<int, int>> front, more;
        int fresh = 0, minute = 0;
        for (int i = 0; i < rows; ++i)
            for (int j = 0; j < cols; ++j) {
                if (grid[i][j] == 1) ++fresh;
                if (grid[i][j] == 2) front.emplace_back(i, j);
            }
        while (fresh && !front.empty()) {
            more.clear();
            auto push = [&](int i, int j) {
                if (grid[i][j] == 1) {
                    grid[i][j] = 2;
                    more.emplace_back(i, j);
                    --fresh;
                }
            };
            for (auto [i, j] : front) {
                if (i) push(i - 1, j);
                if (i + 1 < rows) push(i + 1, j);
                if (j) push(i, j - 1);
                if (j + 1 < cols) push(i, j + 1);
            }
            ++minute;
            front.swap(more);
        }
        return fresh ? -1 : minute;
    }
};
