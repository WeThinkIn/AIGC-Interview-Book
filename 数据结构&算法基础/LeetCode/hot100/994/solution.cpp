class Solution {
public:
    int orangesRotting(vector<vector<int>>& grid) {
        int m = grid.size(), n = grid[0].size(), fresh = 0;
        vector<int> queue;
        for (int i = 0; i < m; i++)
            for (int j = 0; j < n; j++) {
                if (grid[i][j] == 1)
                    ++fresh;
                else if (grid[i][j] == 2)
                    queue.push_back(i * n + j);
            }
        int minute = 0, dir[] = {-1, 0, 1, 0, -1};
        size_t at = 0;
        while (fresh && at < queue.size()) {
            ++minute;
            size_t end = queue.size();
            while (at < end) {
                int u = queue[at++];
                for (int k = 0; k < 4; k++) {
                    int x = u / n + dir[k], y = u % n + dir[k + 1];
                    if (x >= 0 && x < m && y >= 0 && y < n && grid[x][y] == 1) {
                        grid[x][y] = 2;
                        --fresh;
                        queue.push_back(x * n + y);
                    }
                }
            }
        }
        return fresh ? -1 : minute;
    }
};
